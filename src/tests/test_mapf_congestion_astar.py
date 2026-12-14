from __future__ import annotations

import math
from pathlib import Path
import pytest

from src.core.engine import EngineConfig, SimulationEngine
from src.core.mocks import MockEnergyManager, MockTaskAllocator
from src.core.models import (
    Order,
    OrderStatus,
    RobotState,
    RobotStatus,
    SimulationState,
)
from src.core.order_generator import OrderGenerator, OrderGeneratorConfig
from src.core.scenario import spawn_fleet_deterministically
from src.core.warehouse import load_warehouse_from_dict, load_warehouse_from_yaml
from src.energy_moo.charging_policies import WarehouseEnergyManager
from src.mapf.congestion_astar import (
    CongestionAStarConfig,
    CongestionAwareSTAStarPlanner,
)
from src.scheduling.architecture_modes import CoupledAllocator
from src.scheduling.greedy_allocator import GreedyAllocator

ROLE2_CONFIG = Path("simulation/configs/role2_mapf.yaml")
STANDARD_MAPS = [
    Path("assets/maps/standard_bidirectional.yaml"),
    Path("assets/maps/narrow_aisle_passing_bays.yaml"),
    Path("assets/maps/one_way_aisle.yaml"),
    Path("assets/maps/asymmetric_bottleneck.yaml"),
]


def _make_two_corridor_map():
    """Ustte kisa koridor (y=1, uzunluk 4), altta 2 adim daha uzun ama akici koridor (y=3)."""
    spec = {
        "name": "two_corridors",
        "default_cell_capacity": 1,
        "allow_rack_traversal": False,
        "rack_horizontal_access_only": False,
        "station_capacities": {"picking": 1, "charging": 1},
        "layout": [
            "#########",
            "#P.....C#",
            "#.#####.#",
            "#.......#",
            "#########",
        ],
    }
    return load_warehouse_from_dict(spec)


def test_congestion_astar_loads_from_yaml_and_validates():
    cfg = CongestionAStarConfig.from_yaml(ROLE2_CONFIG)
    assert cfg.alpha == 2.0
    assert cfg.beta == 3.0
    assert cfg.time_window == 1

    with pytest.raises(ValueError):
        CongestionAStarConfig(alpha=-1.0)
    with pytest.raises(ValueError):
        CongestionAStarConfig(beta=-0.5)


def test_congestion_astar_detours_around_congested_reverse_flow_corridor():
    wh, stations = _make_two_corridor_map()
    # Yuksek oncelikli R_HIGH (kritik batarya) ust koridorda saga -> sola gidiyor: (6,1) -> (1,1)
    # R_LOW soldan saga (1,1) -> (7,1) gitmek istiyor (R_HIGH (6,1)'de, R_LOW (1,2)'de basliyor).
    robots = {
        "R_HIGH": RobotState(
            robot_id="R_HIGH",
            position=(6, 1),
            status=RobotStatus.MOVING_TO_CHARGE,
            target_charging_station_id="C1",
            battery_soc=10.0,
        ),
        "R_LOW": RobotState(
            robot_id="R_LOW",
            position=(1, 2),
            status=RobotStatus.MOVING_TO_PICKUP,
            battery_soc=90.0,
        ),
    }
    state = SimulationState(tick=1, warehouse=wh, robots=robots, orders={}, stations=stations)
    planner = CongestionAwareSTAStarPlanner(CongestionAStarConfig.from_yaml(ROLE2_CONFIG))

    paths, _ = planner.plan_paths(state, {"R_HIGH": (1, 1), "R_LOW": (7, 1)})
    # R_HIGH en kisa ust koridordan dogrudan gecer
    assert all(y == 1 for _, y in paths["R_HIGH"])
    # R_LOW ust koridordaki ters yonlu yogun akisa girmek yerine alt koridoru (y=3) secer
    assert any(y == 3 for _, y in paths["R_LOW"])
    assert paths["R_LOW"][-1] == (7, 1)


def test_congestion_astar_penalizes_occupied_corridor_even_without_hard_collision():
    wh, stations = _make_two_corridor_map()
    # Disaridan ust koridorda y=1 boyunca yogun ters yonlu rezervasyon enjekte edelim
    # (R1'in direkt carpisacagi t degerlerinden 1 tick kaydirilmis bile olsa rho ve reverse_flow yakalanir)
    robots = {
        "R1": RobotState(robot_id="R1", position=(1, 2), status=RobotStatus.MOVING_TO_PICKUP),
    }
    state = SimulationState(tick=1, warehouse=wh, robots=robots, orders={}, stations=stations)
    ext_res = {
        "vertex": {
            ((2, 1), 3): ["X1"],
            ((3, 1), 4): ["X1"],
            ((4, 1), 5): ["X1"],
            ((5, 1), 6): ["X1"],
        },
        "edge": {
            ((3, 1), (2, 1), 2): ["X1"],
            ((4, 1), (3, 1), 3): ["X1"],
            ((5, 1), (4, 1), 4): ["X1"],
        },
    }

    # alpha=0, beta=0 iken kisa ust koridoru (y=1) secer (mesafe 7)
    plain = CongestionAwareSTAStarPlanner(CongestionAStarConfig(alpha=0.0, beta=0.0))
    paths_plain, _ = plain.plan_paths(state, {"R1": (7, 1)}, reservations=ext_res)
    assert any(y == 1 and 2 <= x <= 5 for x, y in paths_plain["R1"])

    # Yuksek alpha/beta ile ust koridordaki yogunluk+ters akis cezasindan kacinip alt koridoru (y=3) secer
    congested = CongestionAwareSTAStarPlanner(
        CongestionAStarConfig(alpha=4.0, beta=4.0, time_window=2)
    )
    paths_cong, _ = congested.plan_paths(state, {"R1": (7, 1)}, reservations=ext_res)
    assert any(y == 3 for _, y in paths_cong["R1"])
    assert paths_cong["R1"][-1] == (7, 1)


def test_congestion_astar_coupled_estimator_integrates_with_role3():
    wh, stations = load_warehouse_from_yaml("assets/maps/narrow_aisle_passing_bays.yaml")
    robots = {
        "R1": RobotState(robot_id="R1", position=(1, 1), status=RobotStatus.IDLE, battery_soc=95.0),
        "R2": RobotState(robot_id="R2", position=(1, 5), status=RobotStatus.IDLE, battery_soc=95.0),
    }
    orders = {
        "O1": Order(
            order_id="O1",
            arrival_time=0,
            due_time=80,
            priority=1,
            rack_node=(2, 2),
            target_station_id="P1",
            weight=5.0,
            status=OrderStatus.PENDING,
        ),
        "O2": Order(
            order_id="O2",
            arrival_time=0,
            due_time=80,
            priority=1,
            rack_node=(2, 3),
            target_station_id="P1",
            weight=5.0,
            status=OrderStatus.PENDING,
        ),
    }
    state = SimulationState(tick=1, warehouse=wh, robots=robots, orders=orders, stations=stations)
    planner = CongestionAwareSTAStarPlanner(CongestionAStarConfig.from_yaml(ROLE2_CONFIG))

    # Tekil tahmin sonlu, ayni koridorda ikinci bir tentative atama varken tahmin artmali
    base_est = planner.estimate_ticks(state, robots["R1"], orders["O1"], {})
    tentative_est = planner.estimate_ticks(
        state, robots["R1"], orders["O1"], {"O1": "R1", "O2": "R2"}
    )
    assert math.isfinite(base_est) and base_est > 0.0
    assert tentative_est >= base_est

    # Rol 3 CoupledAllocator + Rol 4 WarehouseEnergyManager ile dogrudan entegrasyon
    energy_mgr = WarehouseEnergyManager()
    coupled = CoupledAllocator(
        GreedyAllocator(),
        planner,
        energy_mgr.quote_assignment,
        congestion_threshold_ticks=4.0,
        min_improvement=1.0,
        energy_weight=1.0,
        queue_weight=1.0,
    )
    assignments, _ = coupled.allocate(state, list(orders.values()))
    assert set(assignments.keys()) == {"O1", "O2"}
    assert set(assignments.values()) == {"R1", "R2"}


@pytest.mark.parametrize("map_path", STANDARD_MAPS, ids=lambda p: p.stem)
def test_congestion_astar_end_to_end_all_topologies(map_path: Path):
    wh, stations = load_warehouse_from_yaml(map_path)
    robots = spawn_fleet_deterministically(wh, stations, num_robots=8, seed=42)
    state = SimulationState(tick=0, warehouse=wh, robots=robots, orders={}, stations=stations)
    order_gen = OrderGenerator(wh, stations, OrderGeneratorConfig(seed=42, base_rate=0.35))
    planner = CongestionAwareSTAStarPlanner(CongestionAStarConfig.from_yaml(ROLE2_CONFIG))

    engine = SimulationEngine(
        state=state,
        path_planner=planner,
        task_allocator=MockTaskAllocator(),
        energy_manager=MockEnergyManager(),
        config=EngineConfig(enable_turn_penalty=False),
        order_generator=order_gen,
    )
    summaries = engine.run(num_ticks=100)
    assert len(summaries) == 100
    kpis = engine.build_kpi_summary()
    assert kpis["completed_orders"] > 0


def test_congestion_astar_deterministic_repeatability():
    def _run():
        wh, stations = load_warehouse_from_yaml("assets/maps/asymmetric_bottleneck.yaml")
        robots = spawn_fleet_deterministically(wh, stations, num_robots=6, seed=19)
        state = SimulationState(tick=0, warehouse=wh, robots=robots, orders={}, stations=stations)
        order_gen = OrderGenerator(wh, stations, OrderGeneratorConfig(seed=19, base_rate=0.3))
        planner = CongestionAwareSTAStarPlanner(CongestionAStarConfig.from_yaml(ROLE2_CONFIG))
        engine = SimulationEngine(
            state=state,
            path_planner=planner,
            task_allocator=MockTaskAllocator(),
            energy_manager=MockEnergyManager(),
            order_generator=order_gen,
        )
        engine.run(num_ticks=80)
        kpi = engine.build_kpi_summary()
        kpi.pop("latency_ms", None)
        return kpi

    assert _run() == _run()
