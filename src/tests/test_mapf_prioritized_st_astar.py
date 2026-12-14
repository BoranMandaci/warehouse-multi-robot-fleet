from __future__ import annotations

from pathlib import Path
import pytest

from src.core.engine import EngineConfig, SimulationEngine
from src.core.mocks import MockEnergyManager, MockTaskAllocator
from src.core.models import (
    EventCategory,
    Order,
    OrderStatus,
    RobotState,
    RobotStatus,
    SimulationState,
)
from src.core.order_generator import OrderGenerator, OrderGeneratorConfig
from src.core.scenario import spawn_fleet_deterministically
from src.core.warehouse import load_warehouse_from_dict, load_warehouse_from_yaml
from src.mapf.prioritized_st_astar import (
    PrioritizedSTAStarConfig,
    PrioritizedSTAStarPlanner,
)

ROLE2_CONFIG = Path("simulation/configs/role2_mapf.yaml")
STANDARD_MAPS = [
    Path("assets/maps/standard_bidirectional.yaml"),
    Path("assets/maps/narrow_aisle_passing_bays.yaml"),
    Path("assets/maps/one_way_aisle.yaml"),
    Path("assets/maps/asymmetric_bottleneck.yaml"),
]


def _make_passing_bay_corridor():
    """Tek hucreli dar koridor ve ortada gecis cebi (3, 2)."""
    spec = {
        "name": "bay_corridor",
        "default_cell_capacity": 1,
        "allow_rack_traversal": False,
        "rack_horizontal_access_only": False,
        "station_capacities": {"picking": 1, "charging": 1},
        "layout": [
            "#########",
            "#P.....C#",
            "###B#####",
            "#########",
        ],
    }
    return load_warehouse_from_dict(spec)


def test_prioritized_st_astar_loads_from_yaml():
    cfg = PrioritizedSTAStarConfig.from_yaml(ROLE2_CONFIG)
    assert cfg.max_time_horizon == 120
    assert cfg.max_expansions == 20000
    assert cfg.allow_goal_wait_extension is True
    assert cfg.priority.critical_soc == 20.0


def test_prioritized_st_astar_uses_passing_bay_for_head_on_crossing():
    wh, stations = _make_passing_bay_corridor()
    orders = {
        "O_EXPRESS": Order(
            order_id="O_EXPRESS",
            arrival_time=0,
            due_time=15,
            priority=2,
            rack_node=(6, 1),
            target_station_id="P1",
            weight=5.0,
            assigned_robot_id="R1",
            status=OrderStatus.PICKED_UP,
        ),
        "O_NORMAL": Order(
            order_id="O_NORMAL",
            arrival_time=0,
            due_time=100,
            priority=1,
            rack_node=(2, 1),
            target_station_id="P1",
            weight=3.0,
            assigned_robot_id="R2",
            status=OrderStatus.ASSIGNED,
        ),
    }
    robots = {
        "R1": RobotState(
            robot_id="R1",
            position=(1, 1),
            status=RobotStatus.CARRYING,
            active_order_id="O_EXPRESS",
        ),
        "R2": RobotState(
            robot_id="R2",
            position=(4, 1),
            status=RobotStatus.MOVING_TO_PICKUP,
            active_order_id="O_NORMAL",
        ),
    }
    state = SimulationState(tick=1, warehouse=wh, robots=robots, orders=orders, stations=stations)
    planner = PrioritizedSTAStarPlanner(PrioritizedSTAStarConfig.from_yaml(ROLE2_CONFIG))
    goals = {"R1": (6, 1), "R2": (2, 1)}

    paths, events = planner.plan_paths(state, goals)
    # Yuksek oncelikli R1 dogrudan en kisa yoldan (5 adim) hedefine gider
    assert paths["R1"] == [(1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (6, 1)]
    # Dusuk oncelikli R2 gecis cebi (3, 2)'ye girip yol verir ve hedefine ulasir
    assert (3, 2) in paths["R2"]
    assert paths["R2"][-1] == (2, 1)
    assert any(ev.category == EventCategory.ROUTING and "R2" in ev.actors for ev in events)

    # Tum zaman adimlarinda sifir dugum ve kenar takas carpismasi kontrolu
    max_t = max(len(paths["R1"]), len(paths["R2"]))
    for t in range(max_t):
        p1 = paths["R1"][min(t, len(paths["R1"]) - 1)]
        p2 = paths["R2"][min(t, len(paths["R2"]) - 1)]
        assert p1 != p2
        if t + 1 < max_t:
            p1_next = paths["R1"][min(t + 1, len(paths["R1"]) - 1)]
            p2_next = paths["R2"][min(t + 1, len(paths["R2"]) - 1)]
            assert not (p1 == p2_next and p2 == p1_next)


def test_prioritized_st_astar_critical_battery_beats_normal_order():
    wh, stations = _make_passing_bay_corridor()
    orders = {
        "O1": Order(
            order_id="O1",
            arrival_time=0,
            due_time=50,
            priority=1,
            rack_node=(6, 1),
            target_station_id="P1",
            weight=4.0,
            assigned_robot_id="R1",
            status=OrderStatus.ASSIGNED,
        )
    }
    robots = {
        "R1": RobotState(
            robot_id="R1",
            position=(4, 1),
            status=RobotStatus.MOVING_TO_PICKUP,
            active_order_id="O1",
            battery_soc=85.0,
        ),
        "R2": RobotState(
            robot_id="R2",
            position=(1, 1),
            status=RobotStatus.MOVING_TO_CHARGE,
            target_charging_station_id="C1",
            battery_soc=12.0,  # Kritik batarya -> en yuksek oncelik
        ),
    }
    state = SimulationState(tick=1, warehouse=wh, robots=robots, orders=orders, stations=stations)
    planner = PrioritizedSTAStarPlanner(PrioritizedSTAStarConfig.from_yaml(ROLE2_CONFIG))
    paths, _ = planner.plan_paths(state, {"R1": (2, 1), "R2": (7, 1)})

    # Kritik bataryali R2 duz gider, R1 gecis cebine (3, 2) cekilir
    assert paths["R2"] == [(1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (6, 1), (7, 1)]
    assert (3, 2) in paths["R1"]
    assert paths["R1"][-1] == (2, 1)


def test_prioritized_st_astar_queues_safely_outside_occupied_charger():
    wh, stations = _make_passing_bay_corridor()
    c_pos = stations["C1"].position
    robots = {
        "R1": RobotState(
            robot_id="R1",
            position=c_pos,
            status=RobotStatus.CHARGING,
            target_charging_station_id="C1",
            battery_soc=30.0,
        ),
        "R2": RobotState(
            robot_id="R2",
            position=(4, 1),
            status=RobotStatus.MOVING_TO_CHARGE,
            target_charging_station_id="C1",
            battery_soc=18.0,
        ),
    }
    state = SimulationState(tick=1, warehouse=wh, robots=robots, orders={}, stations=stations)
    planner = PrioritizedSTAStarPlanner()
    paths, _ = planner.plan_paths(state, {"R1": c_pos, "R2": c_pos})

    assert paths["R1"] == [c_pos]
    assert paths["R2"][0] == (4, 1)
    assert paths["R2"][1] == (5, 1)  # Yaklasir ama sarjdaki R1 ile carpismaz


def test_prioritized_st_astar_respects_external_reservations():
    wh, stations = _make_passing_bay_corridor()
    robots = {
        "R1": RobotState(robot_id="R1", position=(2, 1), status=RobotStatus.MOVING_TO_PICKUP),
    }
    state = SimulationState(tick=1, warehouse=wh, robots=robots, orders={}, stations=stations)
    planner = PrioritizedSTAStarPlanner()
    ext = {"vertex": {((3, 1), 1): ["EXT_ROBOT"]}}
    paths, _ = planner.plan_paths(state, {"R1": (4, 1)}, reservations=ext)

    # t=1 aninda (3,1) rezerveli oldugundan R1 t=1'de (3,1)'e girmemeli
    assert paths["R1"][1] != (3, 1)
    assert paths["R1"][-1] == (4, 1)


@pytest.mark.parametrize("map_path", STANDARD_MAPS, ids=lambda p: p.stem)
def test_prioritized_st_astar_end_to_end_all_topologies(map_path: Path):
    wh, stations = load_warehouse_from_yaml(map_path)
    robots = spawn_fleet_deterministically(wh, stations, num_robots=8, seed=42)
    state = SimulationState(tick=0, warehouse=wh, robots=robots, orders={}, stations=stations)
    order_gen = OrderGenerator(wh, stations, OrderGeneratorConfig(seed=42, base_rate=0.35))
    planner = PrioritizedSTAStarPlanner(PrioritizedSTAStarConfig.from_yaml(ROLE2_CONFIG))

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
    assert kpis["total_distance"] > 0


def test_prioritized_st_astar_works_with_turn_penalty_and_determinism():
    def _run():
        wh, stations = load_warehouse_from_yaml("assets/maps/narrow_aisle_passing_bays.yaml")
        robots = spawn_fleet_deterministically(wh, stations, num_robots=6, seed=11)
        state = SimulationState(tick=0, warehouse=wh, robots=robots, orders={}, stations=stations)
        order_gen = OrderGenerator(wh, stations, OrderGeneratorConfig(seed=11, base_rate=0.3))
        planner = PrioritizedSTAStarPlanner(PrioritizedSTAStarConfig.from_yaml(ROLE2_CONFIG))
        engine = SimulationEngine(
            state=state,
            path_planner=planner,
            task_allocator=MockTaskAllocator(),
            energy_manager=MockEnergyManager(),
            config=EngineConfig(enable_turn_penalty=True),
            order_generator=order_gen,
        )
        engine.run(num_ticks=80)
        kpi = engine.build_kpi_summary()
        kpi.pop("latency_ms", None)
        return kpi

    assert _run() == _run()
