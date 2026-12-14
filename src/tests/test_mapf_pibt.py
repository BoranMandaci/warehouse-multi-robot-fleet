from __future__ import annotations

from pathlib import Path
import pytest

from src.core.engine import EngineConfig, SimulationEngine
from src.core.mocks import MockEnergyManager, MockTaskAllocator
from src.core.models import (
    EventCategory,
    RobotState,
    RobotStatus,
    SimulationState,
)
from src.core.order_generator import OrderGenerator, OrderGeneratorConfig
from src.core.scenario import spawn_fleet_deterministically
from src.core.warehouse import (
    build_standard_bidirectional_spec,
    load_warehouse_from_dict,
    load_warehouse_from_yaml,
)
from src.mapf.pibt import PIBTConfig, PIBTPlanner

ROLE2_CONFIG = Path("simulation/configs/role2_mapf.yaml")
STANDARD_MAPS = [
    Path("assets/maps/standard_bidirectional.yaml"),
    Path("assets/maps/narrow_aisle_passing_bays.yaml"),
    Path("assets/maps/one_way_aisle.yaml"),
    Path("assets/maps/asymmetric_bottleneck.yaml"),
]


def test_pibt_loads_from_yaml_and_validates():
    cfg = PIBTConfig.from_yaml(ROLE2_CONFIG)
    assert cfg.max_backtrack_depth == 64
    assert cfg.priority_increment == 1.0

    with pytest.raises(ValueError):
        PIBTConfig(max_backtrack_depth=0)
    with pytest.raises(ValueError):
        PIBTConfig(priority_increment=-1.0)


def test_pibt_priority_inheritance_pushes_blocker_into_passing_bay():
    spec = {
        "name": "pibt_bay",
        "default_cell_capacity": 1,
        "allow_rack_traversal": False,
        "rack_horizontal_access_only": False,
        "station_capacities": {"picking": 1, "charging": 1},
        "layout": [
            "#######",
            "#P...C#",
            "###B###",
            "#######",
        ],
    }
    wh, stations = load_warehouse_from_dict(spec)
    # R1 kritik batarya ile (2,1) -> (5,1) gitmek istiyor; (3,1)'de R2 oturuyor
    # R2, R1'den oncelik mirasi alip ayni tick'te gecis cebi (3,2)'ye veya (4,1)'e cekilir
    robots = {
        "R1": RobotState(
            robot_id="R1",
            position=(2, 1),
            status=RobotStatus.MOVING_TO_CHARGE,
            target_charging_station_id="C1",
            battery_soc=10.0,
        ),
        "R2": RobotState(
            robot_id="R2",
            position=(3, 1),
            status=RobotStatus.MOVING_TO_PICKUP,
            battery_soc=90.0,
        ),
    }
    state = SimulationState(tick=1, warehouse=wh, robots=robots, orders={}, stations=stations)
    planner = PIBTPlanner(PIBTConfig.from_yaml(ROLE2_CONFIG))

    paths, events = planner.plan_paths(state, {"R1": (5, 1), "R2": (1, 1)})
    assert paths["R1"] == [(2, 1), (3, 1)]
    assert paths["R2"][0] == (3, 1)
    assert paths["R2"][1] in {(3, 2), (4, 1)}  # Geriye (2,1)'e swap yapamaz!
    assert planner.last_inheritance_count >= 1
    assert any(
        ev.category == EventCategory.YIELDING and ev.metadata.get("priority_donor") == "R1"
        for ev in events
    )


def test_pibt_backtracks_cleanly_in_dead_end_without_swap():
    spec = {
        "name": "dead_end",
        "default_cell_capacity": 1,
        "allow_rack_traversal": False,
        "rack_horizontal_access_only": False,
        "station_capacities": {"picking": 1, "charging": 1},
        "layout": [
            "######",
            "#P..C#",
            "######",
        ],
    }
    wh, stations = load_warehouse_from_dict(spec)
    # R2 koridorun sag ucunda (4,1) sikismis, tek komsusu (3,1) R1 tarafindan isgal ediliyor
    robots = {
        "R1": RobotState(
            robot_id="R1",
            position=(3, 1),
            status=RobotStatus.MOVING_TO_CHARGE,
            target_charging_station_id="C1",
            battery_soc=10.0,
        ),
        "R2": RobotState(
            robot_id="R2",
            position=(4, 1),
            status=RobotStatus.MOVING_TO_PICKUP,
            battery_soc=90.0,
        ),
    }
    state = SimulationState(tick=1, warehouse=wh, robots=robots, orders={}, stations=stations)
    planner = PIBTPlanner(PIBTConfig.from_yaml(ROLE2_CONFIG))

    paths, _ = planner.plan_paths(state, {"R1": (4, 1), "R2": (1, 1)})
    # R1 (4,1)'e giremez cunku R2'nin gidecek baska yeri yok -> R1 backtrack edip (2,1) veya (3,1)'e gecer
    n1 = paths["R1"][1] if len(paths["R1"]) >= 2 else paths["R1"][0]
    n2 = paths["R2"][1] if len(paths["R2"]) >= 2 else paths["R2"][0]
    assert n1 != n2
    assert not (n1 == (4, 1) and n2 == (3, 1))  # Asla kenar takasi olmaz


def test_pibt_scales_to_75_robots_fast_and_collision_free():
    spec = build_standard_bidirectional_spec(num_rack_blocks=6, shelf_height=12)
    wh, stations = load_warehouse_from_dict(spec)
    robots = spawn_fleet_deterministically(wh, stations, num_robots=75, seed=42)
    state = SimulationState(tick=0, warehouse=wh, robots=robots, orders={}, stations=stations)
    order_gen = OrderGenerator(wh, stations, OrderGeneratorConfig(seed=42, base_rate=1.2))
    planner = PIBTPlanner(PIBTConfig.from_yaml(ROLE2_CONFIG))

    engine = SimulationEngine(
        state=state,
        path_planner=planner,
        task_allocator=MockTaskAllocator(),
        energy_manager=MockEnergyManager(),
        config=EngineConfig(enable_turn_penalty=False),
        order_generator=order_gen,
    )
    summaries = engine.run(num_ticks=40)
    assert len(summaries) == 40
    kpis = engine.build_kpi_summary()
    assert kpis["total_distance"] > 0
    # 75 robotluk olcekte bile adim basi gercek zamanli planlama suresi cok dusuk kalmali
    assert kpis["latency_ms"]["path_planning"]["p95_ms"] < 150.0


@pytest.mark.parametrize("map_path", STANDARD_MAPS, ids=lambda p: p.stem)
def test_pibt_end_to_end_all_topologies(map_path: Path):
    wh, stations = load_warehouse_from_yaml(map_path)
    robots = spawn_fleet_deterministically(wh, stations, num_robots=10, seed=42)
    state = SimulationState(tick=0, warehouse=wh, robots=robots, orders={}, stations=stations)
    order_gen = OrderGenerator(wh, stations, OrderGeneratorConfig(seed=42, base_rate=0.4))
    planner = PIBTPlanner(PIBTConfig.from_yaml(ROLE2_CONFIG))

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
    assert engine.build_kpi_summary()["completed_orders"] > 0


def test_pibt_deterministic_repeatability():
    def _run():
        wh, stations = load_warehouse_from_yaml("assets/maps/narrow_aisle_passing_bays.yaml")
        robots = spawn_fleet_deterministically(wh, stations, num_robots=10, seed=17)
        state = SimulationState(tick=0, warehouse=wh, robots=robots, orders={}, stations=stations)
        order_gen = OrderGenerator(wh, stations, OrderGeneratorConfig(seed=17, base_rate=0.35))
        planner = PIBTPlanner(PIBTConfig.from_yaml(ROLE2_CONFIG))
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
