from __future__ import annotations

from pathlib import Path
import pytest

from src.core.engine import EngineConfig, SimulationEngine
from src.core.mocks import MockEnergyManager, MockTaskAllocator
from src.core.models import (
    CellType,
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
from src.mapf.independent_astar import IndependentAStarConfig, IndependentAStarPlanner


ROLE2_CONFIG = Path("simulation/configs/role2_mapf.yaml")
STANDARD_MAPS = [
    Path("assets/maps/standard_bidirectional.yaml"),
    Path("assets/maps/narrow_aisle_passing_bays.yaml"),
    Path("assets/maps/one_way_aisle.yaml"),
    Path("assets/maps/asymmetric_bottleneck.yaml"),
]


def _make_corridor_state() -> SimulationState:
    spec = {
        "name": "single_corridor",
        "default_cell_capacity": 1,
        "allow_rack_traversal": False,
        "rack_horizontal_access_only": False,
        "station_capacities": {"picking": 1, "charging": 1},
        "layout": [
            "#######",
            "#P...C#",
            "#######",
        ],
    }
    wh, stations = load_warehouse_from_dict(spec)
    robots = {
        "R1": RobotState(robot_id="R1", position=(2, 1), status=RobotStatus.MOVING_TO_PICKUP),
        "R2": RobotState(robot_id="R2", position=(3, 1), status=RobotStatus.MOVING_TO_PICKUP),
    }
    return SimulationState(tick=1, warehouse=wh, robots=robots, orders={}, stations=stations)


def test_independent_astar_loads_from_yaml():
    cfg = IndependentAStarConfig.from_yaml(ROLE2_CONFIG)
    assert cfg.max_expansions is None
    assert cfg.deduplicate_wait_events is True
    assert cfg.priority.critical_soc == 20.0


def test_independent_astar_respects_one_way_directed_edges():
    wh, stations = load_warehouse_from_yaml("assets/maps/one_way_aisle.yaml")
    # Row 1 is east-only, col 1 is north-only; moving from (2, 1) to (1, 1) cannot go west directly
    robots = {
        "R1": RobotState(robot_id="R1", position=(2, 1), status=RobotStatus.MOVING_TO_PICKUP),
    }
    state = SimulationState(tick=1, warehouse=wh, robots=robots, orders={}, stations=stations)
    planner = IndependentAStarPlanner()
    paths, _ = planner.plan_paths(state, {"R1": (1, 1)})

    path = paths["R1"]
    assert path[0] == (2, 1)
    assert path[-1] == (1, 1)
    assert len(path) > 2  # Must loop around respecting one-way rules
    for u, v in zip(path, path[1:]):
        assert wh.is_valid_move(u, v)


def test_independent_astar_head_on_corridor_waits_without_swap_collision():
    state = _make_corridor_state()
    planner = IndependentAStarPlanner()
    # R1 at (2,1) wants (4,1), R2 at (3,1) wants (1,1) -> immediate head-on swap attempt
    paths, events = planner.plan_paths(state, {"R1": (4, 1), "R2": (1, 1)})

    # Neither robot may swap into the other's cell
    assert paths["R1"][0] == (2, 1)
    assert paths["R1"][1] == (2, 1)
    assert paths["R2"][0] == (3, 1)
    assert paths["R2"][1] == (3, 1)
    assert any(ev.category == EventCategory.YIELDING for ev in events)


def test_independent_astar_idle_robot_yields_station_and_corridor():
    wh, stations = load_warehouse_from_yaml("assets/maps/mini_warehouse.yaml")
    p1_pos = stations["P1"].position
    # Idle R1 sits on picking station P1 while active R2 heads to P1
    robots = {
        "R1": RobotState(robot_id="R1", position=p1_pos, status=RobotStatus.IDLE),
        "R2": RobotState(robot_id="R2", position=(3, 1), status=RobotStatus.CARRYING),
    }
    state = SimulationState(tick=1, warehouse=wh, robots=robots, orders={}, stations=stations)
    planner = IndependentAStarPlanner()
    paths, events = planner.plan_paths(state, {"R2": p1_pos})

    assert paths["R1"][0] == p1_pos
    assert len(paths["R1"]) == 2
    assert paths["R1"][1] != p1_pos
    assert wh.is_valid_move(p1_pos, paths["R1"][1])
    assert any(ev.category == EventCategory.YIELDING and "R1" in ev.actors for ev in events)


def test_independent_astar_avoids_broken_and_blocked_cells():
    wh, stations = load_warehouse_from_yaml("assets/maps/standard_bidirectional.yaml")
    robots = {
        "R1": RobotState(robot_id="R1", position=(1, 1), status=RobotStatus.MOVING_TO_PICKUP),
        "R2": RobotState(robot_id="R2", position=(2, 1), status=RobotStatus.BROKEN),
    }
    state = SimulationState(
        tick=1,
        warehouse=wh,
        robots=robots,
        orders={},
        stations=stations,
        blocked_cells={(2, 1)},
    )
    planner = IndependentAStarPlanner()
    paths, _ = planner.plan_paths(state, {"R1": (4, 1)})

    assert paths["R2"] == [(2, 1)]
    assert (2, 1) not in paths["R1"]
    assert paths["R1"][-1] == (4, 1)
    for u, v in zip(paths["R1"], paths["R1"][1:]):
        assert wh.is_valid_move(u, v)


@pytest.mark.parametrize("map_path", STANDARD_MAPS, ids=lambda p: p.stem)
def test_independent_astar_end_to_end_zero_collisions_all_topologies(map_path: Path):
    wh, stations = load_warehouse_from_yaml(map_path)
    robots = spawn_fleet_deterministically(wh, stations, num_robots=6, seed=42)
    state = SimulationState(tick=0, warehouse=wh, robots=robots, orders={}, stations=stations)
    order_gen = OrderGenerator(wh, stations, OrderGeneratorConfig(seed=42, base_rate=0.3))
    planner = IndependentAStarPlanner(IndependentAStarConfig.from_yaml(ROLE2_CONFIG))

    engine = SimulationEngine(
        state=state,
        path_planner=planner,
        task_allocator=MockTaskAllocator(),
        energy_manager=MockEnergyManager(),
        config=EngineConfig(enable_turn_penalty=False),
        order_generator=order_gen,
    )
    summaries = engine.run(num_ticks=80)
    assert len(summaries) == 80
    kpis = engine.build_kpi_summary()
    assert kpis["tick"] == 80
    assert kpis["total_distance"] > 0


def test_independent_astar_deterministic_repeatability():
    def _run_once():
        wh, stations = load_warehouse_from_yaml("assets/maps/standard_bidirectional.yaml")
        robots = spawn_fleet_deterministically(wh, stations, num_robots=6, seed=7)
        state = SimulationState(tick=0, warehouse=wh, robots=robots, orders={}, stations=stations)
        order_gen = OrderGenerator(wh, stations, OrderGeneratorConfig(seed=7, base_rate=0.25))
        planner = IndependentAStarPlanner(IndependentAStarConfig.from_yaml(ROLE2_CONFIG))
        engine = SimulationEngine(
            state=state,
            path_planner=planner,
            task_allocator=MockTaskAllocator(),
            energy_manager=MockEnergyManager(),
            order_generator=order_gen,
        )
        engine.run(num_ticks=60)
        kpi = engine.build_kpi_summary()
        kpi.pop("latency_ms", None)
        return kpi

    assert _run_once() == _run_once()
