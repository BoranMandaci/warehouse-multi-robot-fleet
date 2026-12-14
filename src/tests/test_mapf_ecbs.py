from __future__ import annotations

from pathlib import Path
import pytest

from src.core.engine import EngineConfig, SimulationEngine
from src.core.mocks import MockEnergyManager, MockTaskAllocator
from src.core.models import (
    RobotState,
    RobotStatus,
    SimulationState,
)
from src.core.order_generator import OrderGenerator, OrderGeneratorConfig
from src.core.scenario import spawn_fleet_deterministically
from src.core.warehouse import load_warehouse_from_dict, load_warehouse_from_yaml
from src.mapf.cbs import CBSConfig, ExactCBSPlanner, find_all_conflicts
from src.mapf.ecbs import ECBSConfig, ECBSPlanner

ROLE2_CONFIG = Path("simulation/configs/role2_mapf.yaml")
STANDARD_MAPS = [
    Path("assets/maps/standard_bidirectional.yaml"),
    Path("assets/maps/narrow_aisle_passing_bays.yaml"),
    Path("assets/maps/one_way_aisle.yaml"),
    Path("assets/maps/asymmetric_bottleneck.yaml"),
]


def _make_four_agent_grid():
    spec = {
        "name": "four_agent_grid",
        "default_cell_capacity": 1,
        "allow_rack_traversal": False,
        "rack_horizontal_access_only": False,
        "station_capacities": {"picking": 1, "charging": 1},
        "layout": [
            "#######",
            "#P...C#",
            "#.#.#.#",
            "#.....#",
            "#.#.#.#",
            "#.....#",
            "#######",
        ],
    }
    return load_warehouse_from_dict(spec)


def test_ecbs_loads_from_yaml_and_validates():
    cfg = ECBSConfig.from_yaml(ROLE2_CONFIG)
    assert cfg.suboptimality_w == 1.2
    assert cfg.max_ct_nodes == 2000
    assert cfg.time_limit_ms == 2000.0

    with pytest.raises(ValueError):
        ECBSConfig(suboptimality_w=0.95)
    with pytest.raises(ValueError):
        ECBSConfig(max_ct_nodes=0)


@pytest.mark.parametrize("w", [1.0, 1.2, 1.5])
def test_ecbs_satisfies_bounded_suboptimality_against_exact_cbs(w: float):
    wh, stations = _make_four_agent_grid()
    robots = {
        "R1": RobotState(robot_id="R1", position=(1, 1), status=RobotStatus.MOVING_TO_PICKUP),
        "R2": RobotState(robot_id="R2", position=(5, 1), status=RobotStatus.MOVING_TO_PICKUP),
        "R3": RobotState(robot_id="R3", position=(1, 5), status=RobotStatus.MOVING_TO_PICKUP),
        "R4": RobotState(robot_id="R4", position=(5, 5), status=RobotStatus.MOVING_TO_PICKUP),
    }
    goals = {
        "R1": (5, 5),
        "R2": (1, 5),
        "R3": (5, 1),
        "R4": (1, 1),
    }
    state = SimulationState(tick=1, warehouse=wh, robots=robots, orders={}, stations=stations)

    exact = ExactCBSPlanner(CBSConfig(max_ct_nodes=2000, time_limit_ms=2000.0))
    exact_paths, _ = exact.plan_paths(state, goals)
    assert exact.last_stats.optimal is True
    opt_cost = exact.last_stats.total_cost

    ecbs = ECBSPlanner(ECBSConfig(suboptimality_w=w, max_ct_nodes=2000, time_limit_ms=2000.0))
    ecbs_paths, _ = ecbs.plan_paths(state, goals)

    assert ecbs.last_stats.solved is True
    assert find_all_conflicts(ecbs_paths, wh.cell_capacities) == []
    for rid, g in goals.items():
        assert ecbs_paths[rid][-1] == g
    # Matematiksel sinir garantisi: maliyet <= w * OPT ve maliyet <= w * LB
    assert ecbs.last_stats.total_cost <= w * opt_cost + 1e-9
    assert ecbs.last_stats.total_cost <= w * ecbs.last_stats.lower_bound + 1e-9
    if w == 1.0:
        assert ecbs.last_stats.total_cost == opt_cost


def test_ecbs_scales_to_medium_fleet_in_warehouse():
    wh, stations = load_warehouse_from_yaml("assets/maps/standard_bidirectional.yaml")
    robots = spawn_fleet_deterministically(wh, stations, num_robots=12, seed=42)
    state = SimulationState(tick=0, warehouse=wh, robots=robots, orders={}, stations=stations)
    order_gen = OrderGenerator(wh, stations, OrderGeneratorConfig(seed=42, base_rate=0.4))
    planner = ECBSPlanner(
        ECBSConfig(suboptimality_w=1.3, max_ct_nodes=500, time_limit_ms=1000.0)
    )
    engine = SimulationEngine(
        state=state,
        path_planner=planner,
        task_allocator=MockTaskAllocator(),
        energy_manager=MockEnergyManager(),
        order_generator=order_gen,
    )
    summaries = engine.run(num_ticks=50)
    assert len(summaries) == 50
    assert engine.build_kpi_summary()["total_distance"] > 0


def test_ecbs_timeout_falls_back_safely():
    wh, stations = _make_four_agent_grid()
    robots = {
        "R1": RobotState(robot_id="R1", position=(1, 1), status=RobotStatus.MOVING_TO_PICKUP),
        "R2": RobotState(robot_id="R2", position=(5, 1), status=RobotStatus.MOVING_TO_PICKUP),
        "R3": RobotState(robot_id="R3", position=(1, 5), status=RobotStatus.MOVING_TO_PICKUP),
        "R4": RobotState(robot_id="R4", position=(5, 5), status=RobotStatus.MOVING_TO_PICKUP),
    }
    goals = {"R1": (5, 5), "R2": (1, 5), "R3": (5, 1), "R4": (1, 1)}
    state = SimulationState(tick=1, warehouse=wh, robots=robots, orders={}, stations=stations)
    planner = ECBSPlanner(ECBSConfig(suboptimality_w=1.2, max_ct_nodes=1, time_limit_ms=0.001))

    paths, events = planner.plan_paths(state, goals)
    assert planner.last_stats.timed_out is True
    assert any(ev.metadata.get("timed_out") is True for ev in events)
    next_positions = [paths[r][1] if len(paths[r]) > 1 else paths[r][0] for r in goals]
    assert len(set(next_positions)) == len(goals)


@pytest.mark.parametrize("map_path", STANDARD_MAPS, ids=lambda p: p.stem)
def test_ecbs_end_to_end_all_topologies(map_path: Path):
    wh, stations = load_warehouse_from_yaml(map_path)
    robots = spawn_fleet_deterministically(wh, stations, num_robots=6, seed=42)
    state = SimulationState(tick=0, warehouse=wh, robots=robots, orders={}, stations=stations)
    order_gen = OrderGenerator(wh, stations, OrderGeneratorConfig(seed=42, base_rate=0.3))
    planner = ECBSPlanner(ECBSConfig.from_yaml(ROLE2_CONFIG))

    engine = SimulationEngine(
        state=state,
        path_planner=planner,
        task_allocator=MockTaskAllocator(),
        energy_manager=MockEnergyManager(),
        config=EngineConfig(enable_turn_penalty=False),
        order_generator=order_gen,
    )
    summaries = engine.run(num_ticks=60)
    assert len(summaries) == 60
    assert engine.build_kpi_summary()["completed_orders"] > 0


def test_ecbs_deterministic_repeatability():
    def _run():
        wh, stations = load_warehouse_from_yaml("assets/maps/one_way_aisle.yaml")
        robots = spawn_fleet_deterministically(wh, stations, num_robots=6, seed=31)
        state = SimulationState(tick=0, warehouse=wh, robots=robots, orders={}, stations=stations)
        order_gen = OrderGenerator(wh, stations, OrderGeneratorConfig(seed=31, base_rate=0.3))
        planner = ECBSPlanner(ECBSConfig.from_yaml(ROLE2_CONFIG))
        engine = SimulationEngine(
            state=state,
            path_planner=planner,
            task_allocator=MockTaskAllocator(),
            energy_manager=MockEnergyManager(),
            order_generator=order_gen,
        )
        engine.run(num_ticks=50)
        kpi = engine.build_kpi_summary()
        kpi.pop("latency_ms", None)
        return kpi

    assert _run() == _run()
