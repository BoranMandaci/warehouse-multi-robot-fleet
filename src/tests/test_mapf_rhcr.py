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
from src.core.warehouse import load_warehouse_from_yaml
from src.mapf.cbs import find_all_conflicts
from src.mapf.rhcr import RHCRConfig, RHCRPlanner

ROLE2_CONFIG = Path("simulation/configs/role2_mapf.yaml")
STANDARD_MAPS = [
    Path("assets/maps/standard_bidirectional.yaml"),
    Path("assets/maps/narrow_aisle_passing_bays.yaml"),
    Path("assets/maps/one_way_aisle.yaml"),
    Path("assets/maps/asymmetric_bottleneck.yaml"),
]


def test_rhcr_loads_from_yaml_and_validates():
    cfg = RHCRConfig.from_yaml(ROLE2_CONFIG)
    assert cfg.window_w == 10
    assert cfg.replan_period_h == 5
    assert cfg.sub_solver == "ecbs"
    assert cfg.suboptimality_w == 1.2

    with pytest.raises(ValueError):
        RHCRConfig(window_w=5, replan_period_h=6)
    with pytest.raises(ValueError):
        RHCRConfig(sub_solver="invalid_solver")


def test_rhcr_reuses_window_plan_for_h_ticks_and_replans_on_obstacle():
    wh, stations = load_warehouse_from_yaml("assets/maps/standard_bidirectional.yaml")
    robots = {
        "R1": RobotState(robot_id="R1", position=(1, 1), status=RobotStatus.MOVING_TO_PICKUP),
        "R2": RobotState(robot_id="R2", position=(14, 1), status=RobotStatus.MOVING_TO_PICKUP),
    }
    goals = {"R1": (14, 9), "R2": (1, 9)}
    state = SimulationState(tick=1, warehouse=wh, robots=robots, orders={}, stations=stations)
    planner = RHCRPlanner(RHCRConfig(window_w=10, replan_period_h=5, sub_solver="ecbs"))

    # Tick 1: ilk pencere planlamasi
    paths, _ = planner.plan_paths(state, goals)
    assert planner.replan_count == 1
    assert planner.cache_hit_count == 0
    assert find_all_conflicts(paths, wh.cell_capacities, horizon_limit=10) == []

    # Tick 2, 3, 4: hedef ve engel ayni -> onbellek kullanilmali (replan_count artmaz)
    for t in (2, 3, 4):
        for rid in goals:
            if len(paths[rid]) >= 2:
                robots[rid].position = paths[rid][1]
        state.tick = t
        paths, _ = planner.plan_paths(state, goals)

    assert planner.replan_count == 1
    assert planner.cache_hit_count == 3

    # Tick 5: dinamik engel (blocked_cells) eklenirse hemen yeniden planlanmali
    for rid in goals:
        if len(paths[rid]) >= 2:
            robots[rid].position = paths[rid][1]
    state.tick = 5
    state.blocked_cells.add((8, 5))
    paths, _ = planner.plan_paths(state, goals)
    assert planner.replan_count == 2


@pytest.mark.parametrize("sub_solver", ["ecbs", "prioritized_st_astar", "congestion_astar"])
def test_rhcr_supports_all_sub_solvers_end_to_end(sub_solver: str):
    wh, stations = load_warehouse_from_yaml("assets/maps/narrow_aisle_passing_bays.yaml")
    robots = spawn_fleet_deterministically(wh, stations, num_robots=8, seed=42)
    state = SimulationState(tick=0, warehouse=wh, robots=robots, orders={}, stations=stations)
    order_gen = OrderGenerator(wh, stations, OrderGeneratorConfig(seed=42, base_rate=0.35))
    planner = RHCRPlanner(
        RHCRConfig(
            window_w=8,
            replan_period_h=4,
            sub_solver=sub_solver,
            suboptimality_w=1.3,
        )
    )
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
    assert engine.build_kpi_summary()["completed_orders"] > 0
    assert planner.cache_hit_count > 0


def test_rhcr_scales_to_25_robots_in_warehouse():
    wh, stations = load_warehouse_from_yaml("assets/maps/standard_bidirectional.yaml")
    robots = spawn_fleet_deterministically(wh, stations, num_robots=25, seed=7)
    state = SimulationState(tick=0, warehouse=wh, robots=robots, orders={}, stations=stations)
    order_gen = OrderGenerator(wh, stations, OrderGeneratorConfig(seed=7, base_rate=0.6))
    planner = RHCRPlanner(
        RHCRConfig(
            window_w=8,
            replan_period_h=4,
            sub_solver="prioritized_st_astar",
        )
    )
    engine = SimulationEngine(
        state=state,
        path_planner=planner,
        task_allocator=MockTaskAllocator(),
        energy_manager=MockEnergyManager(),
        order_generator=order_gen,
    )
    summaries = engine.run(num_ticks=60)
    assert len(summaries) == 60
    assert engine.build_kpi_summary()["total_distance"] > 0


@pytest.mark.parametrize("map_path", STANDARD_MAPS, ids=lambda p: p.stem)
def test_rhcr_end_to_end_all_topologies(map_path: Path):
    wh, stations = load_warehouse_from_yaml(map_path)
    robots = spawn_fleet_deterministically(wh, stations, num_robots=8, seed=42)
    state = SimulationState(tick=0, warehouse=wh, robots=robots, orders={}, stations=stations)
    order_gen = OrderGenerator(wh, stations, OrderGeneratorConfig(seed=42, base_rate=0.35))
    planner = RHCRPlanner(RHCRConfig.from_yaml(ROLE2_CONFIG))

    engine = SimulationEngine(
        state=state,
        path_planner=planner,
        task_allocator=MockTaskAllocator(),
        energy_manager=MockEnergyManager(),
        order_generator=order_gen,
    )
    summaries = engine.run(num_ticks=80)
    assert len(summaries) == 80
    assert engine.build_kpi_summary()["completed_orders"] > 0


def test_rhcr_deterministic_repeatability():
    def _run():
        wh, stations = load_warehouse_from_yaml("assets/maps/asymmetric_bottleneck.yaml")
        robots = spawn_fleet_deterministically(wh, stations, num_robots=8, seed=13)
        state = SimulationState(tick=0, warehouse=wh, robots=robots, orders={}, stations=stations)
        order_gen = OrderGenerator(wh, stations, OrderGeneratorConfig(seed=13, base_rate=0.3))
        planner = RHCRPlanner(RHCRConfig.from_yaml(ROLE2_CONFIG))
        engine = SimulationEngine(
            state=state,
            path_planner=planner,
            task_allocator=MockTaskAllocator(),
            energy_manager=MockEnergyManager(),
            order_generator=order_gen,
        )
        engine.run(num_ticks=70)
        kpi = engine.build_kpi_summary()
        kpi.pop("latency_ms", None)
        return kpi

    assert _run() == _run()
