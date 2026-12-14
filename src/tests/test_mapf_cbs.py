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
from src.core.warehouse import load_warehouse_from_dict, load_warehouse_from_yaml
from src.mapf.cbs import CBSConfig, ExactCBSPlanner, find_all_conflicts

ROLE2_CONFIG = Path("simulation/configs/role2_mapf.yaml")
STANDARD_MAPS = [
    Path("assets/maps/standard_bidirectional.yaml"),
    Path("assets/maps/narrow_aisle_passing_bays.yaml"),
    Path("assets/maps/one_way_aisle.yaml"),
    Path("assets/maps/asymmetric_bottleneck.yaml"),
]


def _make_asymmetric_bay_corridor():
    """Gecis cebi (3,2) sol taraftaki robota yakin; sagdaki robot yetisemez.
    Prioritized Planning R1'e oncelik verirse basarisiz olur; Exact CBS kesin optimal cozumu bulur.
    """
    spec = {
        "name": "asym_bay",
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


def _make_cross_intersection():
    spec = {
        "name": "cross",
        "default_cell_capacity": 1,
        "allow_rack_traversal": False,
        "rack_horizontal_access_only": False,
        "station_capacities": {"picking": 1, "charging": 1},
        "layout": [
            "#####",
            "##P##",
            "#...#",
            "##C##",
            "#####",
        ],
    }
    return load_warehouse_from_dict(spec)


def test_cbs_loads_from_yaml_and_validates():
    cfg = CBSConfig.from_yaml(ROLE2_CONFIG)
    assert cfg.max_ct_nodes == 2000
    assert cfg.time_limit_ms == 2000.0
    assert cfg.max_time_horizon == 120

    with pytest.raises(ValueError):
        CBSConfig(max_ct_nodes=0)
    with pytest.raises(ValueError):
        CBSConfig(time_limit_ms=-5.0)


def test_exact_cbs_finds_optimal_cross_intersection_sic():
    wh, stations = _make_cross_intersection()
    # R1: (1,2) -> (3,2) [dist 2], R2: (2,1) -> (2,3) [dist 2]
    # Her ikisi t=1'de (2,2)'de carpismak ister. Kesin optimal SIC = 2 + 3 = 5.
    robots = {
        "R1": RobotState(robot_id="R1", position=(1, 2), status=RobotStatus.MOVING_TO_PICKUP),
        "R2": RobotState(robot_id="R2", position=(2, 1), status=RobotStatus.MOVING_TO_PICKUP),
    }
    state = SimulationState(tick=1, warehouse=wh, robots=robots, orders={}, stations=stations)
    planner = ExactCBSPlanner(CBSConfig.from_yaml(ROLE2_CONFIG))

    paths, _ = planner.plan_paths(state, {"R1": (3, 2), "R2": (2, 3)})
    assert planner.last_stats.optimal is True
    assert planner.last_stats.total_cost == 5.0
    assert find_all_conflicts(paths, wh.cell_capacities) == []
    assert paths["R1"][-1] == (3, 2)
    assert paths["R2"][-1] == (2, 3)


def test_exact_cbs_solves_asymmetric_passing_bay_where_fixed_priority_fails():
    wh, stations = _make_asymmetric_bay_corridor()
    # R1 (2,1) -> (6,1) [dist 4], R2 (5,1) -> (2,1) [dist 3]
    # R2 gecis cebi (3,2)'ye R1'den once yetisemez; Exact CBS R1'i cebe cekip kesin optimal cozumu bulur!
    robots = {
        "R1": RobotState(robot_id="R1", position=(2, 1), status=RobotStatus.CARRYING),
        "R2": RobotState(robot_id="R2", position=(5, 1), status=RobotStatus.MOVING_TO_PICKUP),
    }
    state = SimulationState(tick=1, warehouse=wh, robots=robots, orders={}, stations=stations)
    planner = ExactCBSPlanner(CBSConfig.from_yaml(ROLE2_CONFIG))

    paths, events = planner.plan_paths(state, {"R1": (6, 1), "R2": (2, 1)})
    assert planner.last_stats.optimal is True
    assert planner.last_stats.ct_nodes_expanded >= 2
    assert find_all_conflicts(paths, wh.cell_capacities) == []
    assert (3, 2) in paths["R1"]
    assert paths["R1"][-1] == (6, 1)
    assert paths["R2"][-1] == (2, 1)
    assert any(ev.category == EventCategory.ROUTING and ev.metadata.get("optimal") for ev in events)


def test_exact_cbs_handles_node_limit_timeout_gracefully_with_fallback():
    wh, stations = _make_asymmetric_bay_corridor()
    robots = {
        "R1": RobotState(robot_id="R1", position=(2, 1), status=RobotStatus.MOVING_TO_PICKUP),
        "R2": RobotState(robot_id="R2", position=(5, 1), status=RobotStatus.MOVING_TO_PICKUP),
    }
    state = SimulationState(tick=1, warehouse=wh, robots=robots, orders={}, stations=stations)
    # 1 dugum limiti catismali ornekte zorunlu olarak limit asimi uretir
    planner = ExactCBSPlanner(CBSConfig(max_ct_nodes=1, time_limit_ms=500.0))

    paths, events = planner.plan_paths(state, {"R1": (6, 1), "R2": (2, 1)})
    assert planner.last_stats.timed_out is True
    assert planner.last_stats.optimal is False
    assert any(ev.metadata.get("timed_out") is True for ev in events)
    # Yedek cozum t -> t+1 tek adimda carpisma icermemeli
    assert paths["R1"][0] == (2, 1) and paths["R2"][0] == (5, 1)
    n1 = paths["R1"][1] if len(paths["R1"]) > 1 else paths["R1"][0]
    n2 = paths["R2"][1] if len(paths["R2"]) > 1 else paths["R2"][0]
    assert n1 != n2


def test_exact_cbs_handles_shared_picking_station_goal_safely():
    wh, stations = _make_asymmetric_bay_corridor()
    p_pos = stations["P1"].position
    robots = {
        "R1": RobotState(robot_id="R1", position=(3, 1), status=RobotStatus.CARRYING),
        "R2": RobotState(robot_id="R2", position=(5, 1), status=RobotStatus.CARRYING),
    }
    state = SimulationState(tick=1, warehouse=wh, robots=robots, orders={}, stations=stations)
    planner = ExactCBSPlanner(CBSConfig.from_yaml(ROLE2_CONFIG))

    # Her iki robot da P1 istasyonuna gidiyor
    paths, _ = planner.plan_paths(state, {"R1": p_pos, "R2": p_pos})
    assert paths["R1"][-1] == p_pos
    assert paths["R2"][0] == (5, 1)
    assert paths["R2"][1] != paths["R1"][1]


@pytest.mark.parametrize("map_path", STANDARD_MAPS, ids=lambda p: p.stem)
def test_exact_cbs_end_to_end_all_topologies(map_path: Path):
    wh, stations = load_warehouse_from_yaml(map_path)
    robots = spawn_fleet_deterministically(wh, stations, num_robots=5, seed=42)
    state = SimulationState(tick=0, warehouse=wh, robots=robots, orders={}, stations=stations)
    order_gen = OrderGenerator(wh, stations, OrderGeneratorConfig(seed=42, base_rate=0.25))
    planner = ExactCBSPlanner(CBSConfig.from_yaml(ROLE2_CONFIG))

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


def test_exact_cbs_deterministic_repeatability():
    def _run():
        wh, stations = load_warehouse_from_yaml("assets/maps/narrow_aisle_passing_bays.yaml")
        robots = spawn_fleet_deterministically(wh, stations, num_robots=4, seed=23)
        state = SimulationState(tick=0, warehouse=wh, robots=robots, orders={}, stations=stations)
        order_gen = OrderGenerator(wh, stations, OrderGeneratorConfig(seed=23, base_rate=0.25))
        planner = ExactCBSPlanner(CBSConfig.from_yaml(ROLE2_CONFIG))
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
