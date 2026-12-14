from __future__ import annotations

from pathlib import Path
import pytest

from src.core.engine import EngineConfig, SimulationEngine
from src.core.faults import FaultInjector, FaultType, ScheduledFault
from src.core.models import RobotState, RobotStatus, SimulationState
from src.core.order_generator import OrderGenerator, OrderGeneratorConfig
from src.core.scenario import spawn_fleet_deterministically
from src.core.warehouse import load_warehouse_from_dict, load_warehouse_from_yaml
from src.energy_moo.charging_policies import WarehouseEnergyManager
from src.mapf import build_path_planner_from_yaml
from src.mapf.common import compute_path_cost
from src.scheduling.architecture_modes import CoupledAllocator
from src.scheduling.contingency_handler import ContingencyHandler
from src.scheduling.greedy_allocator import GreedyAllocator

ROLE2_CONFIG = Path("simulation/configs/role2_mapf.yaml")
ALL_PLANNERS = [
    "independent_astar",
    "prioritized_st_astar",
    "congestion_astar",
    "cbs",
    "ecbs",
    "rhcr",
    "pibt",
]


@pytest.mark.parametrize("planner_name", ALL_PLANNERS)
def test_all_planners_escape_when_aisle_blocked_drops_on_healthy_robot(planner_name: str):
    wh, stations = load_warehouse_from_yaml("assets/maps/standard_bidirectional.yaml")
    robots = {
        "R1": RobotState(robot_id="R1", position=(2, 1), status=RobotStatus.MOVING_TO_PICKUP),
    }
    state = SimulationState(
        tick=1,
        warehouse=wh,
        robots=robots,
        orders={},
        stations=stations,
        blocked_cells={(2, 1)},
    )
    planner = build_path_planner_from_yaml(ROLE2_CONFIG, planner_override=planner_name)
    paths, _ = planner.plan_paths(state, {"R1": (8, 1)})

    path = paths["R1"]
    assert path[0] == (2, 1)
    assert len(path) >= 2 and path[1] != (2, 1)
    # Kapali baslangic hucresinden ciktiktan sonra bir daha geri girmemeli
    assert (2, 1) not in path[1:]
    for u, v in zip(path, path[1:]):
        assert wh.is_valid_move(u, v)


@pytest.mark.parametrize("planner_name", ["cbs", "ecbs"])
def test_cbs_and_ecbs_report_true_weighted_graph_cost(planner_name: str):
    spec = {
        "name": "weighted_corridor",
        "default_cell_capacity": 1,
        "allow_rack_traversal": False,
        "rack_horizontal_access_only": False,
        "station_capacities": {"picking": 1, "charging": 1},
        "layout": [
            "#####",
            "#P.C#",
            "#####",
        ],
    }
    wh, stations = load_warehouse_from_dict(spec)
    wh.adjacency[(1, 1)][(2, 1)] = 5.0
    robots = {
        "R1": RobotState(robot_id="R1", position=(1, 1), status=RobotStatus.MOVING_TO_PICKUP),
    }
    state = SimulationState(tick=1, warehouse=wh, robots=robots, orders={}, stations=stations)
    planner = build_path_planner_from_yaml(ROLE2_CONFIG, planner_override=planner_name)
    paths, _ = planner.plan_paths(state, {"R1": (3, 1)})

    expected_cost = compute_path_cost(wh, paths["R1"])
    assert expected_cost == pytest.approx(6.0)
    assert planner.last_stats.total_cost == pytest.approx(expected_cost)
    if planner_name == "ecbs":
        assert planner.last_stats.lower_bound <= planner.last_stats.total_cost + 1e-9
        assert (
            planner.last_stats.total_cost
            <= planner.last_stats.suboptimality_w * planner.last_stats.lower_bound + 1e-9
        )


def test_pibt_transactional_rollback_on_multi_capacity_cell():
    spec = {
        "name": "cap2_rollback",
        "default_cell_capacity": 2,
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
    # R1 (1,1) -> (2,1) girmek istiyor; (2,1)'de R2 ve R3 var (cap=2 dolu).
    # (3,1)'de R4, (4,1)'de kirik R5 var (duvara/arizaya dayali) -> geri alma alt zinciri temizlemeli.
    robots = {
        "R1": RobotState(
            robot_id="R1",
            position=(1, 1),
            status=RobotStatus.MOVING_TO_CHARGE,
            target_charging_station_id="C1",
            battery_soc=5.0,
        ),
        "R2": RobotState(robot_id="R2", position=(2, 1), status=RobotStatus.MOVING_TO_PICKUP),
        "R3": RobotState(robot_id="R3", position=(2, 1), status=RobotStatus.MOVING_TO_PICKUP),
        "R4": RobotState(robot_id="R4", position=(3, 1), status=RobotStatus.BROKEN),
        "R5": RobotState(robot_id="R5", position=(4, 1), status=RobotStatus.BROKEN),
    }
    state = SimulationState(
        tick=1,
        warehouse=wh,
        robots=robots,
        orders={},
        stations=stations,
        blocked_cells={(3, 1), (4, 1)},
    )
    planner = build_path_planner_from_yaml(ROLE2_CONFIG, planner_override="pibt")
    paths, _ = planner.plan_paths(state, {"R1": (2, 1), "R2": (1, 1), "R3": (1, 1)})

    # Hicbir hucrede kapasite asimi veya kenar takasi olmamali
    next_occ: dict[tuple[int, int], int] = {}
    for rid, p in paths.items():
        nxt = p[1] if len(p) >= 2 else p[0]
        next_occ[nxt] = next_occ.get(nxt, 0) + 1
        assert next_occ[nxt] <= wh.cell_capacities.get(nxt, 1)


@pytest.mark.parametrize("planner_name", ["congestion_astar", "rhcr", "pibt"])
def test_full_cross_role_stack_with_faults_and_turn_penalty(planner_name: str):
    wh, stations = load_warehouse_from_yaml("assets/maps/narrow_aisle_passing_bays.yaml")
    robots = spawn_fleet_deterministically(
        wh, stations, num_robots=6, seed=42, initial_battery_soc=45.0
    )
    state = SimulationState(tick=0, warehouse=wh, robots=robots, orders={}, stations=stations)
    order_gen = OrderGenerator(wh, stations, OrderGeneratorConfig(seed=42, base_rate=0.4))
    faults = FaultInjector(
        [
            ScheduledFault(15, FaultType.BREAKDOWN, target_robot_id="R01", duration_ticks=15),
            ScheduledFault(20, FaultType.DEGRADED, target_robot_id="R02", speed_divisor=3, duration_ticks=20),
            ScheduledFault(25, FaultType.AISLE_BLOCKED, target_cells=[(4, 3)], duration_ticks=15),
        ]
    )
    planner = build_path_planner_from_yaml(
        ROLE2_CONFIG,
        planner_override=planner_name,
        enable_deadlock_recovery=True,
    )
    energy = WarehouseEnergyManager({"energy": {"charging_policy": "proactive"}})
    allocator = CoupledAllocator(
        GreedyAllocator(),
        planner,
        energy.quote_assignment,
        congestion_threshold_ticks=4.0,
        min_improvement=1.0,
        energy_weight=1.0,
        queue_weight=1.0,
    )
    engine = SimulationEngine(
        state=state,
        path_planner=planner,
        task_allocator=allocator,
        energy_manager=energy,
        config=EngineConfig(enable_turn_penalty=True),
        order_generator=order_gen,
        fault_injector=faults,
        handover_policy=ContingencyHandler(degraded_after_ticks=3),
    )
    engine.run(num_ticks=80)
    kpis = engine.build_kpi_summary()
    assert kpis["tick"] == 80
    assert kpis["completed_orders"] > 0


def test_deadlock_local_ecbs_skips_passing_bay_occupied_by_idle_robot():
    spec = {
        "name": "two_bays_one_idle",
        "default_cell_capacity": 1,
        "allow_rack_traversal": False,
        "rack_horizontal_access_only": False,
        "station_capacities": {"picking": 1, "charging": 1},
        "layout": [
            "#########",
            "#P.....C#",
            "###B#B###",
            "#########",
        ],
    }
    wh, stations = load_warehouse_from_dict(spec)
    # (3,2) cebinde IDLE robot oturuyor; (5,2) cebi bos!
    robots = {
        "R1": RobotState(robot_id="R1", position=(2, 1), status=RobotStatus.MOVING_TO_PICKUP),
        "R2": RobotState(robot_id="R2", position=(3, 1), status=RobotStatus.MOVING_TO_PICKUP),
        "R_IDLE": RobotState(robot_id="R_IDLE", position=(3, 2), status=RobotStatus.IDLE),
    }
    state = SimulationState(tick=1, warehouse=wh, robots=robots, orders={}, stations=stations)
    planner = build_path_planner_from_yaml(
        ROLE2_CONFIG,
        planner_override="independent_astar",
        enable_deadlock_recovery=True,
    )
    paths, _ = planner.plan_paths(state, {"R1": (6, 1), "R2": (1, 1)})

    # Lokal ECBS dolu (3,2) cebine girmemeli; R2 (4,1) yonune ilerleyip bos (5,2) cebini kullanmali
    assert (3, 2) not in paths["R1"]
    assert (3, 2) not in paths["R2"]
    assert (5, 2) in paths["R2"]
    assert paths["R2"][1] == (4, 1)
    assert paths["R1"][1] == (3, 1)

