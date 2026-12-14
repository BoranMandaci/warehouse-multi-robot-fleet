from __future__ import annotations

import math
from pathlib import Path
import pytest

from src.core.engine import EngineConfig, SimulationEngine
from src.core.faults import FaultInjector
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
from src.mapf import (
    DeadlockConfig,
    DeadlockGuardedPlanner,
    DeadlockResolver,
    IndependentAStarPlanner,
    build_path_planner_from_yaml,
    find_wait_for_cycles,
)
from src.mapf.congestion_astar import CongestionAwareSTAStarPlanner

ROLE2_CONFIG = Path("simulation/configs/role2_mapf.yaml")


def _make_bay_corridor():
    spec = {
        "name": "deadlock_bay",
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


def test_deadlock_config_loads_from_yaml_and_validates():
    cfg = DeadlockConfig.from_yaml(ROLE2_CONFIG)
    assert cfg.livelock_threshold_ticks == 6
    assert cfg.local_ecbs_w == 1.3
    assert cfg.enable_sidestep is True
    assert cfg.enable_local_ecbs is True

    with pytest.raises(ValueError):
        DeadlockConfig(livelock_threshold_ticks=1)
    with pytest.raises(ValueError):
        DeadlockConfig(local_ecbs_w=0.8)


def test_wait_for_graph_detects_2_cycle_and_3_cycle():
    wfg_2 = {"R1": ["R2"], "R2": ["R1"]}
    assert find_wait_for_cycles(wfg_2) == [["R1", "R2"]]

    wfg_3 = {"R1": ["R2"], "R2": ["R3"], "R3": ["R1"], "R4": ["R1"]}
    assert find_wait_for_cycles(wfg_3) == [["R1", "R2", "R3"]]

    wfg_dag = {"R1": ["R2"], "R2": ["R3"]}
    assert find_wait_for_cycles(wfg_dag) == []


def test_deadlock_guarded_independent_astar_resolves_head_on_with_local_ecbs():
    wh, stations = _make_bay_corridor()
    # R1 ve R2 dar koridorda kafa kafaya; saf Independent A* sonsuza kadar kilitlenir.
    # DeadlockGuardedPlanner donguyu yakalayip lokal ECBS ile ikisini de hedefine ulastirir!
    robots = {
        "R1": RobotState(robot_id="R1", position=(2, 1), status=RobotStatus.MOVING_TO_PICKUP),
        "R2": RobotState(robot_id="R2", position=(3, 1), status=RobotStatus.MOVING_TO_PICKUP),
    }
    goals = {"R1": (6, 1), "R2": (1, 1)}
    state = SimulationState(tick=0, warehouse=wh, robots=robots, orders={}, stations=stations)

    guarded = DeadlockGuardedPlanner(
        IndependentAStarPlanner(),
        config=DeadlockConfig.from_yaml(ROLE2_CONFIG),
    )

    saw_deadlock_event = False
    saw_local_ecbs_recovery = False

    for t in range(1, 20):
        state.tick = t
        paths, events = guarded.plan_paths(state, goals)
        for ev in events:
            if ev.category == EventCategory.DEADLOCK and ev.metadata.get("kind") == "DEADLOCK":
                saw_deadlock_event = True
            if ev.category == EventCategory.YIELDING and ev.metadata.get("recovery") == "local_ecbs":
                saw_local_ecbs_recovery = True

        # Fiziksel adim ilerlet ve sifir carpisma kontrol et
        prev_pos = {rid: r.position for rid, r in robots.items()}
        for rid, p in paths.items():
            if len(p) >= 2:
                assert wh.is_valid_move(robots[rid].position, p[1])
                robots[rid].position = p[1]
        assert robots["R1"].position != robots["R2"].position
        assert not (
            robots["R1"].position == prev_pos["R2"]
            and robots["R2"].position == prev_pos["R1"]
        )
        if robots["R1"].position == goals["R1"] and robots["R2"].position == goals["R2"]:
            break

    assert saw_deadlock_event is True
    assert saw_local_ecbs_recovery is True
    assert robots["R1"].position == goals["R1"]
    assert robots["R2"].position == goals["R2"]


def test_deadlock_sidestep_yields_lowest_priority_robot_to_passing_bay():
    wh, stations = _make_bay_corridor()
    # R1 yuksek oncelikli (kritik batarya), R2 dusuk oncelikli ve gecis cebi (3,2)'nin ustunde (3,1)
    robots = {
        "R1": RobotState(
            robot_id="R1",
            position=(2, 1),
            status=RobotStatus.MOVING_TO_CHARGE,
            target_charging_station_id="C1",
            battery_soc=12.0,
        ),
        "R2": RobotState(
            robot_id="R2",
            position=(3, 1),
            status=RobotStatus.MOVING_TO_PICKUP,
            battery_soc=90.0,
        ),
    }
    goals = {"R1": (7, 1), "R2": (1, 1)}
    state = SimulationState(tick=1, warehouse=wh, robots=robots, orders={}, stations=stations)

    # Sadece sidestep kurtarmasi acik
    cfg = DeadlockConfig(enable_local_ecbs=False, enable_sidestep=True)
    guarded = DeadlockGuardedPlanner(IndependentAStarPlanner(), config=cfg)

    paths, events = guarded.plan_paths(state, goals)
    assert any(ev.category == EventCategory.DEADLOCK for ev in events)
    sidestep_events = [
        ev for ev in events if ev.metadata.get("recovery") == "sidestep"
    ]
    assert len(sidestep_events) == 1
    assert sidestep_events[0].metadata["yielding_robot"] == "R2"
    # Dusuk oncelikli R2 gecis cebi (3,2)'ye cekilmeli
    assert paths["R2"][1] == (3, 2)


def test_livelock_detection_flags_stagnant_robot():
    wh, stations = _make_bay_corridor()
    robots = {
        "R1": RobotState(robot_id="R1", position=(2, 1), status=RobotStatus.MOVING_TO_PICKUP),
    }
    state = SimulationState(tick=0, warehouse=wh, robots=robots, orders={}, stations=stations)
    resolver = DeadlockResolver(DeadlockConfig(livelock_threshold_ticks=3))
    goals = {"R1": (6, 1)}

    detected_livelock = False
    for t in range(1, 6):
        state.tick = t
        # Robot hep yerinde sayiyor (paths = [(2,1), (2,1)])
        det, events = resolver.detect_and_recover(state, goals, {"R1": [(2, 1), (2, 1)]})
        if "R1" in det.livelocked_robots:
            detected_livelock = True
            assert any(
                ev.category == EventCategory.DEADLOCK and ev.metadata.get("kind") == "LIVELOCK"
                for ev in events
            )
            break

    assert detected_livelock is True


def test_deadlock_guarded_planner_survives_live_breakdown_and_aisle_block():
    wh, stations = load_warehouse_from_yaml("assets/maps/narrow_aisle_passing_bays.yaml")
    robots = spawn_fleet_deterministically(wh, stations, num_robots=8, seed=42)
    state = SimulationState(tick=0, warehouse=wh, robots=robots, orders={}, stations=stations)
    order_gen = OrderGenerator(wh, stations, OrderGeneratorConfig(seed=42, base_rate=0.35))
    planner = DeadlockGuardedPlanner(
        IndependentAStarPlanner(),
        config=DeadlockConfig.from_yaml(ROLE2_CONFIG),
    )

    engine = SimulationEngine(
        state=state,
        path_planner=planner,
        task_allocator=MockTaskAllocator(),
        energy_manager=MockEnergyManager(),
        config=EngineConfig(enable_turn_penalty=False),
        order_generator=order_gen,
        fault_injector=FaultInjector(),
    )
    engine.run(num_ticks=25)
    # Operasyon ortasinda ariza ve koridor tikanmasi enjekte et
    engine.trigger_breakdown("R01", duration_ticks=20, reason="Test breakdown")
    engine.trigger_aisle_block([(4, 3)], duration_ticks=15, reason="Test aisle block")
    engine.run(num_ticks=55)

    kpis = engine.build_kpi_summary()
    assert kpis["tick"] == 80
    assert kpis["total_distance"] > 0


@pytest.mark.parametrize(
    "planner_name",
    [
        "independent_astar",
        "prioritized_st_astar",
        "congestion_astar",
        "cbs",
        "ecbs",
        "rhcr",
        "pibt",
    ],
)
def test_yaml_factory_builds_all_7_planners_and_deadlock_wrapper(planner_name: str):
    p = build_path_planner_from_yaml(ROLE2_CONFIG, planner_override=planner_name)
    assert p is not None
    guarded = build_path_planner_from_yaml(
        ROLE2_CONFIG,
        planner_override=planner_name,
        enable_deadlock_recovery=True,
    )
    assert isinstance(guarded, DeadlockGuardedPlanner)


def test_deadlock_guarded_preserves_coupled_estimate_ticks():
    wh, stations = load_warehouse_from_yaml("assets/maps/standard_bidirectional.yaml")
    robots = {"R1": RobotState(robot_id="R1", position=(1, 1), status=RobotStatus.IDLE)}
    order = Order(
        order_id="O1",
        arrival_time=0,
        due_time=50,
        priority=1,
        rack_node=(3, 2),
        target_station_id="P1",
        weight=4.0,
        status=OrderStatus.PENDING,
    )
    state = SimulationState(tick=1, warehouse=wh, robots=robots, orders={"O1": order}, stations=stations)
    guarded = DeadlockGuardedPlanner(CongestionAwareSTAStarPlanner())
    est = guarded.estimate_ticks(state, robots["R1"], order, {})
    assert math.isfinite(est) and est > 0.0
