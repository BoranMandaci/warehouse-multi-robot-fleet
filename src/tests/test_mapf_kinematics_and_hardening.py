from __future__ import annotations

import gc
import math
from pathlib import Path
import pytest

from src.core.engine import EngineConfig, SimulationEngine
from src.core.mocks import MockEnergyManager, MockTaskAllocator
from src.core.models import (
    Direction,
    EventCategory,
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
    ECBSConfig,
    ECBSPlanner,
    ExactCBSPlanner,
    IndependentAStarConfig,
    IndependentAStarPlanner,
    PIBTPlanner,
    PrioritizedSTAStarPlanner,
    RHCRConfig,
    RHCRPlanner,
)
from src.mapf.common import (
    DirectedDistanceCache,
    PriorityConfig,
    expand_kinematic_timeline,
)


def _make_corridor_with_bay():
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


# ---------------------------------------------------------------------------
# Config validation, DirectedDistanceCache weakref safety, ECBS/CBS efficiency
# ---------------------------------------------------------------------------


def test_mapf_config_validations():
    with pytest.raises(ValueError):
        PriorityConfig(critical_soc=-1.0)
    with pytest.raises(ValueError):
        PriorityConfig(critical_soc=101.0)
    with pytest.raises(ValueError):
        PriorityConfig(express_due_bonus=-5.0)
    with pytest.raises(ValueError):
        PriorityConfig(carrying_bonus=-1.0)
    with pytest.raises(ValueError):
        PriorityConfig(wait_tick_weight=math.inf)

    assert IndependentAStarConfig(max_expansions=None).max_expansions is None
    assert IndependentAStarConfig(max_expansions=100).max_expansions == 100
    with pytest.raises(ValueError):
        IndependentAStarConfig(max_expansions=0)
    with pytest.raises(ValueError):
        IndependentAStarConfig(max_expansions=-10)

    with pytest.raises(ValueError):
        DeadlockConfig(local_ecbs_max_ct_nodes=0)
    with pytest.raises(ValueError):
        DeadlockConfig(local_ecbs_max_time_horizon=1)

    with pytest.raises(ValueError):
        RHCRConfig(max_ct_nodes=0)
    with pytest.raises(ValueError):
        RHCRConfig(low_level_max_expansions=0)
    with pytest.raises(ValueError):
        RHCRConfig(alpha=-0.5)
    with pytest.raises(ValueError):
        RHCRConfig(beta=-1.0)
    with pytest.raises(ValueError):
        RHCRConfig(time_window=-1)


def test_distance_cache_weakref_purges_collected_warehouse():
    cache = DirectedDistanceCache()

    spec_short = {
        "name": "short_map",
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
    wh1, st1 = load_warehouse_from_dict(spec_short)
    s1 = SimulationState(tick=1, warehouse=wh1, robots={}, orders={}, stations=st1)
    assert cache.distance(s1, (1, 1), (3, 1)) == pytest.approx(2.0)
    assert len(cache._dist_cache) == 1

    # wh1 serbest birakildiginda weakref finalizer eski onbellek girisini temizlemeli
    del s1, wh1, st1
    gc.collect()
    assert len(cache._dist_cache) == 0
    assert len(cache._wh_refs) == 0

    spec_detour = {
        "name": "detour_map",
        "default_cell_capacity": 1,
        "allow_rack_traversal": False,
        "rack_horizontal_access_only": False,
        "station_capacities": {"picking": 1, "charging": 1},
        "layout": [
            "#####",
            "#P#C#",
            "#...#",
            "#####",
        ],
    }
    wh2, st2 = load_warehouse_from_dict(spec_detour)
    s2 = SimulationState(tick=1, warehouse=wh2, robots={}, orders={}, stations=st2)
    assert cache.distance(s2, (1, 1), (3, 1)) == pytest.approx(4.0)


def test_ecbs_focal_heap_promotion_and_cow_constraints():
    wh, stations = _make_corridor_with_bay()
    robots = {
        "R1": RobotState(robot_id="R1", position=(1, 1), status=RobotStatus.MOVING_TO_PICKUP),
        "R2": RobotState(robot_id="R2", position=(7, 1), status=RobotStatus.MOVING_TO_PICKUP),
    }
    state = SimulationState(tick=1, warehouse=wh, robots=robots, orders={}, stations=stations)
    goals = {"R1": (7, 1), "R2": (1, 1)}

    for w in (1.0, 1.2, 1.5):
        planner = ECBSPlanner(ECBSConfig(suboptimality_w=w))
        paths, _ = planner.plan_paths(state, goals)
        assert paths["R1"][-1] == (7, 1)
        assert paths["R2"][-1] == (1, 1)
        assert planner.last_stats.solved is True
        assert planner.last_stats.total_cost <= w * planner.last_stats.lower_bound + 1e-9


# ---------------------------------------------------------------------------
# Kinematics, RHCR cache/priority, external reservations, PIBT, Deadlock
# ---------------------------------------------------------------------------


def test_rhcr_preserves_cache_hits_with_turn_penalty():
    wh, stations = load_warehouse_from_yaml("assets/maps/standard_bidirectional.yaml")
    robots = {
        "R1": RobotState(
            robot_id="R1",
            position=(1, 1),
            orientation=Direction.NORTH,
            status=RobotStatus.MOVING_TO_PICKUP,
        ),
        "R2": RobotState(
            robot_id="R2",
            position=(14, 1),
            orientation=Direction.NORTH,
            status=RobotStatus.MOVING_TO_PICKUP,
        ),
    }
    state = SimulationState(
        tick=1,
        warehouse=wh,
        robots=robots,
        orders={},
        stations=stations,
        enable_turn_penalty=True,
    )
    planner = RHCRPlanner(RHCRConfig(window_w=10, replan_period_h=5, sub_solver="ecbs"))
    goals = {"R1": (14, 9), "R2": (1, 9)}

    # Engine ile ayni kinematik yurutumu: tick 1..5 arasinda donusler dahil cache hit korunmali
    engine = SimulationEngine(
        state=state,
        path_planner=planner,
        task_allocator=MockTaskAllocator(),
        energy_manager=MockEnergyManager(),
        config=EngineConfig(enable_turn_penalty=True),
    )

    # Manuel olarak 5 tick boyunca sabit hedeflerle donus + ilerleme simule et
    from src.core.engine import _direction_between, _step_turn_towards

    for t in range(1, 5):
        state.tick = t
        paths, _ = planner.plan_paths(state, goals)
        for rid, p in paths.items():
            if len(p) >= 2 and p[1] != robots[rid].position:
                rd = _direction_between(robots[rid].position, p[1])
                if rd is not None and robots[rid].orientation != rd:
                    robots[rid].orientation = _step_turn_towards(robots[rid].orientation, rd)
                else:
                    if rd is not None:
                        robots[rid].orientation = rd
                    robots[rid].position = p[1]

    assert engine is not None
    assert planner.replan_count == 1
    assert planner.cache_hit_count == 3


def test_rhcr_invalidates_cache_on_safety_hold_and_keeps_dynamic_priority():
    spec = {
        "name": "rhcr_priority",
        "default_cell_capacity": 1,
        "allow_rack_traversal": False,
        "rack_horizontal_access_only": False,
        "station_capacities": {"picking": 1, "charging": 1},
        "layout": [
            "#####",
            "#P.C#",
            "#...#",
            "#####",
        ],
    }
    wh, stations = load_warehouse_from_dict(spec)
    # Cache-hit tick'inde iki robot ayni (2,2) hucresine girmek uzereyse:
    # R2 kritik bataryali -> alfabetik R1 yerine R2 kazanmali ve hold sonrasinda cache temizlenmeli
    robots = {
        "R1": RobotState(
            robot_id="R1",
            position=(1, 2),
            status=RobotStatus.MOVING_TO_PICKUP,
            battery_soc=95.0,
        ),
        "R2": RobotState(
            robot_id="R2",
            position=(3, 2),
            status=RobotStatus.MOVING_TO_CHARGE,
            target_charging_station_id="C1",
            battery_soc=10.0,
        ),
    }
    goals = {"R1": (3, 1), "R2": (1, 1)}
    state = SimulationState(tick=2, warehouse=wh, robots=robots, orders={}, stations=stations)
    planner = RHCRPlanner(RHCRConfig(window_w=6, replan_period_h=4, sub_solver="prioritized_st_astar"))

    # Yapay olarak catismali bir onbellek penceresi enjekte et (tick=1 planlanmis, tick=2 cache-hit)
    planner._last_plan_tick = 1
    planner._cached_goals = dict(goals)
    planner._cached_obstacles = frozenset()
    planner._cached_turn_penalty = False
    planner._cached_robot_kinematics = {"R1": (False, 1), "R2": (False, 1)}
    planner._cached_paths = {
        "R1": [(1, 1), (1, 2), (2, 2), (3, 2)],
        "R2": [(3, 1), (3, 2), (2, 2), (1, 2)],
    }
    planner._cached_traces = {
        "R1": [((1, 1), Direction.NORTH, 0), ((1, 2), Direction.NORTH, 1)],
        "R2": [((3, 1), Direction.NORTH, 0), ((3, 2), Direction.NORTH, 1)],
    }

    paths, events = planner.plan_paths(state, goals)
    assert planner.cache_hit_count == 1
    # Kritik bataryali R2 (2,2)'ye ilerlemeli; alfabetik olarak onde olan R1 beklemeli!
    assert paths["R2"][1] == (2, 2)
    assert paths["R1"][1] == (1, 2)
    assert any(ev.category == EventCategory.YIELDING for ev in events)
    # Hold sonrasi kaymis pencere onbellekte tutulmamali
    assert planner._last_plan_tick is None


def test_deadlock_local_ecbs_kinematic_sync_with_turn_penalty():
    wh, stations = _make_corridor_with_bay()
    # R1 NORTH'a bakiyor (donus gerekli -> +1 tick), R2 WEST'e bakiyor (aninda hareket)
    robots = {
        "R1": RobotState(
            robot_id="R1",
            position=(2, 1),
            orientation=Direction.NORTH,
            status=RobotStatus.MOVING_TO_PICKUP,
        ),
        "R2": RobotState(
            robot_id="R2",
            position=(3, 1),
            orientation=Direction.WEST,
            status=RobotStatus.MOVING_TO_PICKUP,
        ),
    }
    state = SimulationState(
        tick=1,
        warehouse=wh,
        robots=robots,
        orders={},
        stations=stations,
        enable_turn_penalty=True,
    )
    goals = {"R1": (6, 1), "R2": (1, 1)}
    guarded = DeadlockGuardedPlanner(IndependentAStarPlanner(), config=DeadlockConfig())

    from src.core.engine import _direction_between, _step_turn_towards

    for t in range(1, 30):
        state.tick = t
        paths, _ = guarded.plan_paths(state, goals)
        prev_pos = {rid: r.position for rid, r in robots.items()}
        for rid, p in paths.items():
            if len(p) >= 2 and p[1] != robots[rid].position:
                rd = _direction_between(robots[rid].position, p[1])
                if rd is not None and robots[rid].orientation != rd:
                    robots[rid].orientation = _step_turn_towards(robots[rid].orientation, rd)
                else:
                    if rd is not None:
                        robots[rid].orientation = rd
                    robots[rid].position = p[1]
        assert robots["R1"].position != robots["R2"].position
        assert not (
            robots["R1"].position == prev_pos["R2"]
            and robots["R2"].position == prev_pos["R1"]
        )
        if robots["R1"].position == goals["R1"] and robots["R2"].position == goals["R2"]:
            break

    assert robots["R1"].position == goals["R1"]
    assert robots["R2"].position == goals["R2"]


@pytest.mark.parametrize(
    "planner_cls",
    [PrioritizedSTAStarPlanner, ExactCBSPlanner, ECBSPlanner, PIBTPlanner, RHCRPlanner],
)
def test_planners_respect_degraded_robot_hold_tick(planner_cls):
    spec = {
        "name": "degraded_corridor",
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
    # tick=1 (tek sayi), speed_divisor=2 -> R2 bu tick'te (2,1)'den ayrilamaz!
    # R1 (1,1)'den (4,1)'e giderken t=1'de (2,1)'e girmeye calismamali.
    robots = {
        "R1": RobotState(
            robot_id="R1",
            position=(1, 1),
            status=RobotStatus.MOVING_TO_PICKUP,
        ),
        "R2": RobotState(
            robot_id="R2",
            position=(2, 1),
            status=RobotStatus.MOVING_TO_PICKUP,
            is_degraded=True,
            speed_divisor=2,
        ),
    }
    state = SimulationState(tick=1, warehouse=wh, robots=robots, orders={}, stations=stations)
    planner = planner_cls()
    paths, _ = planner.plan_paths(state, {"R1": (4, 1), "R2": (4, 1)})

    tl_r1 = expand_kinematic_timeline(state, robots["R1"], paths["R1"])
    tl_r2 = expand_kinematic_timeline(state, robots["R2"], paths["R2"])
    # t=1'de R2 fiziksel olarak (2,1)'de kalir; R1 (2,1)'e basmamali!
    assert (tl_r2[1] if len(tl_r2) >= 2 else tl_r2[0]) == (2, 1)
    assert (tl_r1[1] if len(tl_r1) >= 2 else tl_r1[0]) != (2, 1)


def test_independent_astar_respects_external_reservations():
    spec = {
        "name": "ext_res_corridor",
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
    robots = {
        "R1": RobotState(robot_id="R1", position=(1, 1), status=RobotStatus.MOVING_TO_PICKUP),
    }
    state = SimulationState(tick=1, warehouse=wh, robots=robots, orders={}, stations=stations)
    planner = IndependentAStarPlanner()

    # 1) Harici vertex rezervasyonu: (2,1) t=1'de rezerveli -> R1 beklemeli
    paths_v, _ = planner.plan_paths(
        state,
        {"R1": (3, 1)},
        reservations={"vertex": {((2, 1), 1): ["EXT"]}},
    )
    assert paths_v["R1"][1] == (1, 1)

    # 2) Harici kenar rezervasyonu: (2,1)->(1,1) t=0'da rezerveli (swap) -> R1 beklemeli
    paths_e, _ = planner.plan_paths(
        state,
        {"R1": (3, 1)},
        reservations={"edge": {((2, 1), (1, 1), 0): ["EXT"]}},
    )
    assert paths_e["R1"][1] == (1, 1)


def test_pibt_respects_edge_reservations_and_reverts_inheritance_count():
    spec = {
        "name": "pibt_edge_and_rollback",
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
    # A) Harici kenar rezervasyonu: (2,1)->(1,1) t=0'da rezerveli -> R1 (1,1)->(2,1) swap yapmamali
    robots_edge = {
        "R1": RobotState(robot_id="R1", position=(1, 1), status=RobotStatus.MOVING_TO_PICKUP),
    }
    state_edge = SimulationState(tick=1, warehouse=wh, robots=robots_edge, orders={}, stations=stations)
    pibt = PIBTPlanner()
    paths_e, _ = pibt.plan_paths(
        state_edge,
        {"R1": (4, 1)},
        reservations={"edge": {((2, 1), (1, 1), 0): ["EXT"]}},
    )
    assert paths_e["R1"][1] == (1, 1)

    # B) Basarisiz ozyinelemeli rollback: R1 -> R2 -> R3 -> BROKEN R4 (duvara dayali).
    # R2'nin R3'u itmesi basarisiz oldugunda tum zincir geri alinmali ve inheritance_count == 0 olmali!
    robots_rb = {
        "R1": RobotState(robot_id="R1", position=(1, 1), status=RobotStatus.MOVING_TO_PICKUP),
        "R2": RobotState(robot_id="R2", position=(2, 1), status=RobotStatus.MOVING_TO_PICKUP),
        "R3": RobotState(robot_id="R3", position=(3, 1), status=RobotStatus.MOVING_TO_PICKUP),
        "R4": RobotState(robot_id="R4", position=(4, 1), status=RobotStatus.BROKEN),
    }
    state_rb = SimulationState(tick=1, warehouse=wh, robots=robots_rb, orders={}, stations=stations)
    pibt_rb = PIBTPlanner()
    paths_rb, _ = pibt_rb.plan_paths(
        state_rb,
        {"R1": (4, 1), "R2": (4, 1), "R3": (4, 1)},
    )
    assert pibt_rb.last_inheritance_count == 0
    assert paths_rb["R1"][1] == (1, 1)


def test_deadlock_oscillation_timing_3_cycle_and_wait_path_reservation():
    wh, stations = load_warehouse_from_yaml("assets/maps/standard_bidirectional.yaml")
    goals = {"R1": (10, 5)}

    # 1) 2-hucreli salinim: threshold=6 ise tam 6. gozlemde (11 yerine 6 tick'te) yakalanmali!
    robots_2 = {
        "R1": RobotState(robot_id="R1", position=(2, 1), status=RobotStatus.MOVING_TO_PICKUP),
    }
    state_2 = SimulationState(tick=0, warehouse=wh, robots=robots_2, orders={}, stations=stations)
    res_2 = DeadlockResolver(DeadlockConfig(livelock_threshold_ticks=6))
    osc_2 = [(2, 1), (3, 1), (2, 1), (3, 1), (2, 1), (3, 1)]
    detected_at = None
    for idx, pos in enumerate(osc_2, start=1):
        state_2.tick = idx
        robots_2["R1"].position = pos
        det, _ = res_2.detect_and_recover(state_2, goals, {"R1": [pos, (4, 1)]})
        if "R1" in det.livelocked_robots:
            detected_at = idx
            break
    assert detected_at == 6

    # 2) 3-hucreli dongu (A->B->C->A->B->C): 6. adimda yakalanmali!
    robots_3 = {
        "R1": RobotState(robot_id="R1", position=(2, 1), status=RobotStatus.MOVING_TO_PICKUP),
    }
    state_3 = SimulationState(tick=0, warehouse=wh, robots=robots_3, orders={}, stations=stations)
    res_3 = DeadlockResolver(DeadlockConfig(livelock_threshold_ticks=6))
    osc_3 = [(2, 1), (3, 1), (3, 2), (2, 1), (3, 1), (3, 2)]
    detected_3 = None
    for idx, pos in enumerate(osc_3, start=1):
        state_3.tick = idx
        robots_3["R1"].position = pos
        det, _ = res_3.detect_and_recover(state_3, goals, {"R1": [pos, (4, 1)]})
        if "R1" in det.livelocked_robots:
            detected_3 = idx
            break
    assert detected_3 == 6

    # 3) Beklemeden sonra yeni hucrelere kacis (A,A,A,A,B,C) yanlis pozitif vermemeli!
    robots_esc = {
        "R1": RobotState(robot_id="R1", position=(2, 1), status=RobotStatus.MOVING_TO_PICKUP),
    }
    state_esc = SimulationState(tick=0, warehouse=wh, robots=robots_esc, orders={}, stations=stations)
    res_esc = DeadlockResolver(DeadlockConfig(livelock_threshold_ticks=6))
    escape_seq = [(2, 1), (2, 1), (2, 1), (2, 1), (3, 1), (4, 1)]
    for idx, pos in enumerate(escape_seq, start=1):
        state_esc.tick = idx
        robots_esc["R1"].position = pos
        det, _ = res_esc.detect_and_recover(state_esc, goals, {"R1": [pos, (5, 1)]})
        assert "R1" not in det.livelocked_robots

    # 4) 2-elemanli bekleme yolu [pos, pos] t>=2 icin dusurulmemeli!
    spec_wait = {
        "name": "two_bays_wait_path",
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
    wh_w, st_w = load_warehouse_from_dict(spec_wait)
    robots_w = {
        "R1": RobotState(robot_id="R1", position=(2, 1), status=RobotStatus.MOVING_TO_PICKUP),
        "R2": RobotState(robot_id="R2", position=(3, 1), status=RobotStatus.MOVING_TO_PICKUP),
        "R_WAIT": RobotState(robot_id="R_WAIT", position=(3, 2), status=RobotStatus.MOVING_TO_PICKUP),
    }
    state_w = SimulationState(tick=1, warehouse=wh_w, robots=robots_w, orders={}, stations=st_w)
    resolver_w = DeadlockResolver(DeadlockConfig())
    # R_WAIT aktif ama 2-elemanli bekleme yolunda: [(3,2), (3,2)] -> t>=2'de de (3,2) dolu kalmali!
    paths_w = {
        "R1": [(2, 1), (3, 1)],
        "R2": [(3, 1), (2, 1)],
        "R_WAIT": [(3, 2), (3, 2)],
    }
    goals_w = {"R1": (6, 1), "R2": (1, 1), "R_WAIT": (7, 1)}
    _, _ = resolver_w.detect_and_recover(state_w, goals_w, paths_w)
    assert (3, 2) not in paths_w["R1"]
    assert (3, 2) not in paths_w["R2"]
    assert (5, 2) in paths_w["R2"]
