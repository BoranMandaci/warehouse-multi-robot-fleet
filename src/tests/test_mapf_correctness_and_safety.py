from __future__ import annotations

from pathlib import Path
import pytest

from src.core.models import (
    CellType,
    EventCategory,
    RobotState,
    RobotStatus,
    SimulationState,
)
from src.core.warehouse import load_warehouse_from_dict, load_warehouse_from_yaml
from src.mapf import (
    CBSConfig,
    CongestionAwareSTAStarPlanner,
    DeadlockConfig,
    DeadlockResolver,
    ECBSConfig,
    ECBSPlanner,
    ExactCBSPlanner,
    PrioritizedSTAStarConfig,
    PrioritizedSTAStarPlanner,
    RHCRConfig,
    RHCRPlanner,
)
from src.mapf.cbs import find_all_conflicts
from src.mapf.common import (
    DirectedDistanceCache,
    ReservationTable,
    compute_path_cost,
)
from src.mapf.ecbs import ecbs_low_level_focal_search


def test_rhcr_ecbs_no_vertex_collision_on_shared_goal_queued_robots():
    wh, stations = load_warehouse_from_yaml("assets/maps/mini_warehouse.yaml")
    robots = {
        "R1": RobotState(robot_id="R1", position=(2, 1), status=RobotStatus.MOVING_TO_PICKUP),
        "R2": RobotState(robot_id="R2", position=(4, 1), status=RobotStatus.MOVING_TO_PICKUP),
    }
    state = SimulationState(tick=1, warehouse=wh, robots=robots, orders={}, stations=stations)
    planner = RHCRPlanner(RHCRConfig(window_w=6, replan_period_h=3, sub_solver="ecbs"))

    paths, _ = planner.plan_paths(state, {"R1": (1, 1), "R2": (1, 1)})
    conflicts = find_all_conflicts(paths, wh.cell_capacities, horizon_limit=6)
    assert conflicts == []


def test_deadlock_resolver_exempts_legitimate_charging_and_picking_station_queues():
    spec = {
        "name": "station_queue_map",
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
    wh, stations = load_warehouse_from_dict(spec)
    c1_pos = stations["C1"].position  # (7, 1)
    p1_pos = stations["P1"].position  # (1, 1)
    stations["C1"].active_robots.append("R1")

    # R1 C1'de sarj oluyor; R2 hemen onunde (6,1), R3 de R2 arkasinda (5,1) sarj kuyrugunda.
    # R4 P1'de toplama/teslim isleminde; R5 hemen onunde (2,1) istasyon kuyrugunda.
    robots = {
        "R1": RobotState(
            robot_id="R1",
            position=c1_pos,
            status=RobotStatus.CHARGING,
            target_charging_station_id="C1",
            battery_soc=20.0,
        ),
        "R2": RobotState(
            robot_id="R2",
            position=(6, 1),
            status=RobotStatus.MOVING_TO_CHARGE,
            target_charging_station_id="C1",
            battery_soc=25.0,
        ),
        "R3": RobotState(
            robot_id="R3",
            position=(5, 1),
            status=RobotStatus.MOVING_TO_CHARGE,
            target_charging_station_id="C1",
            battery_soc=28.0,
        ),
        "R4": RobotState(
            robot_id="R4",
            position=p1_pos,
            status=RobotStatus.CARRYING,
            remaining_action_ticks=10,
        ),
        "R5": RobotState(
            robot_id="R5",
            position=(2, 1),
            status=RobotStatus.CARRYING,
        ),
    }
    goals = {
        "R1": c1_pos,
        "R2": c1_pos,
        "R3": c1_pos,
        "R4": p1_pos,
        "R5": p1_pos,
    }
    state = SimulationState(tick=0, warehouse=wh, robots=robots, orders={}, stations=stations)
    resolver = DeadlockResolver(DeadlockConfig(livelock_threshold_ticks=6))

    for t in range(1, 12):
        state.tick = t
        paths = {
            "R1": [c1_pos],
            "R2": [(6, 1), (6, 1)],
            "R3": [(5, 1), (5, 1)],
            "R4": [p1_pos],
            "R5": [(2, 1), (2, 1)],
        }
        det, events = resolver.detect_and_recover(state, goals, paths)
        assert det.livelocked_robots == []
        assert not any(ev.category == EventCategory.DEADLOCK for ev in events)
        # Hicbir kuyruk robotu istasyon onunden kovulmamali
        assert paths["R2"] == [(6, 1), (6, 1)]
        assert paths["R3"] == [(5, 1), (5, 1)]
        assert paths["R5"] == [(2, 1), (2, 1)]


@pytest.mark.parametrize(
    "planner_factory",
    [
        lambda: PrioritizedSTAStarPlanner(),
        lambda: CongestionAwareSTAStarPlanner(),
        lambda: ExactCBSPlanner(),
        lambda: ECBSPlanner(),
        lambda: RHCRPlanner(RHCRConfig(window_w=8, replan_period_h=4, sub_solver="ecbs")),
        lambda: RHCRPlanner(RHCRConfig(window_w=8, replan_period_h=4, sub_solver="prioritized_st_astar")),
    ],
)
def test_main_solvers_reserve_dead_end_idle_robot_and_use_empty_passing_bay(planner_factory):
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
    # (3,2) cebinde IDLE robot oturuyor; (5,2) cebi bos.
    # R1 yuksek oncelikli (CARRYING), R2 dusuk oncelikli (MOVING_TO_PICKUP):
    # IDLE rezervasyonu olmasaydi R2 dolu (3,2) cebine girmeye calisip donardi;
    # artik tum ana cozuculer R_IDLE'i rezerve edip R2'yi bos (5,2) cebinden gecirmeli.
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
        "R_IDLE": RobotState(robot_id="R_IDLE", position=(3, 2), status=RobotStatus.IDLE),
    }
    goals = {"R1": (6, 1), "R2": (1, 1)}
    state = SimulationState(tick=0, warehouse=wh, robots=robots, orders={}, stations=stations)
    planner = planner_factory()

    for t in range(1, 25):
        state.tick = t
        paths, _ = planner.plan_paths(state, goals)
        assert (3, 2) not in paths["R1"]
        assert (3, 2) not in paths["R2"]
        prev = {rid: r.position for rid, r in robots.items()}
        for rid, p in paths.items():
            if len(p) >= 2:
                robots[rid].position = p[1]
        assert len({r.position for r in robots.values()}) == 3
        assert not (
            robots["R1"].position == prev["R2"] and robots["R2"].position == prev["R1"]
        )
        if robots["R1"].position == goals["R1"] and robots["R2"].position == goals["R2"]:
            break

    assert robots["R1"].position == goals["R1"]
    assert robots["R2"].position == goals["R2"]
    assert robots["R_IDLE"].position == (3, 2)


@pytest.mark.parametrize(
    "planner_factory",
    [
        lambda: ExactCBSPlanner(),
        lambda: ECBSPlanner(),
        lambda: RHCRPlanner(RHCRConfig(window_w=8, replan_period_h=4, sub_solver="ecbs")),
    ],
)
def test_coupled_solvers_resolve_equal_priority_head_on_with_occupied_bay(planner_factory):
    spec = {
        "name": "two_bays_one_idle_equal",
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
    robots = {
        "R1": RobotState(robot_id="R1", position=(2, 1), status=RobotStatus.MOVING_TO_PICKUP),
        "R2": RobotState(robot_id="R2", position=(3, 1), status=RobotStatus.MOVING_TO_PICKUP),
        "R_IDLE": RobotState(robot_id="R_IDLE", position=(3, 2), status=RobotStatus.IDLE),
    }
    goals = {"R1": (6, 1), "R2": (1, 1)}
    state = SimulationState(tick=0, warehouse=wh, robots=robots, orders={}, stations=stations)
    planner = planner_factory()

    for t in range(1, 25):
        state.tick = t
        paths, _ = planner.plan_paths(state, goals)
        assert (3, 2) not in paths["R1"]
        assert (3, 2) not in paths["R2"]
        for rid, p in paths.items():
            if len(p) >= 2:
                robots[rid].position = p[1]
        assert len({r.position for r in robots.values()}) == 3
        if robots["R1"].position == goals["R1"] and robots["R2"].position == goals["R2"]:
            break

    assert robots["R1"].position == goals["R1"]
    assert robots["R2"].position == goals["R2"]
    assert robots["R_IDLE"].position == (3, 2)


def test_multi_capacity_cell_cbs_and_ecbs_find_true_optimal_solution():
    # Ortak darbogaz (2,1) kapasitesi cap=2; 3 robot ayni anda t=1'de (2,1)'e girmek istiyor.
    # R1 ve R2 icin (2,1)'den gecmek ucuz (1+1=2), alternatif/bekleme pahali;
    # R3 icin (1,2) uzerinden alternatif kenar maliyeti 0.5 -> gercek OPT R1 & R2'nin (2,1)'i
    # paylasip R3'un kenara sapmasiyla elde edilir (sadece 2 ajana dallanan CBS bunu budardi!).
    spec = {
        "name": "cap2_opt_test",
        "default_cell_capacity": 1,
        "allow_rack_traversal": False,
        "rack_horizontal_access_only": False,
        "station_capacities": {"picking": 1, "charging": 1},
        "layout": [
            "#######",
            "#P...C#",
            "#.....#",
            "#.....#",
            "#######",
        ],
    }
    wh, stations = load_warehouse_from_dict(spec)
    # Ortak gecis hucresi (2,2) cap=2; diger hucrelerin bir kismi da cap=2 yapilarak
    # R1@(2,1)->(2,3), R2@(1,2)->(3,2), R3@(3,1)->(3,3) kurgusu olusturulur:
    # Hepsi t=1'de (2,2)'ye giriyor!
    # R1: (2,1)->(2,2)->(2,3) = 2.0 (alternatifi pahali)
    # R2: (1,2)->(2,2)->(3,2) = 2.0 (alternatifi pahali)
    # R3: (2,2) uzerinden (2,2)->(3,2)->... yerine dogrudan bekleme/sapma cok ucuz (2.5)
    wh.cell_capacities[(2, 2)] = 2
    # R1 ve R2'nin (2,2) disindaki yan yollarini pahali yap; R3'un (3,1)->(3,2)->(3,3) yolu 2.5 olsun
    # (3,1)->(2,1) degil, R3 (2,3) yerine (3,2)'ye gider:
    # R3: (3,1)->(2,1) (0.5) -> (2,2) (0.5) -> ... yerine direkt 3 ajani t=1'de (2,2)'ye getir:
    # R1@(2,1), R2@(1,2), R3@(3,2) -> hepsi komsu (2,2)!
    # R1 goal=(2,3), R2 goal=(4,2), R3 goal=(2,1)
    # R1 ve R2'nin (2,2) harici tum cikis kenarlarini 5.0 yap:
    for nb in list(wh.adjacency[(2, 1)].keys()):
        if nb != (2, 2):
            wh.adjacency[(2, 1)][nb] = 5.0
    for nb in list(wh.adjacency[(1, 2)].keys()):
        if nb != (2, 2):
            wh.adjacency[(1, 2)][nb] = 5.0
    # R3@(3,2) -> (2,2) maliyeti 1.0, (2,2)->(2,1) maliyeti 1.0 (toplam 2.0),
    # R3'un alternatif yolu (3,2)->(3,1) (0.5) -> (2,1) (2.0) = 2.5 (sadece +0.5 ek maliyet!).
    wh.adjacency[(3, 2)][(3, 1)] = 0.5
    wh.adjacency[(3, 1)][(2, 1)] = 2.0
    # R1@(2,1)->(2,3): (2,1)->(2,2)->(2,3) = 2.0
    # R2@(1,2)->(4,2): (1,2)->(2,2)->(3,2)->(4,2) = 3.0 (t=1'de (2,2))
    # R3@(3,2)->(2,1): en kisa (3,2)->(2,2)->(2,1) = 2.0 (t=1'de (2,2)),
    #                  alternatif (3,2)->(3,1)->(2,1) = 2.5!
    # Gercek OPT = 2.0 + 3.0 + 2.5 = 7.5 (R1 ve R2 (2,2)'yi t=1'de paylasir, R3 (3,1)'den dolanir).
    # R1 veya R2'yi kisitlamak en az +1.0 (bekleme) -> >= 8.0 maliyet verir!

    robots = {
        "R1": RobotState(robot_id="R1", position=(2, 1), status=RobotStatus.MOVING_TO_PICKUP),
        "R2": RobotState(robot_id="R2", position=(1, 2), status=RobotStatus.MOVING_TO_PICKUP),
        "R3": RobotState(robot_id="R3", position=(3, 2), status=RobotStatus.MOVING_TO_PICKUP),
    }
    goals = {"R1": (2, 3), "R2": (4, 2), "R3": (2, 1)}
    state = SimulationState(tick=1, warehouse=wh, robots=robots, orders={}, stations=stations)

    cbs = ExactCBSPlanner()
    cbs_paths, _ = cbs.plan_paths(state, goals)
    assert cbs.last_stats.optimal is True
    assert find_all_conflicts(cbs_paths, wh.cell_capacities) == []
    assert cbs.last_stats.total_cost == pytest.approx(7.5)
    assert cbs_paths["R1"][1] == (2, 2)
    assert cbs_paths["R2"][1] == (2, 2)
    assert cbs_paths["R3"][1] == (3, 1)

    ecbs = ECBSPlanner(ECBSConfig(suboptimality_w=1.0))
    ecbs_paths, _ = ecbs.plan_paths(state, goals)
    assert find_all_conflicts(ecbs_paths, wh.cell_capacities) == []
    assert ecbs.last_stats.total_cost == pytest.approx(7.5)

    rhcr = RHCRPlanner(RHCRConfig(window_w=6, replan_period_h=3, sub_solver="ecbs", suboptimality_w=1.0))
    rhcr_paths, _ = rhcr.plan_paths(state, goals)
    assert find_all_conflicts(rhcr_paths, wh.cell_capacities, horizon_limit=6) == []


def test_ecbs_focal_search_reopens_closed_nodes_preserving_lower_bound():
    # Ağırlıklı graf: (1,1) -> (2,1) -> (3,1) -> (4,1) ucuz ama t=1,2'de CAT catismali;
    # (1,1) -> (1,2) -> (2,2) -> (3,2) -> (3,1) -> (4,1) biraz daha pahali ama 0 catismali.
    # Focal Search w=1.2 ile once pahali yoldan (3,1,t=2) / ara dugumu kapatip sonra
    # daha ucuz g ile ulastiginda yeniden acmali; LB <= OPT garantisi korunmali!
    spec = {
        "name": "weighted_reopen",
        "default_cell_capacity": 1,
        "allow_rack_traversal": False,
        "rack_horizontal_access_only": False,
        "station_capacities": {"picking": 1, "charging": 1},
        "layout": [
            "######",
            "#P..C#",
            "#....#",
            "######",
        ],
    }
    wh, stations = load_warehouse_from_dict(spec)
    # Iki yol da t=2'de (3,1)'e ulasir:
    # Yol A (CAT catismali): (1,1) -> (2,1) [1.0] -> (3,1) [1.0] -> (4,1) [2.0]  => OPT = 4.0
    # Yol B (CAT=0):         (1,1) -> (1,2) [1.3] -> (2,2) [1.3] -> (2,1) [0.1] ...
    # Veya (2,2)'ye 2 farkli uzunlukta es-zamanli yol:
    # (1,1)->(2,1) [0.8] -> (2,2) [0.8] => t=2, g=1.6
    # (1,1)->(1,2) [1.2] -> (2,2) [1.2] => t=2, g=2.4 (CAT=0, f=2.4+h <= 1.2 * f_min ile once acilir!)
    # Sonrasinda (2,2)->(3,2) [1.0] -> (4,2) [1.0] -> (4,1) [0.4] => OPT = 1.6 + 2.4 = 4.0
    wh.adjacency[(1, 1)][(2, 1)] = 0.8
    wh.adjacency[(2, 1)][(2, 2)] = 0.8
    wh.adjacency[(1, 1)][(1, 2)] = 1.2
    wh.adjacency[(1, 2)][(2, 2)] = 1.2
    # Ust koridoru (2,1)->(3,1) kapat ki tum yollar (2,2)'den gecmek zorunda kalsin
    wh.adjacency[(2, 1)].pop((3, 1), None)
    wh.adjacency[(3, 1)].pop((2, 1), None)
    wh.adjacency[(2, 2)][(3, 2)] = 1.0
    wh.adjacency[(3, 2)][(4, 2)] = 1.0
    wh.adjacency[(4, 2)][(4, 1)] = 0.4
    wh.adjacency[(3, 2)].pop((3, 1), None)
    wh.adjacency[(3, 1)].pop((3, 2), None)

    robots = {
        "R1": RobotState(robot_id="R1", position=(1, 1), status=RobotStatus.MOVING_TO_PICKUP),
    }
    state = SimulationState(tick=1, warehouse=wh, robots=robots, orders={}, stations=stations)
    res_table = ReservationTable(cell_capacities=wh.cell_capacities, hard_obstacles=frozenset())
    cache = DirectedDistanceCache()

    # R_CAT (2,1)'de t=1'de oturuyor -> Yol A CAT=1, Yol B CAT=0!
    cat_solution = {"R_CAT": [(2, 1), (2, 1), (2, 1)]}

    opt_path, opt_lb = ecbs_low_level_focal_search(
        state=state,
        robot_id="R1",
        start=(1, 1),
        goal=(4, 1),
        vertex_constraints=frozenset(),
        edge_constraints=frozenset(),
        stationary_res=res_table,
        distance_cache=cache,
        hard_obstacles=frozenset(),
        suboptimality_w=1.0,
        cat_solution=cat_solution,
    )
    assert opt_path is not None
    exact_opt = compute_path_cost(wh, opt_path)
    assert exact_opt == pytest.approx(4.0)
    assert opt_lb == pytest.approx(4.0)

    for w in (1.2, 1.5, 2.0):
        path, lb = ecbs_low_level_focal_search(
            state=state,
            robot_id="R1",
            start=(1, 1),
            goal=(4, 1),
            vertex_constraints=frozenset(),
            edge_constraints=frozenset(),
            stationary_res=res_table,
            distance_cache=cache,
            hard_obstacles=frozenset(),
            suboptimality_w=w,
            cat_solution=cat_solution,
        )
        assert path is not None
        cost = compute_path_cost(wh, path)
        assert lb <= exact_opt + 1e-9
        assert cost <= w * lb + 1e-9
        assert cost <= w * exact_opt + 1e-9


def test_weighted_graph_horizon_pruning_uses_hop_count_not_edge_weight():
    spec = {
        "name": "heavy_2step_corridor",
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
    # 2 adimlik koridor, ancak toplam kenar agirligi 160.0 > max_time_horizon=20!
    wh.adjacency[(1, 1)][(2, 1)] = 80.0
    wh.adjacency[(2, 1)][(3, 1)] = 80.0

    robots = {
        "R1": RobotState(robot_id="R1", position=(1, 1), status=RobotStatus.MOVING_TO_PICKUP),
    }
    state = SimulationState(tick=1, warehouse=wh, robots=robots, orders={}, stations=stations)
    goals = {"R1": (3, 1)}

    for planner in (
        PrioritizedSTAStarPlanner(PrioritizedSTAStarConfig(max_time_horizon=20)),
        ExactCBSPlanner(CBSConfig(max_time_horizon=20)),
        ECBSPlanner(ECBSConfig(max_time_horizon=20, suboptimality_w=1.2)),
    ):
        paths, _ = planner.plan_paths(state, goals)
        assert paths["R1"] == [(1, 1), (2, 1), (3, 1)]
        assert compute_path_cost(wh, paths["R1"]) == pytest.approx(160.0)
