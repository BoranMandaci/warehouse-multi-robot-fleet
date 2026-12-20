from __future__ import annotations

from dataclasses import dataclass, field
from heapq import heappop, heappush
import math
from pathlib import Path
import time
from typing import Any, Mapping, Optional

from src.core.interfaces import BasePathPlanner, Paths
from src.core.models import (
    CellType,
    DecisionEvent,
    Direction,
    EventCategory,
    Order,
    Position,
    RobotState,
    SimulationState,
)
from src.mapf.cbs import (
    CBSSolveStats,
    Conflict,
    build_conflict_avoidance_table,
    count_transition_cat_conflicts,
    find_all_conflicts,
)
from src.mapf.common import (
    DirectedDistanceCache,
    PriorityConfig,
    ReservationTable,
    compute_path_cost,
    compute_priority_key,
    enforce_step_safety,
    expand_kinematic_timeline,
    get_hard_obstacles,
    get_station_cells,
    is_robot_kinematics_active,
    is_stationary_robot,
    kinematic_step_transition,
    load_mapf_yaml_section,
    plan_idle_yields,
    should_reserve_idle_robot,
    start_heuristic,
    start_hop_heuristic,
)
from src.mapf.prioritized_st_astar import (
    PrioritizedSTAStarConfig,
    PrioritizedSTAStarPlanner,
    compute_safe_fallback_path,
)


@dataclass
class ECBSSolveStats(CBSSolveStats):
    """ECBS cozum ve alt-optimalite sinir istatistikleri."""
    solved: bool = False
    lower_bound: float = 0.0


@dataclass(frozen=True)
class ECBSConfig:
    """Enhanced CBS (ECBS) yapilandirmasi (YAML destekli)."""
    suboptimality_w: float = 1.2
    max_ct_nodes: int = 2000
    time_limit_ms: float = 2000.0
    max_time_horizon: int = 120
    low_level_max_expansions: int = 20000
    priority: PriorityConfig = field(default_factory=PriorityConfig)

    def __post_init__(self) -> None:
        if self.suboptimality_w < 1.0 or not math.isfinite(self.suboptimality_w):
            raise ValueError(
                f"suboptimality_w >= 1.0 ve sonlu olmalidir: {self.suboptimality_w}"
            )
        if self.max_ct_nodes < 1:
            raise ValueError(f"max_ct_nodes en az 1 olmalidir: {self.max_ct_nodes}")
        if self.time_limit_ms <= 0.0 or not math.isfinite(self.time_limit_ms):
            raise ValueError(f"time_limit_ms pozitif sonlu olmalidir: {self.time_limit_ms}")
        if self.max_time_horizon < 2:
            raise ValueError(f"max_time_horizon en az 2 olmalidir: {self.max_time_horizon}")
        if self.low_level_max_expansions < 1:
            raise ValueError(
                f"low_level_max_expansions en az 1 olmalidir: {self.low_level_max_expansions}"
            )

    @classmethod
    def from_dict(cls, data: Optional[Mapping[str, Any]]) -> ECBSConfig:
        if not data:
            return cls()
        sec = data.get("ecbs", data)
        if not isinstance(sec, Mapping):
            sec = {}
        return cls(
            suboptimality_w=float(sec.get("suboptimality_w", 1.2)),
            max_ct_nodes=int(sec.get("max_ct_nodes", 2000)),
            time_limit_ms=float(sec.get("time_limit_ms", 2000.0)),
            max_time_horizon=int(sec.get("max_time_horizon", 120)),
            low_level_max_expansions=int(sec.get("low_level_max_expansions", 20000)),
            priority=PriorityConfig.from_dict(
                sec.get("priority") or data.get("priority")
            ),
        )

    @classmethod
    def from_yaml(cls, config_path: str | Path) -> ECBSConfig:
        return cls.from_dict(load_mapf_yaml_section(config_path))


def ecbs_low_level_focal_search(
    state: SimulationState,
    robot_id: str,
    start: Position,
    goal: Position,
    vertex_constraints: set[tuple[Position, int]],
    edge_constraints: set[tuple[Position, Position, int]],
    stationary_res: ReservationTable,
    distance_cache: DirectedDistanceCache,
    hard_obstacles: frozenset[Position],
    suboptimality_w: float = 1.2,
    max_time_horizon: int = 120,
    max_expansions: int = 20000,
    cat_solution: Optional[Mapping[str, list[Position]]] = None,
    horizon_limit: Optional[int] = None,
) -> tuple[Optional[list[Position]], float]:
    """ECBS alt seviye Focal Search (OPEN + FOCAL): (yol, alt_sinir f_min) dondurur.

    OPEN f = g + h'ye gore sirali; FOCAL ise f <= w * f_min kosulunu saglayan
    dugumleri CAT catisma sayisina gore minimize ederek secer.
    """
    h_map = distance_cache.distances_to(state, goal, hard_obstacles)
    h0 = start_heuristic(state, start, h_map, hard_obstacles)
    if not math.isfinite(h0):
        return None, math.inf
    hop_map = distance_cache.hop_distances_to(state, goal, hard_obstacles)
    hop0 = start_hop_heuristic(state, start, hop_map, hard_obstacles)
    if hop0 < 0:
        return None, math.inf

    min_goal_time = 0
    for c_pos, c_t in vertex_constraints:
        if c_pos == goal and c_t + 1 > min_goal_time:
            min_goal_time = c_t + 1

    if horizon_limit is not None:
        effective_horizon = min(max_time_horizon, max(horizon_limit, hop0, min_goal_time))
    else:
        effective_horizon = min(
            max_time_horizon,
            max(hop0 + 40, min_goal_time + 25),
        )
    if hop0 > effective_horizon:
        return None, math.inf

    if cat_solution is not None:
        v_cat, e_cat, goal_hold_cat = build_conflict_avoidance_table(cat_solution, robot_id)
    else:
        v_cat, e_cat, goal_hold_cat = {}, {}, {}

    robot = state.robots.get(robot_id)
    kin_active = is_robot_kinematics_active(state, robot)
    start_ori = robot.orientation if robot is not None else Direction.NORTH

    start_key = (start, 0, start_ori)
    # En iyi (g, c) degerlerini izle
    best_cost: dict[tuple[Position, int, Direction], tuple[float, int]] = {start_key: (0.0, 0)}
    came_from: dict[tuple[Position, int, Direction], tuple[Position, int, Direction]] = {}
    closed: set[tuple[Position, int, Direction]] = set()

    # OPEN: (f, h, t, pos, ori, g, c)
    open_heap: list[tuple[float, float, int, Position, Direction, float, int]] = [
        (h0, h0, 0, start, start_ori, 0.0, 0)
    ]
    # FOCAL: (cat_conflicts, f, h, t, pos, ori, g)
    focal_heap: list[tuple[int, float, float, int, Position, Direction, float]] = [
        (0, h0, h0, 0, start, start_ori, 0.0)
    ]
    # f_min arttiginda yeni hak kazanan dugumleri O(log |OPEN|) ile FOCAL'a tasimak icin min-heap
    pending_focal_heap: list[tuple[float, float, int, Position, Direction, float, int]] = []
    open_active: set[tuple[Position, int, Direction]] = {start_key}
    in_focal: set[tuple[Position, int, Direction]] = {start_key}

    f_min = h0
    expansions = 0

    def _clean_open_top() -> Optional[float]:
        while open_heap:
            f_val, _, t_val, pos_val, ori_val, g_val, c_val = open_heap[0]
            k = (pos_val, t_val, ori_val)
            if k in closed:
                heappop(open_heap)
                continue
            cur_best = best_cost.get(k)
            if cur_best is None or (g_val, c_val) != cur_best:
                heappop(open_heap)
                continue
            return f_val
        return None

    def _promote_to_focal(limit_val: float) -> None:
        while pending_focal_heap and pending_focal_heap[0][0] <= limit_val:
            f_val, h_val, t_val, pos_val, ori_val, g_val, c_val = heappop(pending_focal_heap)
            k = (pos_val, t_val, ori_val)
            if k in closed or k in in_focal:
                continue
            cur_best = best_cost.get(k)
            if cur_best is None or (g_val, c_val) != cur_best:
                continue
            in_focal.add(k)
            heappush(focal_heap, (c_val, f_val, h_val, t_val, pos_val, ori_val, g_val))

    while open_active:
        # 1. Guncel f_min degerini OPEN tepe elemanindan al
        new_f_min = _clean_open_top()
        if new_f_min is None:
            break
        if new_f_min > f_min + 1e-12:
            f_min = new_f_min
            _promote_to_focal(suboptimality_w * f_min + 1e-12)

        # 2. FOCAL'dan gecerli en az catismali dugumu cek
        popped = None
        while focal_heap:
            c_val, f_val, h_val, t, cur, ori, g_val = heappop(focal_heap)
            k = (cur, t, ori)
            if k in closed:
                continue
            cur_best = best_cost.get(k)
            if cur_best is None or (g_val, c_val) != cur_best:
                continue
            popped = (c_val, f_val, h_val, t, cur, ori, g_val)
            break

        if popped is None:
            # FOCAL bossa siniri guncellemek icin OPEN'i temizle
            f_min = new_f_min
            _promote_to_focal(suboptimality_w * f_min + 1e-12)
            if not focal_heap:
                break
            continue

        cur_c, _, _, t, cur, ori, g_cur = popped
        state_key = (cur, t, ori)
        open_active.discard(state_key)
        in_focal.discard(state_key)

        if cur == goal and t >= min_goal_time:
            if stationary_res.can_hold_from(goal, t, ignore_robot=robot_id):
                path: list[Position] = [cur]
                node = state_key
                while node in came_from:
                    node = came_from[node]
                    path.append(node[0])
                path.reverse()
                return path, f_min

        closed.add(state_key)
        expansions += 1
        if expansions > max_expansions:
            return None, math.inf

        if t + 1 > effective_horizon:
            continue

        neighbors_dict = state.warehouse.adjacency.get(cur, {})
        candidates: list[tuple[Position, float]] = [(cur, 1.0)]
        for nb in sorted(neighbors_dict.keys()):
            if nb in hard_obstacles or state.warehouse.cells.get(nb) == CellType.OBSTACLE:
                continue
            candidates.append((nb, float(neighbors_dict[nb])))

        limit = suboptimality_w * f_min + 1e-12
        for nxt, step_cost in candidates:
            if kin_active and robot is not None:
                arr_t, arr_ori = kinematic_step_transition(state, robot, cur, nxt, t, ori)
            else:
                arr_t, arr_ori = t + 1, ori

            if arr_t > effective_horizon:
                continue
            nxt_key = (nxt, arr_t, arr_ori)
            h_nxt = h0 if nxt == start else h_map.get(nxt, math.inf)
            if not math.isfinite(h_nxt):
                continue
            hop_nxt = hop0 if nxt == start else hop_map.get(nxt)
            if hop_nxt is None or arr_t + hop_nxt > effective_horizon:
                continue

            mid_cat = 0
            if arr_t > t + 1:
                blocked_mid = False
                for mid_t in range(t + 1, arr_t):
                    if (cur, mid_t) in vertex_constraints or not stationary_res.can_transition(
                        cur, cur, mid_t - 1, ignore_robot=robot_id
                    ):
                        blocked_mid = True
                        break
                    mid_cat += count_transition_cat_conflicts(
                        cur, cur, mid_t - 1, v_cat, e_cat, goal_hold_cat
                    )
                if blocked_mid:
                    continue

            move_t = arr_t - 1
            if (nxt, arr_t) in vertex_constraints:
                continue
            if nxt != cur and (cur, nxt, move_t) in edge_constraints:
                continue
            if not stationary_res.can_transition(cur, nxt, move_t, ignore_robot=robot_id):
                continue

            hold_ticks = move_t - t
            tentative_g = g_cur + float(hold_ticks) + step_cost
            step_cat = mid_cat + count_transition_cat_conflicts(
                cur, nxt, move_t, v_cat, e_cat, goal_hold_cat
            )
            tentative_c = cur_c + step_cat
            prev = best_cost.get(nxt_key)

            strictly_better_g = prev is None or tentative_g < prev[0] - 1e-12
            better_tie_while_open = (
                prev is not None
                and nxt_key not in closed
                and abs(tentative_g - prev[0]) <= 1e-12
                and tentative_c < prev[1]
            )
            if strictly_better_g or better_tie_while_open:
                if nxt_key in closed:
                    # Focal Search yeniden acma (re-opening): daha dusuk g geldiginde LB <= OPT korunur
                    closed.discard(nxt_key)
                    in_focal.discard(nxt_key)
                f_nxt = tentative_g + h_nxt
                best_cost[nxt_key] = (tentative_g, tentative_c)
                came_from[nxt_key] = state_key
                open_active.add(nxt_key)
                heappush(open_heap, (f_nxt, h_nxt, arr_t, nxt, arr_ori, tentative_g, tentative_c))
                if f_nxt <= limit:
                    in_focal.add(nxt_key)
                    heappush(focal_heap, (tentative_c, f_nxt, h_nxt, arr_t, nxt, arr_ori, tentative_g))
                else:
                    heappush(pending_focal_heap, (f_nxt, h_nxt, arr_t, nxt, arr_ori, tentative_g, tentative_c))

    return None, math.inf


@dataclass
class _ECBSNode:
    node_id: int
    vertex_constraints: dict[str, frozenset[tuple[Position, int]]]
    edge_constraints: dict[str, frozenset[tuple[Position, Position, int]]]
    solution: dict[str, list[Position]]
    timelines: dict[str, list[Position]]
    lower_bounds: dict[str, float]
    cost: float
    lb: float
    conflicts: list[Conflict]


def solve_ecbs_subset(
    state: SimulationState,
    agent_goals: Mapping[str, Position],
    stationary_res: ReservationTable,
    distance_cache: DirectedDistanceCache,
    hard_obstacles: frozenset[Position],
    suboptimality_w: float = 1.2,
    max_ct_nodes: int = 2000,
    time_limit_ms: float = 2000.0,
    max_time_horizon: int = 120,
    low_level_max_expansions: int = 20000,
    horizon_limit: Optional[int] = None,
) -> tuple[Optional[dict[str, list[Position]]], ECBSSolveStats]:
    """Verilen ajan alt kumesi icin iki seviyeli Focal Search tabanli ECBS cozer.

    Maliyet <= w * LB_min <= w * OPT garantisi saglar.
    """
    t0 = time.perf_counter()
    stats = ECBSSolveStats(suboptimality_w=suboptimality_w)
    rids = sorted(agent_goals.keys())
    if not rids:
        stats.solved = True
        stats.optimal = True
        return {}, stats

    root_sol: dict[str, list[Position]] = {}
    root_timelines: dict[str, list[Position]] = {}
    root_lbs: dict[str, float] = {}
    root_vcons: dict[str, frozenset[tuple[Position, int]]] = {r: frozenset() for r in rids}
    root_econs: dict[str, frozenset[tuple[Position, Position, int]]] = {r: frozenset() for r in rids}

    for rid in rids:
        p, lb_i = ecbs_low_level_focal_search(
            state=state,
            robot_id=rid,
            start=state.robots[rid].position,
            goal=agent_goals[rid],
            vertex_constraints=root_vcons[rid],
            edge_constraints=root_econs[rid],
            stationary_res=stationary_res,
            distance_cache=distance_cache,
            hard_obstacles=hard_obstacles,
            suboptimality_w=suboptimality_w,
            max_time_horizon=max_time_horizon,
            max_expansions=low_level_max_expansions,
            cat_solution=root_timelines,
            horizon_limit=horizon_limit,
        )
        if p is None:
            stats.solve_time_ms = (time.perf_counter() - t0) * 1000.0
            return None, stats
        root_sol[rid] = p
        root_timelines[rid] = expand_kinematic_timeline(state, state.robots[rid], p)
        root_lbs[rid] = lb_i

    root_cost = float(sum(compute_path_cost(state.warehouse, tl) for tl in root_timelines.values()))
    root_lb = float(sum(root_lbs.values()))
    root_conflicts = find_all_conflicts(
        root_timelines, state.warehouse.cell_capacities, horizon_limit=horizon_limit
    )
    root = _ECBSNode(
        node_id=0,
        vertex_constraints=root_vcons,
        edge_constraints=root_econs,
        solution=root_sol,
        timelines=root_timelines,
        lower_bounds=root_lbs,
        cost=root_cost,
        lb=root_lb,
        conflicts=root_conflicts,
    )

    # Ust seviye OPEN (lb sirali) ve FOCAL (catisma sayisi sirali, cost <= w * lb_min)
    open_nodes: dict[int, _ECBSNode] = {0: root}
    open_heap: list[tuple[float, float, int]] = [(root.lb, root.cost, 0)]
    focal_heap: list[tuple[int, float, int]] = [(len(root.conflicts), root.cost, 0)]
    pending_focal_heap: list[tuple[float, int]] = []
    in_focal: set[int] = {0}
    lb_min = root.lb

    next_id = 1
    expanded = 0

    def _current_lb_min() -> Optional[float]:
        while open_heap:
            lb_val, _, nid = open_heap[0]
            if nid not in open_nodes:
                heappop(open_heap)
                continue
            return lb_val
        return None

    def _promote_ct_to_focal(limit_val: float) -> None:
        while pending_focal_heap and pending_focal_heap[0][0] <= limit_val:
            _, nid = heappop(pending_focal_heap)
            nd = open_nodes.get(nid)
            if nd is None or nid in in_focal:
                continue
            in_focal.add(nid)
            heappush(focal_heap, (len(nd.conflicts), nd.cost, nid))

    while open_nodes:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if elapsed_ms > time_limit_ms or expanded >= max_ct_nodes:
            stats.timed_out = True
            stats.ct_nodes_expanded = expanded
            stats.lower_bound = lb_min
            stats.solve_time_ms = elapsed_ms
            return None, stats

        new_lb_min = _current_lb_min()
        if new_lb_min is None:
            break
        if new_lb_min > lb_min + 1e-12:
            lb_min = new_lb_min
            _promote_ct_to_focal(suboptimality_w * lb_min + 1e-12)

        node: Optional[_ECBSNode] = None
        while focal_heap:
            _, _, nid = heappop(focal_heap)
            if nid in open_nodes:
                node = open_nodes.pop(nid)
                in_focal.discard(nid)
                break

        if node is None:
            # FOCAL bos kaldiysa yeni lb_min ile doldur
            lb_min = new_lb_min
            _promote_ct_to_focal(suboptimality_w * lb_min + 1e-12)
            if not focal_heap:
                # Sayisal yuvarlama ihtimaline karsi en kucuk maliyetli OPEN dugumunu al
                while pending_focal_heap:
                    _, cand_nid = heappop(pending_focal_heap)
                    if cand_nid in open_nodes:
                        node = open_nodes.pop(cand_nid)
                        in_focal.discard(cand_nid)
                        break
                if node is None:
                    best_nid = min(open_nodes, key=lambda i: (open_nodes[i].cost, i))
                    node = open_nodes.pop(best_nid)
                    in_focal.discard(best_nid)
            else:
                continue

        expanded += 1
        if not node.conflicts:
            stats.solved = True
            stats.optimal = suboptimality_w <= 1.0 + 1e-9 or node.cost <= lb_min + 1e-9
            stats.ct_nodes_expanded = expanded
            stats.total_cost = node.cost
            stats.lower_bound = lb_min
            stats.solve_time_ms = (time.perf_counter() - t0) * 1000.0
            return node.solution, stats

        conflict = node.conflicts[0]
        branches: list[
            tuple[str, Optional[tuple[Position, int]], Optional[tuple[Position, Position, int]]]
        ]
        if conflict.kind == "vertex":
            branch_agents = conflict.agents if conflict.agents else (conflict.robot_a, conflict.robot_b)
            branches = [
                (rid, (conflict.pos_a, conflict.time), None)
                for rid in branch_agents
            ]
        else:
            branches = [
                (conflict.robot_a, None, (conflict.pos_a, conflict.pos_b, conflict.time)),
                (conflict.robot_b, None, (conflict.pos_b, conflict.pos_a, conflict.time)),
            ]

        limit = suboptimality_w * lb_min + 1e-12
        for target_rid, v_con, e_con in branches:
            if v_con is not None:
                child_vcons = dict(node.vertex_constraints)
                child_vcons[target_rid] = node.vertex_constraints[target_rid] | {v_con}
            else:
                child_vcons = node.vertex_constraints
            if e_con is not None:
                child_econs = dict(node.edge_constraints)
                child_econs[target_rid] = node.edge_constraints[target_rid] | {e_con}
            else:
                child_econs = node.edge_constraints

            new_path, new_lb_i = ecbs_low_level_focal_search(
                state=state,
                robot_id=target_rid,
                start=state.robots[target_rid].position,
                goal=agent_goals[target_rid],
                vertex_constraints=child_vcons[target_rid],
                edge_constraints=child_econs[target_rid],
                stationary_res=stationary_res,
                distance_cache=distance_cache,
                hard_obstacles=hard_obstacles,
                suboptimality_w=suboptimality_w,
                max_time_horizon=max_time_horizon,
                max_expansions=low_level_max_expansions,
                cat_solution=node.timelines,
                horizon_limit=horizon_limit,
            )
            if new_path is None:
                continue

            child_sol = dict(node.solution)
            child_sol[target_rid] = new_path
            child_timelines = dict(node.timelines)
            child_timelines[target_rid] = expand_kinematic_timeline(
                state, state.robots[target_rid], new_path
            )
            child_lbs = dict(node.lower_bounds)
            child_lbs[target_rid] = max(new_lb_i, node.lower_bounds[target_rid])
            child_cost = float(
                sum(compute_path_cost(state.warehouse, tl) for tl in child_timelines.values())
            )
            child_lb = float(sum(child_lbs.values()))
            child_conflicts = find_all_conflicts(
                child_timelines, state.warehouse.cell_capacities, horizon_limit=horizon_limit
            )
            child = _ECBSNode(
                node_id=next_id,
                vertex_constraints=child_vcons,
                edge_constraints=child_econs,
                solution=child_sol,
                timelines=child_timelines,
                lower_bounds=child_lbs,
                cost=child_cost,
                lb=child_lb,
                conflicts=child_conflicts,
            )
            open_nodes[next_id] = child
            heappush(open_heap, (child.lb, child.cost, next_id))
            if child.cost <= limit:
                in_focal.add(next_id)
                heappush(focal_heap, (len(child.conflicts), child.cost, next_id))
            else:
                heappush(pending_focal_heap, (child.cost, next_id))
            next_id += 1

    stats.ct_nodes_expanded = expanded
    stats.lower_bound = lb_min
    stats.solve_time_ms = (time.perf_counter() - t0) * 1000.0
    return None, stats


class ECBSPlanner(BasePathPlanner):
    """Rol 2 / Madde 5: Enhanced Conflict-Based Search (ECBS).

    Hem ust hem alt seviyede Focal Search kullanarak maliyet <= w * OPT
    alt-optimalite garantisiyle CBS'yi daha buyuk filolara olcekler.
    """

    def __init__(self, config: Optional[ECBSConfig] = None) -> None:
        self.config = config or ECBSConfig()
        self._distance_cache = DirectedDistanceCache()
        self._last_stats: ECBSSolveStats = ECBSSolveStats(
            suboptimality_w=self.config.suboptimality_w
        )
        self._fallback_planner = PrioritizedSTAStarPlanner(
            PrioritizedSTAStarConfig(
                max_time_horizon=self.config.max_time_horizon,
                max_expansions=self.config.low_level_max_expansions,
                priority=self.config.priority,
            )
        )

    @property
    def last_stats(self) -> ECBSSolveStats:
        return self._last_stats

    def estimate_ticks(
        self,
        state: SimulationState,
        robot: RobotState,
        order: Order,
        tentative: Mapping[str, str],
    ) -> float:
        obstacles = get_hard_obstacles(state)
        station = state.stations.get(order.target_station_id)
        if station is None:
            return math.inf
        d1 = self._distance_cache.distance(state, robot.position, order.rack_node, obstacles)
        if not math.isfinite(d1):
            return math.inf
        d2 = self._distance_cache.distance(state, order.rack_node, station.position, obstacles)
        if not math.isfinite(d2):
            return math.inf
        return d1 + d2

    def _partition_agents(
        self,
        state: SimulationState,
        goals: Mapping[str, Position],
        stationary_res: ReservationTable,
        hard_obstacles: frozenset[Position],
    ) -> tuple[dict[str, Position], list[str], list[str]]:
        active_ranked: list[tuple[tuple[int, float, float, str], str]] = []
        for rid, goal in goals.items():
            if rid not in state.robots:
                continue
            robot = state.robots[rid]
            if is_stationary_robot(robot, goals):
                continue
            h0 = self._distance_cache.distance(state, robot.position, goal, hard_obstacles)
            pkey = compute_priority_key(
                state, robot, goal, config=self.config.priority,
                heuristic_dist=h0 if math.isfinite(h0) else 1e6,
            )
            active_ranked.append((pkey, rid))
        active_ranked.sort(key=lambda item: item[0])

        ecbs_goals: dict[str, Position] = {}
        queued_rids: list[str] = []
        goal_counts: dict[Position, int] = {}

        for _, rid in active_ranked:
            goal = goals[rid]
            cap = state.warehouse.cell_capacities.get(goal, 1)
            perm_occ = sum(
                1 for _, r in stationary_res.permanent.get(goal, ()) if r != rid
            )
            used = goal_counts.get(goal, 0) + perm_occ
            dist = self._distance_cache.distance(
                state, state.robots[rid].position, goal, hard_obstacles
            )
            if math.isfinite(dist) and used < cap:
                ecbs_goals[rid] = goal
                goal_counts[goal] = goal_counts.get(goal, 0) + 1
            else:
                queued_rids.append(rid)

        priority_order = [rid for _, rid in active_ranked]
        return ecbs_goals, queued_rids, priority_order

    def plan_paths(
        self,
        state: SimulationState,
        goals: dict[str, Position],
        reservations: Optional[dict[Any, Any]] = None,
    ) -> tuple[Paths, list[DecisionEvent]]:
        paths: Paths = {}
        events: list[DecisionEvent] = []
        hard_obstacles = get_hard_obstacles(state)
        w = self.config.suboptimality_w

        stationary_res = ReservationTable(
            cell_capacities=state.warehouse.cell_capacities,
            hard_obstacles=hard_obstacles,
        )
        stationary_res.load_external_reservations(reservations)

        station_cells = get_station_cells(state)
        goal_positions = set(goals.values())
        for rid in sorted(state.robots.keys()):
            robot = state.robots[rid]
            if is_stationary_robot(robot, goals) or should_reserve_idle_robot(
                state,
                robot,
                goals,
                hard_obstacles,
                station_cells=station_cells,
                goal_positions=goal_positions,
            ):
                paths[rid] = [robot.position]
                stationary_res.reserve_stationary(rid, robot.position, start_t=0)

        ecbs_goals, queued_rids, priority_order = self._partition_agents(
            state, goals, stationary_res, hard_obstacles
        )

        sol, stats = solve_ecbs_subset(
            state=state,
            agent_goals=ecbs_goals,
            stationary_res=stationary_res,
            distance_cache=self._distance_cache,
            hard_obstacles=hard_obstacles,
            suboptimality_w=w,
            max_ct_nodes=self.config.max_ct_nodes,
            time_limit_ms=self.config.time_limit_ms,
            max_time_horizon=self.config.max_time_horizon,
            low_level_max_expansions=self.config.low_level_max_expansions,
        )
        self._last_stats = stats

        if sol is None:
            fb_paths, fb_events = self._fallback_planner.plan_paths(
                state, goals, reservations=reservations
            )
            events.append(
                DecisionEvent(
                    tick=state.tick,
                    category=EventCategory.ROUTING,
                    actors=sorted(ecbs_goals.keys()),
                    reason=(
                        f"[ECBS(w={w})] {'Zaman/dugum limiti asildi' if stats.timed_out else 'Cozum bulunamadi'} "
                        f"(CT={stats.ct_nodes_expanded}, {stats.solve_time_ms:.1f}ms); "
                        f"PrioritizedST-A* yedege gecildi."
                    ),
                    metadata={
                        "planner": "ECBS",
                        "suboptimality_w": w,
                        "timed_out": stats.timed_out,
                        "ct_nodes_expanded": stats.ct_nodes_expanded,
                        "solve_time_ms": round(stats.solve_time_ms, 3),
                        "fallback": "prioritized_st_astar",
                    },
                )
            )
            events.extend(fb_events)
            return fb_paths, events

        combined_res = ReservationTable(
            cell_capacities=state.warehouse.cell_capacities,
            hard_obstacles=hard_obstacles,
        )
        combined_res.load_external_reservations(stationary_res)
        active_desired_next: set[Position] = set()

        for rid, path in sol.items():
            paths[rid] = path
            combined_res.reserve_path(
                rid,
                expand_kinematic_timeline(state, state.robots[rid], path),
                hold_at_end=True,
                start_t=0,
            )
            if len(path) >= 2:
                active_desired_next.add(path[1])

        if stats.ct_nodes_expanded > 1:
            events.append(
                DecisionEvent(
                    tick=state.tick,
                    category=EventCategory.ROUTING,
                    actors=sorted(ecbs_goals.keys()),
                    reason=(
                        f"[ECBS(w={w})] {len(ecbs_goals)} robot icin w-alt-optimal cozum "
                        f"(SIC={stats.total_cost:.0f}, LB={stats.lower_bound:.0f}, "
                        f"CT={stats.ct_nodes_expanded} dugum)."
                    ),
                    metadata={
                        "planner": "ECBS",
                        "suboptimality_w": w,
                        "total_cost": stats.total_cost,
                        "lower_bound": stats.lower_bound,
                        "ct_nodes_expanded": stats.ct_nodes_expanded,
                        "solve_time_ms": round(stats.solve_time_ms, 3),
                    },
                )
            )

        for rid in queued_rids:
            cur = state.robots[rid].position
            goal = goals[rid]
            fb = compute_safe_fallback_path(
                state=state,
                robot_id=rid,
                cur=cur,
                goal=goal,
                reservation_table=combined_res,
                distance_cache=self._distance_cache,
                hard_obstacles=hard_obstacles,
            )
            paths[rid] = fb
            combined_res.reserve_path(
                rid,
                expand_kinematic_timeline(state, state.robots[rid], fb),
                hold_at_end=False,
                start_t=0,
            )
            if len(fb) >= 2 and fb[1] != cur:
                active_desired_next.add(fb[1])

        events.extend(
            plan_idle_yields(
                state=state,
                goals=goals,
                paths=paths,
                hard_obstacles=hard_obstacles,
                active_desired_next=active_desired_next,
                planner_tag=f"ECBS(w={w})",
            )
        )
        full_priority = priority_order + [
            rid for rid in sorted(state.robots.keys()) if rid not in set(priority_order)
        ]
        events.extend(
            enforce_step_safety(
                state=state,
                goals=goals,
                paths=paths,
                hard_obstacles=hard_obstacles,
                priority_order=full_priority,
                planner_tag=f"ECBS(w={w})",
            )
        )
        return paths, events
