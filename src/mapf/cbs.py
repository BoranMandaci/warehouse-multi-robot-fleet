from __future__ import annotations

from dataclasses import dataclass, field
from heapq import heappop, heappush
import math
from pathlib import Path
import time
from typing import Any, Literal, Mapping, Optional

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
    space_time_astar,
)


@dataclass(frozen=True)
class VertexConstraint:
    robot_id: str
    position: Position
    time: int


@dataclass(frozen=True)
class EdgeConstraint:
    robot_id: str
    u: Position
    v: Position
    time: int


@dataclass(frozen=True)
class Conflict:
    kind: Literal["vertex", "edge"]
    time: int
    robot_a: str
    robot_b: str
    pos_a: Position
    pos_b: Position
    agents: tuple[str, ...] = ()


@dataclass
class CBSSolveStats:
    optimal: bool = False
    timed_out: bool = False
    ct_nodes_expanded: int = 0
    total_cost: float = 0.0
    solve_time_ms: float = 0.0
    suboptimality_w: float = 1.0


@dataclass(frozen=True)
class CBSConfig:
    """Exact CBS (Conflict-Based Search) yapilandirmasi (YAML destekli)."""
    max_ct_nodes: int = 2000
    time_limit_ms: float = 2000.0
    max_time_horizon: int = 120
    low_level_max_expansions: int = 20000
    priority: PriorityConfig = field(default_factory=PriorityConfig)

    def __post_init__(self) -> None:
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
    def from_dict(cls, data: Optional[Mapping[str, Any]]) -> CBSConfig:
        if not data:
            return cls()
        sec = data.get("cbs", data)
        if not isinstance(sec, Mapping):
            sec = {}
        return cls(
            max_ct_nodes=int(sec.get("max_ct_nodes", 2000)),
            time_limit_ms=float(sec.get("time_limit_ms", 2000.0)),
            max_time_horizon=int(sec.get("max_time_horizon", 120)),
            low_level_max_expansions=int(sec.get("low_level_max_expansions", 20000)),
            priority=PriorityConfig.from_dict(
                sec.get("priority") or data.get("priority")
            ),
        )

    @classmethod
    def from_yaml(cls, config_path: str | Path) -> CBSConfig:
        return cls.from_dict(load_mapf_yaml_section(config_path))


def _pos_at(path: list[Position], t: int) -> Position:
    return path[t] if t < len(path) else path[-1]


def find_all_conflicts(
    solution: Mapping[str, list[Position]],
    cell_capacities: Optional[Mapping[Position, int]] = None,
    horizon_limit: Optional[int] = None,
) -> list[Conflict]:
    """Verilen coklu ajan rotalarindaki tum dugum ve kenar takas catismalarini bulur."""
    if len(solution) < 2:
        return []
    rids = sorted(solution.keys())
    max_len = max(len(solution[r]) for r in rids)
    t_end = min(max_len, horizon_limit + 1) if horizon_limit is not None else max_len
    caps = cell_capacities or {}
    conflicts: list[Conflict] = []

    for t in range(t_end):
        # 1. Dugum (vertex) catismalari
        occ: dict[Position, list[str]] = {}
        for rid in rids:
            p = _pos_at(solution[rid], t)
            occ.setdefault(p, []).append(rid)
        for pos, group in occ.items():
            cap = caps.get(pos, 1)
            if len(group) > cap:
                # Kapasitesi k olan hucreye m > k ajan girerse (k+1) ajandan en az biri kisitlanmalidir
                conflict_agents = tuple(group[: cap + 1])
                conflicts.append(
                    Conflict(
                        kind="vertex",
                        time=t,
                        robot_a=conflict_agents[0],
                        robot_b=conflict_agents[1],
                        pos_a=pos,
                        pos_b=pos,
                        agents=conflict_agents,
                    )
                )

        # 2. Kenar takas (edge/swap) catismalari (t -> t+1)
        if t + 1 < t_end:
            for i in range(len(rids)):
                ra = rids[i]
                ua = _pos_at(solution[ra], t)
                va = _pos_at(solution[ra], t + 1)
                if ua == va:
                    continue
                for j in range(i + 1, len(rids)):
                    rb = rids[j]
                    ub = _pos_at(solution[rb], t)
                    vb = _pos_at(solution[rb], t + 1)
                    if ua == vb and va == ub:
                        conflicts.append(
                            Conflict(
                                kind="edge",
                                time=t,
                                robot_a=ra,
                                robot_b=rb,
                                pos_a=ua,
                                pos_b=va,
                            )
                        )

    return conflicts


def build_conflict_avoidance_table(
    solution: Mapping[str, list[Position]],
    exclude_robot: str,
) -> tuple[dict[tuple[Position, int], int], dict[tuple[Position, Position, int], int], dict[Position, list[int]]]:
    """Diger ajanlarin yollarindan CAT (Conflict Avoidance Table) uretir."""
    v_cat: dict[tuple[Position, int], int] = {}
    e_cat: dict[tuple[Position, Position, int], int] = {}
    goal_hold_cat: dict[Position, list[int]] = {}
    for rid, path in solution.items():
        if rid == exclude_robot or not path:
            continue
        for idx, pos in enumerate(path):
            v_cat[(pos, idx)] = v_cat.get((pos, idx), 0) + 1
            if idx + 1 < len(path) and path[idx + 1] != pos:
                e_cat[(pos, path[idx + 1], idx)] = e_cat.get((pos, path[idx + 1], idx), 0) + 1
        goal_hold_cat.setdefault(path[-1], []).append(len(path) - 1)
    return v_cat, e_cat, goal_hold_cat


def count_transition_cat_conflicts(
    u: Position,
    v: Position,
    t: int,
    v_cat: Mapping[tuple[Position, int], int],
    e_cat: Mapping[tuple[Position, Position, int], int],
    goal_hold_cat: Mapping[Position, list[int]],
) -> int:
    nt = t + 1
    c = v_cat.get((v, nt), 0)
    for hold_t in goal_hold_cat.get(v, ()):
        if nt > hold_t:
            c += 1
    if u != v:
        c += e_cat.get((v, u, t), 0)
    return c


def cbs_low_level_search(
    state: SimulationState,
    robot_id: str,
    start: Position,
    goal: Position,
    vertex_constraints: set[tuple[Position, int]],
    edge_constraints: set[tuple[Position, Position, int]],
    stationary_res: ReservationTable,
    distance_cache: DirectedDistanceCache,
    hard_obstacles: frozenset[Position],
    max_time_horizon: int = 120,
    max_expansions: int = 20000,
    cat_solution: Optional[Mapping[str, list[Position]]] = None,
    horizon_limit: Optional[int] = None,
) -> Optional[list[Position]]:
    """Exact CBS alt seviye kisitli Space-Time A* cozucusu (CAT tie-breaking ile)."""
    h_map = distance_cache.distances_to(state, goal, hard_obstacles)
    h0 = start_heuristic(state, start, h_map, hard_obstacles)
    if not math.isfinite(h0):
        return None
    hop_map = distance_cache.hop_distances_to(state, goal, hard_obstacles)
    hop0 = start_hop_heuristic(state, start, hop_map, hard_obstacles)
    if hop0 < 0:
        return None

    # Stay-at-target kurali: hedefteki tum gelecek dugum kisitlarindan sonra durulabilir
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
        return None

    if cat_solution is not None:
        v_cat, e_cat, goal_hold_cat = build_conflict_avoidance_table(cat_solution, robot_id)
    else:
        v_cat, e_cat, goal_hold_cat = {}, {}, {}

    robot = state.robots.get(robot_id)
    kin_active = is_robot_kinematics_active(state, robot)
    start_ori = robot.orientation if robot is not None else Direction.NORTH

    start_key = (start, 0, start_ori)
    g_score: dict[tuple[Position, int, Direction], float] = {start_key: 0.0}
    c_score: dict[tuple[Position, int, Direction], int] = {start_key: 0}
    came_from: dict[tuple[Position, int, Direction], tuple[Position, int, Direction]] = {}
    # (f, cat_conflicts, h, t, pos, ori) -> f birincil oldugu icin kesin optimalite korunur
    open_heap: list[tuple[float, int, float, int, Position, Direction]] = [
        (h0, 0, h0, 0, start, start_ori)
    ]
    closed: set[tuple[Position, int, Direction]] = set()
    expansions = 0

    while open_heap:
        _, cur_c, _, t, cur, ori = heappop(open_heap)
        state_key = (cur, t, ori)
        if state_key in closed:
            continue

        if cur == goal and t >= min_goal_time:
            if stationary_res.can_hold_from(goal, t, ignore_robot=robot_id):
                path: list[Position] = [cur]
                node = state_key
                while node in came_from:
                    node = came_from[node]
                    path.append(node[0])
                path.reverse()
                return path

        closed.add(state_key)
        expansions += 1
        if expansions > max_expansions:
            return None

        if t + 1 > effective_horizon:
            continue

        g_cur = g_score[state_key]
        neighbors_dict = state.warehouse.adjacency.get(cur, {})
        candidates: list[tuple[Position, float]] = [(cur, 1.0)]
        for nb in sorted(neighbors_dict.keys()):
            if nb in hard_obstacles or state.warehouse.cells.get(nb) == CellType.OBSTACLE:
                continue
            candidates.append((nb, float(neighbors_dict[nb])))

        for nxt, step_cost in candidates:
            if kin_active and robot is not None:
                arr_t, arr_ori = kinematic_step_transition(state, robot, cur, nxt, t, ori)
            else:
                arr_t, arr_ori = t + 1, ori

            if arr_t > effective_horizon:
                continue
            nxt_key = (nxt, arr_t, arr_ori)
            if nxt_key in closed:
                continue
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
            prev_g = g_score.get(nxt_key, math.inf)
            prev_c = c_score.get(nxt_key, 10**9)

            if tentative_g < prev_g - 1e-12 or (
                abs(tentative_g - prev_g) <= 1e-12 and tentative_c < prev_c
            ):
                g_score[nxt_key] = tentative_g
                c_score[nxt_key] = tentative_c
                came_from[nxt_key] = state_key
                heappush(open_heap, (tentative_g + h_nxt, tentative_c, h_nxt, arr_t, nxt, arr_ori))

    return None


@dataclass
class _CTNode:
    node_id: int
    vertex_constraints: dict[str, frozenset[tuple[Position, int]]]
    edge_constraints: dict[str, frozenset[tuple[Position, Position, int]]]
    solution: dict[str, list[Position]]
    timelines: dict[str, list[Position]]
    cost: float
    conflicts: list[Conflict]


def solve_cbs_subset(
    state: SimulationState,
    agent_goals: Mapping[str, Position],
    stationary_res: ReservationTable,
    distance_cache: DirectedDistanceCache,
    hard_obstacles: frozenset[Position],
    max_ct_nodes: int = 2000,
    time_limit_ms: float = 2000.0,
    max_time_horizon: int = 120,
    low_level_max_expansions: int = 20000,
    horizon_limit: Optional[int] = None,
) -> tuple[Optional[dict[str, list[Position]]], CBSSolveStats]:
    """Verilen ajan alt kumesi icin Exact CBS (SIC-optimal) cozer."""
    t0 = time.perf_counter()
    stats = CBSSolveStats(suboptimality_w=1.0)
    rids = sorted(agent_goals.keys())
    if not rids:
        stats.optimal = True
        return {}, stats

    root_sol: dict[str, list[Position]] = {}
    root_timelines: dict[str, list[Position]] = {}
    root_vcons: dict[str, frozenset[tuple[Position, int]]] = {r: frozenset() for r in rids}
    root_econs: dict[str, frozenset[tuple[Position, Position, int]]] = {r: frozenset() for r in rids}

    for rid in rids:
        p = cbs_low_level_search(
            state=state,
            robot_id=rid,
            start=state.robots[rid].position,
            goal=agent_goals[rid],
            vertex_constraints=root_vcons[rid],
            edge_constraints=root_econs[rid],
            stationary_res=stationary_res,
            distance_cache=distance_cache,
            hard_obstacles=hard_obstacles,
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

    root_cost = float(sum(compute_path_cost(state.warehouse, tl) for tl in root_timelines.values()))
    root_conflicts = find_all_conflicts(
        root_timelines, state.warehouse.cell_capacities, horizon_limit=horizon_limit
    )
    root = _CTNode(
        node_id=0,
        vertex_constraints=root_vcons,
        edge_constraints=root_econs,
        solution=root_sol,
        timelines=root_timelines,
        cost=root_cost,
        conflicts=root_conflicts,
    )

    open_heap: list[tuple[float, int, int, _CTNode]] = [
        (root.cost, len(root.conflicts), root.node_id, root)
    ]
    next_id = 1
    expanded = 0

    while open_heap:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if elapsed_ms > time_limit_ms or expanded >= max_ct_nodes:
            stats.timed_out = True
            stats.ct_nodes_expanded = expanded
            stats.solve_time_ms = elapsed_ms
            return None, stats

        _, _, _, node = heappop(open_heap)
        expanded += 1

        if not node.conflicts:
            stats.optimal = True
            stats.ct_nodes_expanded = expanded
            stats.total_cost = node.cost
            stats.solve_time_ms = (time.perf_counter() - t0) * 1000.0
            return node.solution, stats

        conflict = node.conflicts[0]
        branches: list[tuple[str, Optional[tuple[Position, int]], Optional[tuple[Position, Position, int]]]]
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

            new_path = cbs_low_level_search(
                state=state,
                robot_id=target_rid,
                start=state.robots[target_rid].position,
                goal=agent_goals[target_rid],
                vertex_constraints=child_vcons[target_rid],
                edge_constraints=child_econs[target_rid],
                stationary_res=stationary_res,
                distance_cache=distance_cache,
                hard_obstacles=hard_obstacles,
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
            child_cost = float(
                sum(compute_path_cost(state.warehouse, tl) for tl in child_timelines.values())
            )
            child_conflicts = find_all_conflicts(
                child_timelines, state.warehouse.cell_capacities, horizon_limit=horizon_limit
            )
            child = _CTNode(
                node_id=next_id,
                vertex_constraints=child_vcons,
                edge_constraints=child_econs,
                solution=child_sol,
                timelines=child_timelines,
                cost=child_cost,
                conflicts=child_conflicts,
            )
            next_id += 1
            heappush(open_heap, (child.cost, len(child.conflicts), child.node_id, child))

    stats.ct_nodes_expanded = expanded
    stats.solve_time_ms = (time.perf_counter() - t0) * 1000.0
    return None, stats


class ExactCBSPlanner(BasePathPlanner):
    """Rol 2 / Madde 4: Conflict-Based Search (Exact CBS).

    Iki seviyeli (ust seviye Constraint Tree, alt seviye kisitli Space-Time A*)
    kesin optimal (SIC) merkezi MAPF cozucusu. Zaman asimi veya dugum limiti
    asildiginda canli operasyonun kesilmemesi icin guvenli oncelikli yedek
    planlayiciya duser ve `last_stats` uzerinde timeout/dugum metriklerini raporlar.
    """

    def __init__(self, config: Optional[CBSConfig] = None) -> None:
        self.config = config or CBSConfig()
        self._distance_cache = DirectedDistanceCache()
        self._last_stats: CBSSolveStats = CBSSolveStats()
        self._fallback_planner = PrioritizedSTAStarPlanner(
            PrioritizedSTAStarConfig(
                max_time_horizon=self.config.max_time_horizon,
                max_expansions=self.config.low_level_max_expansions,
                priority=self.config.priority,
            )
        )

    @property
    def last_stats(self) -> CBSSolveStats:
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

    def _partition_cbs_agents(
        self,
        state: SimulationState,
        goals: Mapping[str, Position],
        stationary_res: ReservationTable,
        hard_obstacles: frozenset[Position],
    ) -> tuple[dict[str, Position], list[str], list[str]]:
        """CBS'ye girecek tekil/erisilebilir hedefli ajanlari ve kuyruk ajanlarini ayirir."""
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

        cbs_goals: dict[str, Position] = {}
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
                cbs_goals[rid] = goal
                goal_counts[goal] = goal_counts.get(goal, 0) + 1
            else:
                queued_rids.append(rid)

        priority_order = [rid for _, rid in active_ranked]
        return cbs_goals, queued_rids, priority_order

    def plan_paths(
        self,
        state: SimulationState,
        goals: dict[str, Position],
        reservations: Optional[dict[Any, Any]] = None,
    ) -> tuple[Paths, list[DecisionEvent]]:
        paths: Paths = {}
        events: list[DecisionEvent] = []
        hard_obstacles = get_hard_obstacles(state)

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

        cbs_goals, queued_rids, priority_order = self._partition_cbs_agents(
            state, goals, stationary_res, hard_obstacles
        )

        sol, stats = solve_cbs_subset(
            state=state,
            agent_goals=cbs_goals,
            stationary_res=stationary_res,
            distance_cache=self._distance_cache,
            hard_obstacles=hard_obstacles,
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
                    actors=sorted(cbs_goals.keys()),
                    reason=(
                        f"[ExactCBS] {'Zaman/dugum limiti asildi' if stats.timed_out else 'Cozum bulunamadi'} "
                        f"(CT={stats.ct_nodes_expanded}, {stats.solve_time_ms:.1f}ms); "
                        f"PrioritizedST-A* yedek cozumune gecildi."
                    ),
                    metadata={
                        "planner": "ExactCBS",
                        "timed_out": stats.timed_out,
                        "ct_nodes_expanded": stats.ct_nodes_expanded,
                        "solve_time_ms": round(stats.solve_time_ms, 3),
                        "fallback": "prioritized_st_astar",
                    },
                )
            )
            events.extend(fb_events)
            return fb_paths, events

        # CBS optimal rotalarini isle ve rezervasyon tablosuna kaydet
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
                    actors=sorted(cbs_goals.keys()),
                    reason=(
                        f"[ExactCBS] {len(cbs_goals)} robot icin kesin optimal cozum "
                        f"(SIC={stats.total_cost:.0f}, CT={stats.ct_nodes_expanded} dugum)."
                    ),
                    metadata={
                        "planner": "ExactCBS",
                        "optimal": True,
                        "total_cost": stats.total_cost,
                        "ct_nodes_expanded": stats.ct_nodes_expanded,
                        "solve_time_ms": round(stats.solve_time_ms, 3),
                    },
                )
            )

        # Ortak/dolu hedef bekleyen kuyruk robotlarini CBS rotalarina cakismadan yaklastir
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

        # IDLE yield + tek adim guvence
        events.extend(
            plan_idle_yields(
                state=state,
                goals=goals,
                paths=paths,
                hard_obstacles=hard_obstacles,
                active_desired_next=active_desired_next,
                planner_tag="ExactCBS",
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
                planner_tag="ExactCBS",
            )
        )
        return paths, events
