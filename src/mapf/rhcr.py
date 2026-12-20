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
    Conflict,
    build_conflict_avoidance_table,
    count_transition_cat_conflicts,
    find_all_conflicts,
)
from src.mapf.common import (
    DirectedDistanceCache,
    PriorityConfig,
    ReservationTable,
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
    simulate_kinematic_trace,
    start_heuristic,
)
from src.mapf.prioritized_st_astar import StepCostFn, compute_safe_fallback_path

VALID_RHCR_SUB_SOLVERS = {"ecbs", "prioritized_st_astar", "congestion_astar"}


@dataclass(frozen=True)
class RHCRConfig:
    """RHCR / WHCA* kayan zaman penceresi yapilandirmasi (YAML destekli)."""
    window_w: int = 10
    replan_period_h: int = 5
    sub_solver: str = "ecbs"
    suboptimality_w: float = 1.2
    max_ct_nodes: int = 500
    time_limit_ms: float = 1000.0
    low_level_max_expansions: int = 15000
    alpha: float = 2.0
    beta: float = 3.0
    time_window: int = 1
    priority: PriorityConfig = field(default_factory=PriorityConfig)

    def __post_init__(self) -> None:
        if self.window_w < 1:
            raise ValueError(f"window_w en az 1 olmalidir: {self.window_w}")
        if self.replan_period_h < 1 or self.replan_period_h > self.window_w:
            raise ValueError(
                f"replan_period_h [1, window_w={self.window_w}] araliginda olmalidir: {self.replan_period_h}"
            )
        if self.sub_solver not in VALID_RHCR_SUB_SOLVERS:
            raise ValueError(
                f"Gecersiz RHCR alt cozucu '{self.sub_solver}'. Gecerliler: {sorted(VALID_RHCR_SUB_SOLVERS)}"
            )
        if self.suboptimality_w < 1.0 or not math.isfinite(self.suboptimality_w):
            raise ValueError(f"suboptimality_w >= 1.0 olmalidir: {self.suboptimality_w}")
        if self.time_limit_ms <= 0.0 or not math.isfinite(self.time_limit_ms):
            raise ValueError(f"time_limit_ms pozitif sonlu olmalidir: {self.time_limit_ms}")
        if self.max_ct_nodes < 1:
            raise ValueError(f"max_ct_nodes en az 1 olmalidir: {self.max_ct_nodes}")
        if self.low_level_max_expansions < 1:
            raise ValueError(
                f"low_level_max_expansions en az 1 olmalidir: {self.low_level_max_expansions}"
            )
        if self.alpha < 0.0 or not math.isfinite(self.alpha):
            raise ValueError(f"alpha negatif olmayan sonlu sayi olmalidir: {self.alpha}")
        if self.beta < 0.0 or not math.isfinite(self.beta):
            raise ValueError(f"beta negatif olmayan sonlu sayi olmalidir: {self.beta}")
        if self.time_window < 0:
            raise ValueError(f"time_window negatif olamaz: {self.time_window}")

    @classmethod
    def from_dict(cls, data: Optional[Mapping[str, Any]]) -> RHCRConfig:
        if not data:
            return cls()
        sec = data.get("rhcr", data)
        if not isinstance(sec, Mapping):
            sec = {}
        cong = data.get("congestion_astar") if isinstance(data.get("congestion_astar"), Mapping) else {}
        return cls(
            window_w=int(sec.get("window_w", 10)),
            replan_period_h=int(sec.get("replan_period_h", 5)),
            sub_solver=str(sec.get("sub_solver", "ecbs")),
            suboptimality_w=float(sec.get("suboptimality_w", 1.2)),
            max_ct_nodes=int(sec.get("max_ct_nodes", 500)),
            time_limit_ms=float(sec.get("time_limit_ms", 1000.0)),
            low_level_max_expansions=int(sec.get("low_level_max_expansions", 15000)),
            alpha=float(sec.get("alpha", cong.get("alpha", 2.0))),
            beta=float(sec.get("beta", cong.get("beta", 3.0))),
            time_window=int(sec.get("time_window", cong.get("time_window", 1))),
            priority=PriorityConfig.from_dict(
                sec.get("priority") or data.get("priority")
            ),
        )

    @classmethod
    def from_yaml(cls, config_path: str | Path) -> RHCRConfig:
        return cls.from_dict(load_mapf_yaml_section(config_path))


def windowed_space_time_astar(
    state: SimulationState,
    robot_id: str,
    start: Position,
    goal: Position,
    window_w: int,
    reservation_table: ReservationTable,
    distance_cache: DirectedDistanceCache,
    hard_obstacles: frozenset[Position],
    max_expansions: int = 15000,
    step_cost_fn: Optional[StepCostFn] = None,
    vertex_constraints: Optional[set[tuple[Position, int]]] = None,
    edge_constraints: Optional[set[tuple[Position, Position, int]]] = None,
    cat_solution: Optional[Mapping[str, list[Position]]] = None,
    suboptimality_w: float = 1.0,
) -> tuple[Optional[list[Position]], float, float]:
    """w adimlik kayan zaman penceresinde (WHCA* / RHCR) kisitli A* / Focal Search.

    Arama `t == window_w` anina veya hedefe (`pos == goal` ve pencere sonuna kadar guvenli
    kalabilme) ulasildiginda sonlanir. Donus: (yol, tahmini_tam_f_maliyeti, alt_sinir f_min).
    """
    h_map = distance_cache.distances_to(state, goal, hard_obstacles)
    h0 = start_heuristic(state, start, h_map, hard_obstacles)
    if not math.isfinite(h0):
        return None, math.inf, math.inf

    v_cons = vertex_constraints or set()
    e_cons = edge_constraints or set()

    min_goal_t = 0
    for c_pos, c_t in v_cons:
        if c_pos == goal and c_t <= window_w and c_t + 1 > min_goal_t:
            min_goal_t = c_t + 1

    if cat_solution is not None:
        v_cat, e_cat, goal_hold_cat = build_conflict_avoidance_table(cat_solution, robot_id)
    else:
        v_cat, e_cat, goal_hold_cat = {}, {}, {}

    def _can_hold_window(pos: Position, t_start: int) -> bool:
        for tt in range(t_start, window_w + 1):
            if not reservation_table.is_vertex_free(pos, tt, ignore_robot=robot_id):
                return False
            if (pos, tt) in v_cons:
                return False
        return True

    robot = state.robots.get(robot_id)
    kin_active = is_robot_kinematics_active(state, robot)
    start_ori = robot.orientation if robot is not None else Direction.NORTH

    start_key = (start, 0, start_ori)
    best_cost: dict[tuple[Position, int, Direction], tuple[float, int]] = {start_key: (0.0, 0)}
    came_from: dict[tuple[Position, int, Direction], tuple[Position, int, Direction]] = {}
    closed: set[tuple[Position, int, Direction]] = set()

    open_heap: list[tuple[float, float, int, Position, Direction, float, int]] = [
        (h0, h0, 0, start, start_ori, 0.0, 0)
    ]
    focal_heap: list[tuple[int, float, float, int, Position, Direction, float]] = [
        (0, h0, h0, 0, start, start_ori, 0.0)
    ]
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
        new_f_min = _clean_open_top()
        if new_f_min is None:
            break
        if new_f_min > f_min + 1e-12:
            f_min = new_f_min
            _promote_to_focal(suboptimality_w * f_min + 1e-12)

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
            f_min = new_f_min
            _promote_to_focal(suboptimality_w * f_min + 1e-12)
            if not focal_heap:
                break
            continue

        cur_c, cur_f, _, t, cur, ori, g_cur = popped
        state_key = (cur, t, ori)
        open_active.discard(state_key)
        in_focal.discard(state_key)

        reached_goal = cur == goal and t >= min_goal_t and _can_hold_window(goal, t)
        reached_window = t == window_w
        if reached_goal or reached_window:
            path: list[Position] = [cur]
            node = state_key
            while node in came_from:
                node = came_from[node]
                path.append(node[0])
            path.reverse()
            return path, cur_f, f_min

        closed.add(state_key)
        expansions += 1
        if expansions > max_expansions:
            return None, math.inf, math.inf

        if t + 1 > window_w:
            continue

        neighbors_dict = state.warehouse.adjacency.get(cur, {})
        candidates: list[tuple[Position, float]] = [(cur, 1.0)]
        for nb in sorted(neighbors_dict.keys()):
            if nb in hard_obstacles or state.warehouse.cells.get(nb) == CellType.OBSTACLE:
                continue
            candidates.append((nb, float(neighbors_dict[nb])))

        limit = suboptimality_w * f_min + 1e-12
        for nxt, base_cost in candidates:
            if kin_active and robot is not None:
                arr_t, arr_ori = kinematic_step_transition(state, robot, cur, nxt, t, ori)
            else:
                arr_t, arr_ori = t + 1, ori

            if arr_t > window_w:
                continue
            nxt_key = (nxt, arr_t, arr_ori)
            h_nxt = h0 if nxt == start else h_map.get(nxt, math.inf)
            if not math.isfinite(h_nxt):
                continue

            mid_cat = 0
            if arr_t > t + 1:
                blocked_mid = False
                for mid_t in range(t + 1, arr_t):
                    if (cur, mid_t) in v_cons or not reservation_table.can_transition(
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
            if (nxt, arr_t) in v_cons:
                continue
            if nxt != cur and (cur, nxt, move_t) in e_cons:
                continue
            if not reservation_table.can_transition(cur, nxt, move_t, ignore_robot=robot_id):
                continue

            move_cost = (
                step_cost_fn(cur, nxt, move_t, base_cost)
                if step_cost_fn is not None
                else base_cost
            )
            hold_ticks = move_t - t
            tentative_g = g_cur + float(hold_ticks) + move_cost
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

    return None, math.inf, math.inf


@dataclass
class _WindowedCTNode:
    node_id: int
    vertex_constraints: dict[str, frozenset[tuple[Position, int]]]
    edge_constraints: dict[str, frozenset[tuple[Position, Position, int]]]
    solution: dict[str, list[Position]]
    timelines: dict[str, list[Position]]
    f_costs: dict[str, float]
    lower_bounds: dict[str, float]
    cost: float
    lb: float
    conflicts: list[Conflict]


class RHCRPlanner(BasePathPlanner):
    """Rol 2 / Madde 6: RHCR / WHCA* (Rolling-Horizon Collision Resolution).

    Her `replan_period_h` adimda bir (veya dinamik engel/hedef degisiminde)
    ileriye donuk `window_w` adimlik cakismasiz pencere planlar.
    Alt cozucu olarak `ecbs`, `prioritized_st_astar` veya `congestion_astar` secilebilir.
    """

    def __init__(self, config: Optional[RHCRConfig] = None) -> None:
        self.config = config or RHCRConfig()
        self._distance_cache = DirectedDistanceCache()
        self._last_plan_tick: Optional[int] = None
        self._cached_paths: dict[str, list[Position]] = {}
        self._cached_traces: dict[str, list[tuple[Position, Direction, int]]] = {}
        self._cached_goals: dict[str, Position] = {}
        self._cached_obstacles: frozenset[Position] = frozenset()
        self._cached_turn_penalty: bool = False
        self._cached_robot_kinematics: dict[str, tuple[bool, int]] = {}
        self._replan_count: int = 0
        self._cache_hit_count: int = 0

    def _invalidate_cache(self) -> None:
        self._last_plan_tick = None
        self._cached_paths.clear()
        self._cached_traces.clear()
        self._cached_goals.clear()
        self._cached_robot_kinematics.clear()

    @property
    def replan_count(self) -> int:
        return self._replan_count

    @property
    def cache_hit_count(self) -> int:
        return self._cache_hit_count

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

    def _can_reuse_cached_window(
        self,
        state: SimulationState,
        goals: Mapping[str, Position],
        hard_obstacles: frozenset[Position],
        reservations: Optional[Mapping[Any, Any]],
    ) -> bool:
        if self._last_plan_tick is None or reservations:
            return False
        elapsed = state.tick - self._last_plan_tick
        if elapsed <= 0 or elapsed >= self.config.replan_period_h:
            return False
        if state.enable_turn_penalty != self._cached_turn_penalty:
            return False
        if hard_obstacles != self._cached_obstacles:
            return False
        if dict(goals) != self._cached_goals:
            return False

        # Tum aktif robotlarin kinematik pencere iziyle (konum, yon, degraded) hizali olmasi gerekir
        for rid, goal in goals.items():
            robot = state.robots.get(rid)
            if robot is None:
                return False
            if is_stationary_robot(robot, goals):
                continue
            kin_sig = (robot.is_degraded, max(1, robot.speed_divisor))
            if self._cached_robot_kinematics.get(rid) != kin_sig:
                return False
            cached = self._cached_paths.get(rid)
            trace = self._cached_traces.get(rid)
            if not cached or not trace or elapsed >= len(trace):
                return False
            exp_pos, exp_ori, spatial_idx = trace[elapsed]
            if exp_pos != robot.position:
                return False
            if state.enable_turn_penalty and exp_ori != robot.orientation:
                return False
            # Hedefe varmadiysa pencere icinde en az bir sonraki adim olmali
            if robot.position != goal and spatial_idx + 1 >= len(cached):
                return False
        return True

    def _build_congestion_cost_fn(
        self,
        state: SimulationState,
        robot_id: str,
        res_table: ReservationTable,
    ) -> Optional[StepCostFn]:
        if self.config.sub_solver != "congestion_astar":
            return None
        alpha = self.config.alpha
        beta = self.config.beta
        tw = self.config.time_window
        nb_cache: dict[Position, list[Position]] = {}

        def _nbs(pos: Position) -> list[Position]:
            nbs = nb_cache.get(pos)
            if nbs is None:
                nbs = [
                    nb
                    for nb in state.warehouse.adjacency.get(pos, {}).keys()
                    if state.warehouse.cells.get(nb) != CellType.OBSTACLE
                ]
                nb_cache[pos] = nbs
            return nbs

        def step_cost(u: Position, v: Position, t: int, base_cost: float) -> float:
            c = base_cost
            if alpha > 0.0:
                c += alpha * res_table.corridor_density(
                    v, t + 1, neighbors=_nbs(v), time_window=tw, ignore_robot=robot_id
                )
            if beta > 0.0 and u != v and res_table.has_reverse_flow(u, v, t, time_window=tw):
                c += beta
            return c

        return step_cost

    def _solve_windowed_prioritized(
        self,
        state: SimulationState,
        ranked_rids: list[str],
        goals: Mapping[str, Position],
        res_table: ReservationTable,
        hard_obstacles: frozenset[Position],
    ) -> dict[str, list[Position]]:
        solved: dict[str, list[Position]] = {}
        w = self.config.window_w
        for rid in ranked_rids:
            cur = state.robots[rid].position
            goal = goals[rid]
            step_fn = self._build_congestion_cost_fn(state, rid, res_table)
            path, _, _ = windowed_space_time_astar(
                state=state,
                robot_id=rid,
                start=cur,
                goal=goal,
                window_w=w,
                reservation_table=res_table,
                distance_cache=self._distance_cache,
                hard_obstacles=hard_obstacles,
                max_expansions=self.config.low_level_max_expansions,
                step_cost_fn=step_fn,
            )
            if path is not None:
                solved[rid] = path
                tl = expand_kinematic_timeline(state, state.robots[rid], path)
                # Pencere icinde hedefe ulastiysa w'ye kadar orada tut
                hold_end = path[-1] == goal
                res_table.reserve_path(rid, tl, hold_at_end=False, start_t=0)
                if hold_end:
                    for tt in range(len(tl), w + 1):
                        res_table._add_vertex(goal, tt, rid)
            else:
                fb = compute_safe_fallback_path(
                    state, rid, cur, goal, res_table, self._distance_cache, hard_obstacles
                )
                solved[rid] = fb
                res_table.reserve_path(
                    rid,
                    expand_kinematic_timeline(state, state.robots[rid], fb),
                    hold_at_end=False,
                    start_t=0,
                )
        return solved

    def _solve_windowed_ecbs(
        self,
        state: SimulationState,
        agent_goals: Mapping[str, Position],
        stationary_res: ReservationTable,
        hard_obstacles: frozenset[Position],
    ) -> Optional[dict[str, list[Position]]]:
        t0 = time.perf_counter()
        w_hor = self.config.window_w
        sub_w = self.config.suboptimality_w
        rids = sorted(agent_goals.keys())
        if not rids:
            return {}

        root_sol: dict[str, list[Position]] = {}
        root_timelines: dict[str, list[Position]] = {}
        root_f: dict[str, float] = {}
        root_lb: dict[str, float] = {}
        root_vcons: dict[str, frozenset[tuple[Position, int]]] = {r: frozenset() for r in rids}
        root_econs: dict[str, frozenset[tuple[Position, Position, int]]] = {r: frozenset() for r in rids}

        for rid in rids:
            p, f_val, lb_val = windowed_space_time_astar(
                state=state,
                robot_id=rid,
                start=state.robots[rid].position,
                goal=agent_goals[rid],
                window_w=w_hor,
                reservation_table=stationary_res,
                distance_cache=self._distance_cache,
                hard_obstacles=hard_obstacles,
                max_expansions=self.config.low_level_max_expansions,
                vertex_constraints=root_vcons[rid],
                edge_constraints=root_econs[rid],
                cat_solution=root_timelines,
                suboptimality_w=sub_w,
            )
            if p is None:
                return None
            root_sol[rid] = p
            root_timelines[rid] = expand_kinematic_timeline(state, state.robots[rid], p)
            root_f[rid] = f_val
            root_lb[rid] = lb_val

        root_conflicts = find_all_conflicts(
            root_timelines, state.warehouse.cell_capacities, horizon_limit=w_hor
        )
        root = _WindowedCTNode(
            node_id=0,
            vertex_constraints=root_vcons,
            edge_constraints=root_econs,
            solution=root_sol,
            timelines=root_timelines,
            f_costs=root_f,
            lower_bounds=root_lb,
            cost=float(sum(root_f.values())),
            lb=float(sum(root_lb.values())),
            conflicts=root_conflicts,
        )

        open_nodes: dict[int, _WindowedCTNode] = {0: root}
        open_heap: list[tuple[float, float, int]] = [(root.lb, root.cost, 0)]
        focal_heap: list[tuple[int, float, int]] = [(len(root.conflicts), root.cost, 0)]
        pending_focal_heap: list[tuple[float, int]] = []
        in_focal: set[int] = {0}
        lb_min = root.lb
        next_id = 1
        expanded = 0

        def _lb_min() -> Optional[float]:
            while open_heap:
                lb_val, _, nid = open_heap[0]
                if nid not in open_nodes:
                    heappop(open_heap)
                    continue
                return lb_val
            return None

        def _promote_wct_to_focal(limit_val: float) -> None:
            while pending_focal_heap and pending_focal_heap[0][0] <= limit_val:
                _, nid = heappop(pending_focal_heap)
                nd = open_nodes.get(nid)
                if nd is None or nid in in_focal:
                    continue
                in_focal.add(nid)
                heappush(focal_heap, (len(nd.conflicts), nd.cost, nid))

        while open_nodes:
            if (
                (time.perf_counter() - t0) * 1000.0 > self.config.time_limit_ms
                or expanded >= self.config.max_ct_nodes
            ):
                return None

            cur_lb = _lb_min()
            if cur_lb is None:
                break
            if cur_lb > lb_min + 1e-12:
                lb_min = cur_lb
                _promote_wct_to_focal(sub_w * lb_min + 1e-12)

            node: Optional[_WindowedCTNode] = None
            while focal_heap:
                _, _, nid = heappop(focal_heap)
                if nid in open_nodes:
                    node = open_nodes.pop(nid)
                    in_focal.discard(nid)
                    break

            if node is None:
                lb_min = cur_lb
                _promote_wct_to_focal(sub_w * lb_min + 1e-12)
                if not focal_heap:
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
                return node.solution

            conflict = node.conflicts[0]
            if conflict.kind == "vertex":
                branch_agents = (
                    conflict.agents if conflict.agents else (conflict.robot_a, conflict.robot_b)
                )
                branches = [
                    (rid, (conflict.pos_a, conflict.time), None)
                    for rid in branch_agents
                ]
            else:
                branches = [
                    (conflict.robot_a, None, (conflict.pos_a, conflict.pos_b, conflict.time)),
                    (conflict.robot_b, None, (conflict.pos_b, conflict.pos_a, conflict.time)),
                ]
            lim = sub_w * lb_min + 1e-12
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

                np_path, np_f, np_lb = windowed_space_time_astar(
                    state=state,
                    robot_id=target_rid,
                    start=state.robots[target_rid].position,
                    goal=agent_goals[target_rid],
                    window_w=w_hor,
                    reservation_table=stationary_res,
                    distance_cache=self._distance_cache,
                    hard_obstacles=hard_obstacles,
                    max_expansions=self.config.low_level_max_expansions,
                    vertex_constraints=child_vcons[target_rid],
                    edge_constraints=child_econs[target_rid],
                    cat_solution=node.timelines,
                    suboptimality_w=sub_w,
                )
                if np_path is None:
                    continue

                child_sol = dict(node.solution)
                child_sol[target_rid] = np_path
                child_timelines = dict(node.timelines)
                child_timelines[target_rid] = expand_kinematic_timeline(
                    state, state.robots[target_rid], np_path
                )
                child_f = dict(node.f_costs)
                child_f[target_rid] = np_f
                child_lbs = dict(node.lower_bounds)
                child_lbs[target_rid] = max(np_lb, node.lower_bounds[target_rid])
                c_cost = float(sum(child_f.values()))
                c_lb = float(sum(child_lbs.values()))
                c_conflicts = find_all_conflicts(
                    child_timelines, state.warehouse.cell_capacities, horizon_limit=w_hor
                )
                child = _WindowedCTNode(
                    node_id=next_id,
                    vertex_constraints=child_vcons,
                    edge_constraints=child_econs,
                    solution=child_sol,
                    timelines=child_timelines,
                    f_costs=child_f,
                    lower_bounds=child_lbs,
                    cost=c_cost,
                    lb=c_lb,
                    conflicts=c_conflicts,
                )
                open_nodes[next_id] = child
                heappush(open_heap, (c_lb, c_cost, next_id))
                if c_cost <= lim:
                    in_focal.add(next_id)
                    heappush(focal_heap, (len(c_conflicts), c_cost, next_id))
                else:
                    heappush(pending_focal_heap, (c_cost, next_id))
                next_id += 1

        return None

    def _compute_full_priority(
        self,
        state: SimulationState,
        goals: Mapping[str, Position],
        hard_obstacles: frozenset[Position],
        skip_rids: set[str],
    ) -> tuple[list[str], list[str]]:
        active_ranked: list[tuple[tuple[int, float, float, str], str]] = []
        for rid, goal in goals.items():
            if rid not in state.robots or rid in skip_rids:
                continue
            robot = state.robots[rid]
            h0 = self._distance_cache.distance(state, robot.position, goal, hard_obstacles)
            pkey = compute_priority_key(
                state,
                robot,
                goal,
                config=self.config.priority,
                heuristic_dist=h0 if math.isfinite(h0) else 1e6,
            )
            active_ranked.append((pkey, rid))
        active_ranked.sort(key=lambda item: item[0])
        priority_order = [rid for _, rid in active_ranked]
        priority_set = set(priority_order)
        full_priority = priority_order + [
            rid for rid in sorted(state.robots.keys()) if rid not in priority_set
        ]
        return priority_order, full_priority

    def plan_paths(
        self,
        state: SimulationState,
        goals: dict[str, Position],
        reservations: Optional[dict[Any, Any]] = None,
    ) -> tuple[Paths, list[DecisionEvent]]:
        paths: Paths = {}
        events: list[DecisionEvent] = []
        hard_obstacles = get_hard_obstacles(state)
        tag = f"RHCR({self.config.sub_solver},w={self.config.window_w},h={self.config.replan_period_h})"

        # 1. Kayan pencere onbellegi gecerliyse yeniden planlama yapmadan pencereyi ilerlet
        if self._can_reuse_cached_window(state, goals, hard_obstacles, reservations):
            self._cache_hit_count += 1
            elapsed = state.tick - (self._last_plan_tick or 0)
            stationary_rids: set[str] = set()
            active_desired_next: set[Position] = set()
            for rid, robot in sorted(state.robots.items()):
                if is_stationary_robot(robot, goals):
                    paths[rid] = [robot.position]
                    stationary_rids.add(rid)
                elif rid in goals and rid in self._cached_paths and rid in self._cached_traces:
                    _, _, spatial_idx = self._cached_traces[rid][elapsed]
                    sliced = list(self._cached_paths[rid][spatial_idx:])
                    paths[rid] = sliced if sliced else [robot.position]
                    if len(paths[rid]) >= 2:
                        active_desired_next.add(paths[rid][1])
            _, full_priority = self._compute_full_priority(
                state, goals, hard_obstacles, stationary_rids
            )
            events.extend(
                plan_idle_yields(state, goals, paths, hard_obstacles, active_desired_next, planner_tag=tag)
            )
            safety_events = enforce_step_safety(
                state, goals, paths, hard_obstacles, priority_order=full_priority, planner_tag=tag
            )
            events.extend(safety_events)
            if safety_events:
                # Guvenlik bekletmesi +1 tick kayma yarattiysa sonraki tick'te temiz replan yap
                self._invalidate_cache()
            return paths, events

        # 2. Yeni kayan zaman penceresi (w adimlik) planlamasi
        self._replan_count += 1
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

        priority_order, full_priority = self._compute_full_priority(
            state, goals, hard_obstacles, set(paths.keys())
        )

        window_paths: Optional[dict[str, list[Position]]] = None
        if self.config.sub_solver == "ecbs" and priority_order:
            ecbs_goals: dict[str, Position] = {}
            queued_rids: list[str] = []
            goal_counts: dict[Position, int] = {}
            for rid in priority_order:
                g = goals[rid]
                cap = state.warehouse.cell_capacities.get(g, 1)
                perm_occ = sum(1 for _, r in stationary_res.permanent.get(g, ()) if r != rid)
                dist = self._distance_cache.distance(
                    state, state.robots[rid].position, g, hard_obstacles
                )
                if math.isfinite(dist) and goal_counts.get(g, 0) + perm_occ < cap:
                    ecbs_goals[rid] = g
                    goal_counts[g] = goal_counts.get(g, 0) + 1
                else:
                    queued_rids.append(rid)

            ecbs_sol = self._solve_windowed_ecbs(
                state, ecbs_goals, stationary_res, hard_obstacles
            )
            if ecbs_sol is not None:
                window_paths = dict(ecbs_sol)
                if queued_rids:
                    comb_res = ReservationTable(
                        cell_capacities=state.warehouse.cell_capacities,
                        hard_obstacles=hard_obstacles,
                    )
                    comb_res.load_external_reservations(stationary_res)
                    w_hor = self.config.window_w
                    for rid, p in ecbs_sol.items():
                        tl = expand_kinematic_timeline(state, state.robots[rid], p)
                        comb_res.reserve_path(
                            rid,
                            tl,
                            hold_at_end=False,
                            start_t=0,
                        )
                        g_rid = ecbs_goals.get(rid)
                        if g_rid is not None and p and p[-1] == g_rid:
                            for tt in range(len(tl), w_hor + 1):
                                comb_res._add_vertex(g_rid, tt, rid)
                    queued_paths = self._solve_windowed_prioritized(
                        state, queued_rids, goals, comb_res, hard_obstacles
                    )
                    window_paths.update(queued_paths)

        if window_paths is None:
            res_table = ReservationTable(
                cell_capacities=state.warehouse.cell_capacities,
                hard_obstacles=hard_obstacles,
            )
            res_table.load_external_reservations(stationary_res)
            window_paths = self._solve_windowed_prioritized(
                state, priority_order, goals, res_table, hard_obstacles
            )

        active_desired_next: set[Position] = set()
        for rid, p in window_paths.items():
            paths[rid] = p
            if len(p) >= 2:
                active_desired_next.add(p[1])

        events.extend(
            plan_idle_yields(state, goals, paths, hard_obstacles, active_desired_next, planner_tag=tag)
        )
        safety_events = enforce_step_safety(
            state, goals, paths, hard_obstacles, priority_order=full_priority, planner_tag=tag
        )
        events.extend(safety_events)

        if safety_events:
            # enforce_step_safety._hold +1 tick kaydirma yaptiysa kaymis yolu onbellege yazma
            self._invalidate_cache()
        else:
            # Guncel pencereyi kinematik izleriyle birlikte onbellege al
            self._last_plan_tick = state.tick
            self._cached_paths = {rid: list(p) for rid, p in paths.items()}
            self._cached_traces = {
                rid: simulate_kinematic_trace(
                    state,
                    state.robots[rid],
                    p,
                    max_ticks=self.config.replan_period_h + 1,
                )
                for rid, p in paths.items()
                if rid in state.robots
            }
            self._cached_goals = dict(goals)
            self._cached_obstacles = hard_obstacles
            self._cached_turn_penalty = state.enable_turn_penalty
            self._cached_robot_kinematics = {
                rid: (r.is_degraded, max(1, r.speed_divisor))
                for rid, r in state.robots.items()
            }
        return paths, events
