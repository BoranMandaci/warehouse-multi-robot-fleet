from __future__ import annotations

from dataclasses import dataclass, field
from heapq import heappop, heappush
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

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

StepCostFn = Callable[[Position, Position, int, float], float]


@dataclass(frozen=True)
class PrioritizedSTAStarConfig:
    """Prioritized Planning + Space-Time A* yapilandirmasi (YAML destekli)."""
    max_time_horizon: int = 120
    max_expansions: int = 20000
    allow_goal_wait_extension: bool = True
    priority: PriorityConfig = field(default_factory=PriorityConfig)

    def __post_init__(self) -> None:
        if self.max_time_horizon < 2:
            raise ValueError(f"max_time_horizon en az 2 olmalidir: {self.max_time_horizon}")
        if self.max_expansions < 1:
            raise ValueError(f"max_expansions en az 1 olmalidir: {self.max_expansions}")

    @classmethod
    def from_dict(cls, data: Optional[Mapping[str, Any]]) -> PrioritizedSTAStarConfig:
        if not data:
            return cls()
        sec = data.get("prioritized_st_astar", data)
        if not isinstance(sec, Mapping):
            sec = {}
        return cls(
            max_time_horizon=int(sec.get("max_time_horizon", 120)),
            max_expansions=int(sec.get("max_expansions", 20000)),
            allow_goal_wait_extension=bool(sec.get("allow_goal_wait_extension", True)),
            priority=PriorityConfig.from_dict(
                sec.get("priority") or data.get("priority")
            ),
        )

    @classmethod
    def from_yaml(cls, config_path: str | Path) -> PrioritizedSTAStarConfig:
        return cls.from_dict(load_mapf_yaml_section(config_path))


def _is_goal_permanently_full(
    reservation_table: ReservationTable,
    goal: Position,
    robot_id: str,
) -> bool:
    cap = reservation_table.capacity(goal)
    perm_others = sum(
        1 for _, rid in reservation_table.permanent.get(goal, ()) if rid != robot_id
    )
    return perm_others >= cap


def space_time_astar(
    state: SimulationState,
    robot_id: str,
    start: Position,
    goal: Position,
    reservation_table: ReservationTable,
    distance_cache: DirectedDistanceCache,
    hard_obstacles: frozenset[Position],
    max_time_horizon: int = 120,
    max_expansions: int = 20000,
    require_safe_hold: bool = True,
    step_cost_fn: Optional[StepCostFn] = None,
    min_goal_time: int = 0,
    vertex_constraints: Optional[set[tuple[Position, int]]] = None,
    edge_constraints: Optional[set[tuple[Position, Position, int]]] = None,
) -> Optional[list[Position]]:
    """3B (x, y, t) zaman-uzay grafinda dugum ve kenar rezervasyonlu A* aramasi."""
    if start == goal and min_goal_time <= 0:
        if not require_safe_hold or reservation_table.can_hold_from(goal, 0, ignore_robot=robot_id):
            return [start]

    h_map = distance_cache.distances_to(state, goal, hard_obstacles)
    h0 = start_heuristic(state, start, h_map, hard_obstacles)
    if not math.isfinite(h0):
        return None
    hop_map = distance_cache.hop_distances_to(state, goal, hard_obstacles)
    hop0 = start_hop_heuristic(state, start, hop_map, hard_obstacles)
    if hop0 < 0:
        return None

    # Hedef hucre kalici olarak baska robotlarca doluysa (or. dolu sarj/hazirlama istasyonu)
    # sonsuz arama yapmadan yaklasma politikasina dus
    if require_safe_hold and _is_goal_permanently_full(reservation_table, goal, robot_id):
        return None

    effective_horizon = max(
        min(max_time_horizon, max(hop0 + 40, reservation_table.max_reserved_t + 25)),
        min(max_time_horizon, min_goal_time + 10),
    )
    if hop0 > effective_horizon:
        effective_horizon = min(max_time_horizon, hop0 + 10)
    if hop0 > effective_horizon:
        return None

    v_cons = vertex_constraints or set()
    e_cons = edge_constraints or set()
    robot = state.robots.get(robot_id)
    kin_active = is_robot_kinematics_active(state, robot)
    start_ori = robot.orientation if robot is not None else Direction.NORTH

    start_state = (start, 0, start_ori)
    g_score: dict[tuple[Position, int, Direction], float] = {start_state: 0.0}
    came_from: dict[tuple[Position, int, Direction], tuple[Position, int, Direction]] = {}
    # (f, h, t, pos, ori) -> esit f'te hedefe daha yakin olani tercih et
    open_heap: list[tuple[float, float, int, Position, Direction]] = [(h0, h0, 0, start, start_ori)]
    closed: set[tuple[Position, int, Direction]] = set()
    expansions = 0

    while open_heap:
        _, _, t, cur, ori = heappop(open_heap)
        state_key = (cur, t, ori)
        if state_key in closed:
            continue

        if cur == goal and t >= min_goal_time:
            if not require_safe_hold or reservation_table.can_hold_from(
                goal, t, ignore_robot=robot_id
            ):
                # Kisitlar varsa t sonrasinda goal'da dugum kisiti olup olmadigini kontrol et
                has_future_vcon = any(
                    c_pos == goal and c_t > t for c_pos, c_t in v_cons
                )
                if not has_future_vcon:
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

        # Aday hareketler: yonlu komsular + yerinde bekleme (cur -> cur)
        neighbors_dict = state.warehouse.adjacency.get(cur, {})
        candidates: list[tuple[Position, float]] = [(cur, 1.0)]
        for nb in sorted(neighbors_dict.keys()):
            if nb in hard_obstacles:
                continue
            if state.warehouse.cells.get(nb) == CellType.OBSTACLE:
                continue
            candidates.append((nb, float(neighbors_dict[nb])))

        for nxt, base_cost in candidates:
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

            # Kinematik donus/yavaslama sirasindaki ara bekleme tick'lerinin cakisma kontrolu
            if arr_t > t + 1:
                blocked_mid = False
                for mid_t in range(t + 1, arr_t):
                    if (cur, mid_t) in v_cons or not reservation_table.can_transition(
                        cur, cur, mid_t - 1, ignore_robot=robot_id
                    ):
                        blocked_mid = True
                        break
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
            if tentative_g < g_score.get(nxt_key, math.inf):
                g_score[nxt_key] = tentative_g
                came_from[nxt_key] = state_key
                heappush(open_heap, (tentative_g + h_nxt, h_nxt, arr_t, nxt, arr_ori))

    return None


def compute_safe_fallback_path(
    state: SimulationState,
    robot_id: str,
    cur: Position,
    goal: Position,
    reservation_table: ReservationTable,
    distance_cache: DirectedDistanceCache,
    hard_obstacles: frozenset[Position],
) -> list[Position]:
    """Space-Time A* cozum bulamadiginda (or. dolu hedef istasyon / ufuk siniri) guvenli 1 adim uretir."""
    h_map = distance_cache.distances_to(state, goal, hard_obstacles)

    # 1. Hedefe yaklastiran ve t+1 icin rezervasyonla cakismayan en iyi komsu
    valid_moves: list[tuple[float, bool, Position]] = []
    for nb in sorted(state.warehouse.adjacency.get(cur, {}).keys()):
        if nb in hard_obstacles or state.warehouse.cells.get(nb) == CellType.OBSTACLE:
            continue
        if not reservation_table.can_transition(cur, nb, 0, ignore_robot=robot_id):
            continue
        d = h_map.get(nb, math.inf)
        valid_moves.append((d, False, nb))

    can_wait = reservation_table.can_transition(cur, cur, 0, ignore_robot=robot_id)
    cur_d = h_map.get(cur, math.inf)

    if valid_moves:
        valid_moves.sort(key=lambda item: (item[0], item[2]))
        best_d, _, best_nb = valid_moves[0]
        # Hedefe yaklasabiliyorsa ilerle; ya da mevcut hucre t+1'de baska yuksek oncelikli robota
        # rezerve edildiyse kenara cekil (sidestep)!
        if best_d < cur_d or not can_wait:
            return [cur, best_nb]

    if can_wait:
        return [cur, cur]

    # Son care: hedefe uzaklassa bile bosta olan ilk hucreye cekil
    if valid_moves:
        return [cur, valid_moves[0][2]]

    return [cur, cur]


class PrioritizedSTAStarPlanner(BasePathPlanner):
    """Rol 2 / Madde 2: Prioritized Planning + 3B (x, y, t) Space-Time A*.

    Dinamik oncelik siralamasi (kritik batarya, acil teslim suresi, yuklu tasima,
    bekleme suresi) ile robotlari sirayla zaman-uzay rezervasyon tablosuna planlar.
    """

    def __init__(self, config: Optional[PrioritizedSTAStarConfig] = None) -> None:
        self.config = config or PrioritizedSTAStarConfig()
        self._distance_cache = DirectedDistanceCache()
        self._last_reservation_table: Optional[ReservationTable] = None

    @property
    def last_reservation_table(self) -> Optional[ReservationTable]:
        return self._last_reservation_table

    def estimate_ticks(
        self,
        state: SimulationState,
        robot: RobotState,
        order: Order,
        tentative: Mapping[str, str],
    ) -> float:
        """Coupled mod arayuzu uyumlulugu icin yonlu mesafe tahmini."""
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

    def _build_step_cost_fn(
        self,
        state: SimulationState,
        robot_id: str,
        reservation_table: ReservationTable,
    ) -> Optional[StepCostFn]:
        """Alt siniflar (or. Congestion-Aware ST-A*) adim maliyet fonksiyonunu ozellestirebilir."""
        return None

    def _planner_tag(self) -> str:
        return "PrioritizedST-A*"

    def plan_paths(
        self,
        state: SimulationState,
        goals: dict[str, Position],
        reservations: Optional[dict[Any, Any]] = None,
    ) -> tuple[Paths, list[DecisionEvent]]:
        paths: Paths = {}
        events: list[DecisionEvent] = []
        hard_obstacles = get_hard_obstacles(state)
        tag = self._planner_tag()

        res_table = ReservationTable(
            cell_capacities=state.warehouse.cell_capacities,
            hard_obstacles=hard_obstacles,
        )
        res_table.load_external_reservations(reservations)

        # 1. Sabit (BROKEN, CHARGING, islemdeki, hedefteki) ve cikmaz cepteki IDLE robotlari kalici rezerve et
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
                res_table.reserve_stationary(rid, robot.position, start_t=0)

        # 2. Aktif robotlari dinamik oncelige gore sirala
        active_entries: list[tuple[tuple[int, float, float, str], str, float]] = []
        for rid, goal in goals.items():
            if rid not in state.robots or rid in paths:
                continue
            robot = state.robots[rid]
            h0 = self._distance_cache.distance(state, robot.position, goal, hard_obstacles)
            pkey = compute_priority_key(
                state=state,
                robot=robot,
                goal=goal,
                config=self.config.priority,
                heuristic_dist=h0 if math.isfinite(h0) else 1e6,
            )
            active_entries.append((pkey, rid, h0))

        active_entries.sort(key=lambda item: item[0])
        priority_order = [rid for _, rid, _ in active_entries]

        # 3. Oncelik sirasiyla 3B Space-Time A* planlamasi ve rezervasyon
        active_desired_next: set[Position] = set()
        for _, rid, h0 in active_entries:
            robot = state.robots[rid]
            cur = robot.position
            goal = goals[rid]
            step_cost_fn = self._build_step_cost_fn(state, rid, res_table)

            planned = space_time_astar(
                state=state,
                robot_id=rid,
                start=cur,
                goal=goal,
                reservation_table=res_table,
                distance_cache=self._distance_cache,
                hard_obstacles=hard_obstacles,
                max_time_horizon=self.config.max_time_horizon,
                max_expansions=self.config.max_expansions,
                require_safe_hold=self.config.allow_goal_wait_extension,
                step_cost_fn=step_cost_fn,
            )

            if planned is not None:
                paths[rid] = planned
                res_table.reserve_path(
                    rid,
                    expand_kinematic_timeline(state, robot, planned),
                    hold_at_end=True,
                    start_t=0,
                )
                if len(planned) >= 2:
                    active_desired_next.add(planned[1])
                extra_steps = (len(planned) - 1) - (int(h0) if math.isfinite(h0) else 0)
                if extra_steps > 0 and len(planned) >= 2:
                    events.append(
                        DecisionEvent(
                            tick=state.tick,
                            category=EventCategory.ROUTING,
                            actors=[rid],
                            reason=(
                                f"[{tag}] {rid} zaman-uzay cakismasindan kacinmak icin "
                                f"+{extra_steps} adimlik alternatif/beklemeli rota secti."
                            ),
                            cost_delta=float(extra_steps),
                            metadata={
                                "planner": tag,
                                "goal": goal,
                                "extra_steps": extra_steps,
                            },
                        )
                    )
            else:
                fallback = compute_safe_fallback_path(
                    state=state,
                    robot_id=rid,
                    cur=cur,
                    goal=goal,
                    reservation_table=res_table,
                    distance_cache=self._distance_cache,
                    hard_obstacles=hard_obstacles,
                )
                paths[rid] = fallback
                # Yedek kisa yolu yalnizca mevcut pencerede rezerve et (kalici kilitleme yapma)
                res_table.reserve_path(
                    rid,
                    expand_kinematic_timeline(state, robot, fallback),
                    hold_at_end=False,
                    start_t=0,
                )
                if len(fallback) >= 2 and fallback[1] != cur:
                    active_desired_next.add(fallback[1])
                events.append(
                    DecisionEvent(
                        tick=state.tick,
                        category=EventCategory.YIELDING,
                        actors=[rid],
                        reason=(
                            f"[{tag}] {rid} hedef ({goal}) icin tam zaman-uzay yolu "
                            f"bulamadigindan guvenli yerel adim ({fallback[-1]}) uyguladi."
                        ),
                        metadata={"planner": tag, "goal": goal, "fallback_next": fallback[-1]},
                    )
                )

        # 4. Istasyon / gecit / koridor tikayan IDLE robotlari kenara cek
        idle_events = plan_idle_yields(
            state=state,
            goals=goals,
            paths=paths,
            hard_obstacles=hard_obstacles,
            active_desired_next=active_desired_next,
            planner_tag=tag,
        )
        events.extend(idle_events)

        # 5. Tek adim sifir carpisma son guvencesi
        full_priority = priority_order + [
            rid for rid in sorted(state.robots.keys()) if rid not in set(priority_order)
        ]
        safety_events = enforce_step_safety(
            state=state,
            goals=goals,
            paths=paths,
            hard_obstacles=hard_obstacles,
            priority_order=full_priority,
            planner_tag=tag,
        )
        events.extend(safety_events)

        self._last_reservation_table = res_table
        return paths, events
