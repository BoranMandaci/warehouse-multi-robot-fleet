from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Mapping, Optional

from src.core.interfaces import AssignmentTravelEstimate, BasePathPlanner, Paths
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
    can_robot_move_at_tick,
    compute_priority_key,
    enforce_step_safety,
    expand_kinematic_timeline,
    get_hard_obstacles,
    is_stationary_robot,
    load_mapf_yaml_section,
)
from src.mapf.ecbs import solve_ecbs_subset


@dataclass(frozen=True)
class DeadlockConfig:
    """Deadlock / Livelock tespit ve kurtarma yapilandirmasi (YAML destekli)."""
    livelock_threshold_ticks: int = 6
    local_ecbs_w: float = 1.3
    local_ecbs_time_limit_ms: float = 300.0
    local_ecbs_max_ct_nodes: int = 300
    local_ecbs_max_time_horizon: int = 40
    enable_sidestep: bool = True
    enable_local_ecbs: bool = True
    priority: PriorityConfig = field(default_factory=PriorityConfig)

    def __post_init__(self) -> None:
        if self.livelock_threshold_ticks < 2:
            raise ValueError(
                f"livelock_threshold_ticks en az 2 olmalidir: {self.livelock_threshold_ticks}"
            )
        if self.local_ecbs_w < 1.0 or not math.isfinite(self.local_ecbs_w):
            raise ValueError(f"local_ecbs_w >= 1.0 olmalidir: {self.local_ecbs_w}")
        if self.local_ecbs_time_limit_ms <= 0.0 or not math.isfinite(self.local_ecbs_time_limit_ms):
            raise ValueError(
                f"local_ecbs_time_limit_ms pozitif sonlu olmalidir: {self.local_ecbs_time_limit_ms}"
            )
        if self.local_ecbs_max_ct_nodes < 1:
            raise ValueError(
                f"local_ecbs_max_ct_nodes en az 1 olmalidir: {self.local_ecbs_max_ct_nodes}"
            )
        if self.local_ecbs_max_time_horizon < 2:
            raise ValueError(
                f"local_ecbs_max_time_horizon en az 2 olmalidir: {self.local_ecbs_max_time_horizon}"
            )

    @classmethod
    def from_dict(cls, data: Optional[Mapping[str, Any]]) -> DeadlockConfig:
        if not data:
            return cls()
        sec = data.get("deadlock", data)
        if not isinstance(sec, Mapping):
            sec = {}
        return cls(
            livelock_threshold_ticks=int(sec.get("livelock_threshold_ticks", 6)),
            local_ecbs_w=float(sec.get("local_ecbs_w", 1.3)),
            local_ecbs_time_limit_ms=float(sec.get("local_ecbs_time_limit_ms", 300.0)),
            local_ecbs_max_ct_nodes=int(sec.get("local_ecbs_max_ct_nodes", 300)),
            local_ecbs_max_time_horizon=int(sec.get("local_ecbs_max_time_horizon", 40)),
            enable_sidestep=bool(sec.get("enable_sidestep", True)),
            enable_local_ecbs=bool(sec.get("enable_local_ecbs", True)),
            priority=PriorityConfig.from_dict(
                sec.get("priority") or data.get("priority")
            ),
        )

    @classmethod
    def from_yaml(cls, config_path: str | Path) -> DeadlockConfig:
        return cls.from_dict(load_mapf_yaml_section(config_path))


@dataclass
class DeadlockDetectionResult:
    """Her adimda uretilen Bekleme Grafi, dongu (deadlock) ve livelock tespit sonucu."""
    wait_for_graph: dict[str, list[str]]
    wait_for_edges: list[tuple[str, str]]
    cycles: list[list[str]]
    livelocked_robots: list[str]

    @property
    def has_issue(self) -> bool:
        return bool(self.cycles or self.livelocked_robots)


def _desired_next_cell(
    state: SimulationState,
    rid: str,
    goal: Position,
    planned_paths: Mapping[str, list[Position]],
    distance_cache: DirectedDistanceCache,
    hard_obstacles: frozenset[Position],
) -> Optional[Position]:
    """Robotun su an hedefe ilerlemek icin girmek istedigi bir sonraki hucreyi belirler."""
    cur = state.robots[rid].position
    if cur == goal:
        return None

    path = planned_paths.get(rid)
    if path and path[0] == cur:
        for step in path[1:]:
            if step != cur and state.warehouse.is_valid_move(cur, step):
                return step

    h_map = distance_cache.distances_to(state, goal, hard_obstacles)
    best_nb: Optional[Position] = None
    best_d = math.inf
    for nb in sorted(state.warehouse.adjacency.get(cur, {}).keys()):
        if nb in hard_obstacles or state.warehouse.cells.get(nb) == CellType.OBSTACLE:
            continue
        d = h_map.get(nb, math.inf)
        if d < best_d:
            best_d = d
            best_nb = nb
    return best_nb


def build_wait_for_graph(
    state: SimulationState,
    goals: Mapping[str, Position],
    planned_paths: Mapping[str, list[Position]],
    distance_cache: DirectedDistanceCache,
    hard_obstacles: frozenset[Position],
) -> tuple[dict[str, list[str]], list[tuple[str, str]]]:
    """Robotlar arasi yonlu Bekleme Grafi (Wait-For Graph) olusturur.

    `u -> v` kenari, `u` robotunun ilerlemek istedigi hucrenin su an `v` robotu
    tarafindan isgal edildigini (veya karsilikli takas cakismasi olusturdugunu) gosterir.
    """
    pos_to_rids: dict[Position, list[str]] = {}
    for rid in sorted(state.robots.keys()):
        pos_to_rids.setdefault(state.robots[rid].position, []).append(rid)

    graph: dict[str, list[str]] = {}
    edges: list[tuple[str, str]] = []

    for rid in sorted(goals.keys()):
        if rid not in state.robots:
            continue
        robot = state.robots[rid]
        if is_stationary_robot(robot, goals):
            continue
        cur = robot.position
        goal = goals[rid]
        if cur == goal:
            continue

        desired = _desired_next_cell(
            state, rid, goal, planned_paths, distance_cache, hard_obstacles
        )
        if desired is None or desired == cur:
            continue

        # Planlanan adim yerinde bekliyorsa VEYA hedef hucrede baska robot oturuyorsa bagimlilik ekle
        path = planned_paths.get(rid, [cur])
        is_waiting = len(path) < 2 or path[1] == cur
        occupants = [o for o in pos_to_rids.get(desired, ()) if o != rid]
        if occupants and (is_waiting or any(
            planned_paths.get(o, [desired])[1 if len(planned_paths.get(o, [])) >= 2 else 0] in (desired, cur)
            for o in occupants
        )):
            blockers = sorted(set(occupants))
            graph[rid] = blockers
            for b in blockers:
                edges.append((rid, b))

    return graph, edges


def find_wait_for_cycles(wait_for_graph: Mapping[str, list[str]]) -> list[list[str]]:
    """Bekleme grafindaki tum benzersiz yonlu donguleri (deadlock) deterministik olarak bulur."""
    nodes = sorted(wait_for_graph.keys())
    found: set[tuple[str, ...]] = set()
    cycles: list[list[str]] = []

    for start in nodes:
        # Sadece start'tan buyuk-esit dugumlerle basit dongu ara (kanonik teklik)
        stack: list[tuple[str, list[str], set[str]]] = [(start, [start], {start})]
        while stack:
            cur, path, on_path = stack.pop()
            for nb in wait_for_graph.get(cur, ()):
                if nb == start and len(path) >= 2:
                    canon = tuple(path)
                    if canon not in found:
                        found.add(canon)
                        cycles.append(list(path))
                elif nb > start and nb not in on_path and len(path) < 12:
                    stack.append((nb, path + [nb], on_path | {nb}))

    cycles.sort(key=lambda c: (len(c), c))
    return cycles


def find_nearest_sidestep_path(
    state: SimulationState,
    start: Position,
    avoid_cells: set[Position],
    hard_obstacles: frozenset[Position],
    max_depth: int = 8,
) -> Optional[list[Position]]:
    """Dusuk oncelikli robotu en yakin gecis cebine (PASSING_BAY) veya kavsaga ceken kisa yol bulur."""
    queue: deque[tuple[Position, list[Position]]] = deque([(start, [start])])
    visited: set[Position] = {start}
    best_fallback: Optional[list[Position]] = None

    while queue:
        cur, path = queue.popleft()
        depth = len(path) - 1
        if depth > 0:
            ctype = state.warehouse.cells.get(cur)
            degree = len(
                [
                    nb
                    for nb in state.warehouse.adjacency.get(cur, {}).keys()
                    if nb not in hard_obstacles and state.warehouse.cells.get(nb) != CellType.OBSTACLE
                ]
            )
            if cur not in avoid_cells:
                if ctype == CellType.PASSING_BAY:
                    return path
                if degree >= 3 and ctype == CellType.AISLE:
                    return path
                if best_fallback is None:
                    best_fallback = path

        if depth >= max_depth:
            continue

        for nb in sorted(state.warehouse.adjacency.get(cur, {}).keys()):
            if nb in visited or nb in hard_obstacles:
                continue
            if state.warehouse.cells.get(nb) == CellType.OBSTACLE:
                continue
            # Ilk adimda karsi robotun ustune basma
            if depth == 0 and nb in avoid_cells:
                continue
            visited.add(nb)
            queue.append((nb, path + [nb]))

    return best_fallback


class DeadlockResolver:
    """Rol 2: Wait-For Graph tabanli Deadlock / Livelock tespit ve kurtarma yoneticisi.

    1. Her adimda Bekleme Grafi uzerinde dongu (DEADLOCK) ve ilerleyememe (LIVELOCK) arar.
    2. Kilitlenme tespit edildiginde izole lokal ECBS yeniden planlamasi veya
       dusuk oncelikli robotun en yakin gecis cebine/kavsaka cekilmesi (sidestep/yield)
       manevrasini uygular ve tum adimlari DecisionEvent olarak kaydeder.
    """

    def __init__(self, config: Optional[DeadlockConfig] = None) -> None:
        self.config = config or DeadlockConfig()
        self._distance_cache = DirectedDistanceCache()
        self._recent_positions: dict[str, deque[Position]] = {}
        self._last_orientations: dict[str, Direction] = {}
        self._stagnant_ticks: dict[str, int] = {}
        self._tracked_goals: dict[str, Position] = {}
        self._active_recovery_plans: dict[str, list[Position]] = {}
        self._recovery_goals: dict[str, Position] = {}
        self._last_detection: Optional[DeadlockDetectionResult] = None

    @property
    def last_detection(self) -> Optional[DeadlockDetectionResult]:
        return self._last_detection

    @staticmethod
    def _get_full_station_positions(
        state: SimulationState,
        goals: Mapping[str, Position],
    ) -> set[Position]:
        """Kapasitesi dolu veya sabit/sarjdaki robotlarla dolu istasyon konumlarini dondurur."""
        stationary_counts: dict[Position, int] = {}
        for r in state.robots.values():
            if is_stationary_robot(r, goals):
                stationary_counts[r.position] = stationary_counts.get(r.position, 0) + 1

        full_stations: set[Position] = set()
        for st in state.stations.values():
            if st.station_type not in (CellType.CHARGING_STATION, CellType.PICKING_STATION):
                continue
            cap = min(
                max(1, st.capacity),
                max(1, state.warehouse.cell_capacities.get(st.position, 1)),
            )
            if st.is_full or stationary_counts.get(st.position, 0) >= cap:
                full_stations.add(st.position)

        for pos, ctype in state.warehouse.cells.items():
            if ctype in (CellType.CHARGING_STATION, CellType.PICKING_STATION):
                cap = max(1, state.warehouse.cell_capacities.get(pos, 1))
                if stationary_counts.get(pos, 0) >= cap:
                    full_stations.add(pos)

        return full_stations

    @staticmethod
    def _is_waiting_in_station_queue(
        state: SimulationState,
        rid: str,
        goal: Position,
        goals: Mapping[str, Position],
        full_stations: set[Position],
        wfg: Optional[Mapping[str, list[str]]],
        cycle_members: set[str],
    ) -> bool:
        """Dolu bir sarj/toplama istasyonu onunde mesru kuyrukta bekleyen robotu tanir."""
        if goal not in full_stations or rid in cycle_members:
            return False

        robot = state.robots[rid]
        # 1) Dolu istasyonun hemen bitisiginde sira bekliyor
        if goal in state.warehouse.adjacency.get(robot.position, {}):
            return True

        # 2) Ayni dolu istasyonu bekleyen bir kuyruk zincirinin arkasinda bekliyor (dongusuz)
        if wfg:
            stack = list(wfg.get(rid, ()))
            visited: set[str] = {rid}
            while stack:
                blocker_id = stack.pop()
                if blocker_id in visited or blocker_id not in state.robots:
                    continue
                visited.add(blocker_id)
                blocker = state.robots[blocker_id]
                if blocker.position == goal and is_stationary_robot(blocker, goals):
                    return True
                if goals.get(blocker_id) == goal and blocker_id not in cycle_members:
                    if goal in state.warehouse.adjacency.get(blocker.position, {}):
                        return True
                    stack.extend(wfg.get(blocker_id, ()))

        return False

    def _update_livelock_tracking(
        self,
        state: SimulationState,
        goals: Mapping[str, Position],
        hard_obstacles: frozenset[Position],
        wfg: Optional[Mapping[str, list[str]]] = None,
        cycles: Optional[list[list[str]]] = None,
    ) -> list[str]:
        threshold = self.config.livelock_threshold_ticks
        hist_maxlen = max(threshold, 6)
        w2 = max(threshold, 4)
        w3 = max(threshold, 6)
        full_stations = self._get_full_station_positions(state, goals)
        cycle_members: set[str] = {
            member for cyc in (cycles or ()) for member in cyc
        }
        livelocked: list[str] = []

        for rid in sorted(state.robots.keys()):
            robot = state.robots[rid]
            goal = goals.get(rid)
            if (
                goal is None
                or is_stationary_robot(robot, goals)
                or robot.position == goal
                or self._is_waiting_in_station_queue(
                    state, rid, goal, goals, full_stations, wfg, cycle_members
                )
            ):
                self._stagnant_ticks[rid] = 0
                self._recent_positions.pop(rid, None)
                self._last_orientations.pop(rid, None)
                self._tracked_goals.pop(rid, None)
                continue

            prev_goal = self._tracked_goals.get(rid)
            if prev_goal != goal:
                self._tracked_goals[rid] = goal
                self._stagnant_ticks[rid] = 0
                self._recent_positions[rid] = deque([robot.position], maxlen=hist_maxlen)
                self._last_orientations[rid] = robot.orientation
                continue

            hist = self._recent_positions.setdefault(rid, deque(maxlen=hist_maxlen))
            prev_pos = hist[-1] if hist else None
            prev_ori = self._last_orientations.get(rid)
            hist.append(robot.position)
            self._last_orientations[rid] = robot.orientation

            # Motor donusu yapan veya degraded hiz boleni nedeniyle onceki tick'te bekleyen robot
            # kinematik ilerleme/ritim icindedir; sahte duraganlik sayma
            actively_turning = (
                state.enable_turn_penalty
                and prev_pos == robot.position
                and prev_ori is not None
                and prev_ori != robot.orientation
            )
            degraded_pause = (
                robot.is_degraded
                and prev_pos == robot.position
                and not can_robot_move_at_tick(robot, max(0, state.tick - 1))
            )

            # 1) Ayni hucrede sabit kalma sayaci
            if prev_pos == robot.position:
                if not actively_turning and not degraded_pause:
                    self._stagnant_ticks[rid] = self._stagnant_ticks.get(rid, 0) + 1
            else:
                self._stagnant_ticks[rid] = 0

            # 2) 2-hucreli salinim (w2 = max(threshold, 4) tick icinde, en az A->B->A->B gecisi)
            oscillating = False
            if len(hist) >= w2:
                tail2 = list(hist)[-w2:]
                uniq2 = set(tail2)
                if len(uniq2) == 2 and set(tail2[-2:]) <= set(tail2[:-2]):
                    comp2 = [p for i, p in enumerate(tail2) if i == 0 or p != tail2[i - 1]]
                    if len(comp2) >= 4:
                        oscillating = True

            # 3) 3-hucreli dongu tespiti (w3 = max(threshold, 6) tick icinde, en az A->B->C->A->B)
            if not oscillating and len(hist) >= w3:
                tail3 = list(hist)[-w3:]
                uniq3 = set(tail3)
                if len(uniq3) == 3 and set(tail3[-3:]) <= set(tail3[:-3]):
                    comp3 = [p for i, p in enumerate(tail3) if i == 0 or p != tail3[i - 1]]
                    if len(comp3) >= 5:
                        oscillating = True

            if self._stagnant_ticks[rid] >= threshold or oscillating:
                # Ulasilabilir hedefi varken ilerleyemeyen robotu LIVELOCK isaretle
                dist = self._distance_cache.distance(state, robot.position, goal, hard_obstacles)
                if math.isfinite(dist):
                    livelocked.append(rid)

        return livelocked

    def _apply_ongoing_recovery_plans(
        self,
        state: SimulationState,
        goals: Mapping[str, Position],
        paths: dict[str, list[Position]],
        hard_obstacles: frozenset[Position],
    ) -> bool:
        """Devam eden cok adimli kurtarma (ECBS / sidestep) rotalarini hizaliysa surdurur."""
        expired: list[str] = []
        applied = False
        for rid, rec_path in list(self._active_recovery_plans.items()):
            robot = state.robots.get(rid)
            goal = goals.get(rid)
            if (
                robot is None
                or goal is None
                or is_stationary_robot(robot, goals)
                or self._recovery_goals.get(rid) != goal
            ):
                expired.append(rid)
                continue

            # Robot kurtarma rotasinda 1 adim ilerlediyse veya hala basindaysa hizala
            if len(rec_path) >= 2 and rec_path[1] == robot.position:
                rec_path = rec_path[1:]
                self._active_recovery_plans[rid] = rec_path
            elif not rec_path or rec_path[0] != robot.position:
                expired.append(rid)
                continue

            if len(rec_path) < 2 or any(p in hard_obstacles for p in rec_path[1:]):
                expired.append(rid)
                continue

            paths[rid] = list(rec_path)
            applied = True

        for rid in expired:
            self._active_recovery_plans.pop(rid, None)
            self._recovery_goals.pop(rid, None)
        return applied

    def detect_and_recover(
        self,
        state: SimulationState,
        goals: Mapping[str, Position],
        paths: dict[str, list[Position]],
    ) -> tuple[DeadlockDetectionResult, list[DecisionEvent]]:
        """Bekleme Grafi + Livelock taramasi yapar ve gerekirse kurtarma manevrasi uygular."""
        events: list[DecisionEvent] = []
        hard_obstacles = get_hard_obstacles(state)

        # 1. Onceki adimdan devam eden aktif kurtarma rotalarini uygula
        recovery_applied = self._apply_ongoing_recovery_plans(
            state, goals, paths, hard_obstacles
        )

        # 2. Bekleme Grafi ve Livelock tespiti
        wfg, wf_edges = build_wait_for_graph(
            state, goals, paths, self._distance_cache, hard_obstacles
        )
        cycles = find_wait_for_cycles(wfg)
        livelocked = self._update_livelock_tracking(
            state, goals, hard_obstacles, wfg=wfg, cycles=cycles
        )

        detection = DeadlockDetectionResult(
            wait_for_graph=wfg,
            wait_for_edges=wf_edges,
            cycles=cycles,
            livelocked_robots=livelocked,
        )
        self._last_detection = detection

        if not detection.has_issue:
            if recovery_applied:
                events.extend(
                    enforce_step_safety(
                        state=state,
                        goals=goals,
                        paths=paths,
                        hard_obstacles=hard_obstacles,
                        planner_tag="DeadlockRecovery",
                    )
                )
            return detection, events

        # 3. Kilitlenen alt gruplari topla ve DEADLOCK/LIVELOCK DecisionEvent uret
        clusters: list[tuple[str, list[str]]] = []
        covered: set[str] = set()

        for cycle in cycles:
            clusters.append(("DEADLOCK", list(cycle)))
            covered.update(cycle)
            events.append(
                DecisionEvent(
                    tick=state.tick,
                    category=EventCategory.DEADLOCK,
                    actors=list(cycle),
                    reason=(
                        f"[Deadlock] Bekleme Grafi dongusu tespit edildi: "
                        f"{' -> '.join(cycle + [cycle[0]])}."
                    ),
                    metadata={
                        "kind": "DEADLOCK",
                        "cycle": list(cycle),
                        "wait_for_edges": [list(e) for e in wf_edges],
                    },
                )
            )

        remaining_live = [r for r in livelocked if r not in covered]
        if remaining_live:
            group: set[str] = set(remaining_live)
            # Livelock robotlarini tıkayan aktif komsulari da alt gruba kat
            for rid in remaining_live:
                for b in wfg.get(rid, ()):
                    if b in goals and not is_stationary_robot(state.robots[b], goals):
                        group.add(b)
            sorted_group = sorted(group)
            clusters.append(("LIVELOCK", sorted_group))
            events.append(
                DecisionEvent(
                    tick=state.tick,
                    category=EventCategory.DEADLOCK,
                    actors=sorted_group,
                    reason=(
                        f"[Livelock] {', '.join(remaining_live)} robotlari "
                        f"{self.config.livelock_threshold_ticks} adim boyunca ilerleyemedi."
                    ),
                    metadata={
                        "kind": "LIVELOCK",
                        "livelocked_robots": list(remaining_live),
                        "subgroup": sorted_group,
                        "wait_for_edges": [list(e) for e in wf_edges],
                    },
                )
            )

        # 4. Her kilitli alt grup icin izole lokal ECBS veya sidestep/yield kurtarmasi uygula
        for kind, subgroup in clusters:
            recovered = False

            # A) Izole Lokal ECBS Yeniden Planlamasi
            if self.config.enable_local_ecbs and len(subgroup) >= 2:
                sub_goals: dict[str, Position] = {}
                used_goals: set[Position] = set()
                for rid in subgroup:
                    g = goals.get(rid)
                    if g is not None and g not in used_goals and not is_stationary_robot(state.robots[rid], goals):
                        sub_goals[rid] = g
                        used_goals.add(g)

                if len(sub_goals) >= 2:
                    # Alt grup disindaki robotlari mevcut konumlarinda sabit rezerve et
                    ext_res = ReservationTable(
                        cell_capacities=state.warehouse.cell_capacities,
                        hard_obstacles=hard_obstacles,
                    )
                    for other_rid, other_robot in state.robots.items():
                        if other_rid in sub_goals:
                            continue
                        other_p = paths.get(other_rid, [other_robot.position])
                        is_wait_only = len(other_p) < 2 or all(
                            p == other_robot.position for p in other_p
                        )
                        if is_stationary_robot(other_robot, goals) or is_wait_only:
                            ext_res.reserve_stationary(other_rid, other_robot.position, start_t=0)
                        else:
                            ext_res.reserve_path(
                                other_rid,
                                expand_kinematic_timeline(state, other_robot, other_p),
                                hold_at_end=False,
                                start_t=0,
                            )

                    sol, stats = solve_ecbs_subset(
                        state=state,
                        agent_goals=sub_goals,
                        stationary_res=ext_res,
                        distance_cache=self._distance_cache,
                        hard_obstacles=hard_obstacles,
                        suboptimality_w=self.config.local_ecbs_w,
                        max_ct_nodes=self.config.local_ecbs_max_ct_nodes,
                        time_limit_ms=self.config.local_ecbs_time_limit_ms,
                        max_time_horizon=self.config.local_ecbs_max_time_horizon,
                    )
                    if sol is not None and any(
                        len(p) >= 2 and p[1] != state.robots[r].position
                        for r, p in sol.items()
                    ):
                        for r, p in sol.items():
                            paths[r] = p
                            self._active_recovery_plans[r] = list(p)
                            self._recovery_goals[r] = sub_goals[r]
                            self._stagnant_ticks[r] = 0
                            self._recent_positions.pop(r, None)
                        recovered = True
                        events.append(
                            DecisionEvent(
                                tick=state.tick,
                                category=EventCategory.YIELDING,
                                actors=sorted(sub_goals.keys()),
                                reason=(
                                    f"[DeadlockRecovery] {kind} alt grubu ({', '.join(sorted(sub_goals.keys()))}) "
                                    f"izole lokal ECBS(w={self.config.local_ecbs_w}) ile cozuldu "
                                    f"(CT={stats.ct_nodes_expanded})."
                                ),
                                metadata={
                                    "recovery": "local_ecbs",
                                    "kind": kind,
                                    "subgroup": sorted(sub_goals.keys()),
                                    "ct_nodes_expanded": stats.ct_nodes_expanded,
                                },
                            )
                        )

            # B) Dusuk oncelikli robotu en yakin gecis cebine / kavsaga cekme (sidestep/yield)
            if not recovered and self.config.enable_sidestep:
                movable = [
                    rid
                    for rid in subgroup
                    if rid in state.robots
                    and rid in goals
                    and not is_stationary_robot(state.robots[rid], goals)
                ]
                if movable:
                    # En dusuk oncelikli (en buyuk priority key) robotu sec
                    movable.sort(
                        key=lambda r: compute_priority_key(
                            state, state.robots[r], goals[r], config=self.config.priority
                        ),
                        reverse=True,
                    )
                    yield_rid = movable[0]
                    other_positions = {
                        state.robots[o].position
                        for o in state.robots
                        if o != yield_rid
                    }
                    sidestep = find_nearest_sidestep_path(
                        state=state,
                        start=state.robots[yield_rid].position,
                        avoid_cells=other_positions,
                        hard_obstacles=hard_obstacles,
                    )
                    if sidestep is not None and len(sidestep) >= 2:
                        paths[yield_rid] = sidestep
                        self._active_recovery_plans[yield_rid] = list(sidestep)
                        self._recovery_goals[yield_rid] = goals[yield_rid]
                        self._stagnant_ticks[yield_rid] = 0
                        self._recent_positions.pop(yield_rid, None)
                        recovered = True
                        events.append(
                            DecisionEvent(
                                tick=state.tick,
                                category=EventCategory.YIELDING,
                                actors=[yield_rid] + [r for r in subgroup if r != yield_rid],
                                reason=(
                                    f"[DeadlockRecovery] {yield_rid}, {kind} kurtarmasi icin "
                                    f"en yakin gecis cebi/kavsaka ({sidestep[-1]}) cekildi."
                                ),
                                metadata={
                                    "recovery": "sidestep",
                                    "kind": kind,
                                    "yielding_robot": yield_rid,
                                    "target_cell": sidestep[-1],
                                    "sidestep_path": list(sidestep),
                                },
                            )
                        )

        # 5. Kurtarma sonrasi tek adim sifir carpisma guvencesi
        events.extend(
            enforce_step_safety(
                state=state,
                goals=goals,
                paths=paths,
                hard_obstacles=hard_obstacles,
                planner_tag="DeadlockRecovery",
            )
        )
        return detection, events


class DeadlockGuardedPlanner(BasePathPlanner):
    """Herhangi bir MAPF planlayiciyi Wait-For Graph Deadlock/Livelock kurtarmasiyla sarar."""

    def __init__(
        self,
        inner_planner: BasePathPlanner,
        config: Optional[DeadlockConfig] = None,
    ) -> None:
        self.inner_planner = inner_planner
        self.resolver = DeadlockResolver(config=config)

    @property
    def last_detection(self) -> Optional[DeadlockDetectionResult]:
        return self.resolver.last_detection

    def estimate_ticks(
        self,
        state: SimulationState,
        robot: RobotState,
        order: Order,
        tentative: Mapping[str, str],
    ) -> float:
        inner_est = getattr(self.inner_planner, "estimate_ticks", None)
        if callable(inner_est):
            return float(inner_est(state, robot, order, tentative))
        return math.inf

    def estimate_assignment(
        self, state: SimulationState, robot: RobotState, order: Order, tentative: Mapping[str, str]
    ) -> AssignmentTravelEstimate:
        estimate = getattr(self.inner_planner, "estimate_assignment", None)
        if callable(estimate):
            return estimate(state, robot, order, tentative)
        ticks = self.estimate_ticks(state, robot, order, tentative)
        return AssignmentTravelEstimate(ticks, ticks)

    def plan_paths(
        self,
        state: SimulationState,
        goals: dict[str, Position],
        reservations: Optional[dict[Any, Any]] = None,
    ) -> tuple[Paths, list[DecisionEvent]]:
        paths, events = self.inner_planner.plan_paths(
            state, goals, reservations=reservations
        )
        _, recovery_events = self.resolver.detect_and_recover(state, goals, paths)
        events.extend(recovery_events)
        return paths, events
