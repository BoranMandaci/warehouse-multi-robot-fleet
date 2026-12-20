from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Mapping, Optional

from src.core.interfaces import BasePathPlanner, Paths
from src.core.models import (
    CellType,
    DecisionEvent,
    EventCategory,
    Order,
    Position,
    RobotState,
    RobotStatus,
    SimulationState,
)
from src.mapf.common import (
    DirectedDistanceCache,
    PriorityConfig,
    ReservationTable,
    can_robot_move_at_tick,
    compute_priority_key,
    direction_between,
    enforce_step_safety,
    get_hard_obstacles,
    get_station_cells,
    get_station_throat_cells,
    is_stationary_robot,
    load_mapf_yaml_section,
    turn_steps_between,
)


@dataclass(frozen=True)
class PIBTConfig:
    """PIBT (Priority Inheritance with Backtracking) yapilandirmasi (YAML destekli)."""
    max_backtrack_depth: int = 64
    priority_increment: float = 1.0
    priority: PriorityConfig = field(default_factory=PriorityConfig)

    def __post_init__(self) -> None:
        if self.max_backtrack_depth < 1:
            raise ValueError(
                f"max_backtrack_depth en az 1 olmalidir: {self.max_backtrack_depth}"
            )
        if self.priority_increment < 0.0 or not math.isfinite(self.priority_increment):
            raise ValueError(
                f"priority_increment negatif olmayan sonlu sayi olmalidir: {self.priority_increment}"
            )

    @classmethod
    def from_dict(cls, data: Optional[Mapping[str, Any]]) -> PIBTConfig:
        if not data:
            return cls()
        sec = data.get("pibt", data)
        if not isinstance(sec, Mapping):
            sec = {}
        return cls(
            max_backtrack_depth=int(sec.get("max_backtrack_depth", 64)),
            priority_increment=float(sec.get("priority_increment", 1.0)),
            priority=PriorityConfig.from_dict(
                sec.get("priority") or data.get("priority")
            ),
        )

    @classmethod
    def from_yaml(cls, config_path: str | Path) -> PIBTConfig:
        return cls.from_dict(load_mapf_yaml_section(config_path))


class PIBTPlanner(BasePathPlanner):
    """Rol 2 / Madde 7: PIBT — Priority Inheritance with Backtracking.

    Merkezi agir arama agaci kurmadan yalnizca komsu dugumler ve ozyinelemeli
    oncelik mirasi + geri izleme ile calisan yerel/yari-dagitik yuksek olcekli
    (50-75+ robot) MAPD cozucusu.
    """

    def __init__(self, config: Optional[PIBTConfig] = None) -> None:
        self.config = config or PIBTConfig()
        self._distance_cache = DirectedDistanceCache(max_entries=1024)
        self._priority_age: dict[str, float] = {}
        self._last_inheritance_count: int = 0

    @property
    def last_inheritance_count(self) -> int:
        return self._last_inheritance_count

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

    def plan_paths(
        self,
        state: SimulationState,
        goals: dict[str, Position],
        reservations: Optional[dict[Any, Any]] = None,
    ) -> tuple[Paths, list[DecisionEvent]]:
        events: list[DecisionEvent] = []
        hard_obstacles = get_hard_obstacles(state)
        station_cells = get_station_cells(state)
        throat_cells = get_station_throat_cells(state)
        goal_positions = set(goals.values())
        caps = state.warehouse.cell_capacities

        # 1. Dinamik oncelik yaslandirmasi (hedefe varmayanlarin onceligi her adimda artar)
        for rid, robot in state.robots.items():
            goal = goals.get(rid)
            if goal is not None and robot.position != goal and not is_stationary_robot(robot, goals):
                self._priority_age[rid] = (
                    self._priority_age.get(rid, 0.0) + self.config.priority_increment
                )
            else:
                self._priority_age[rid] = 0.0

        occupied_now: dict[Position, list[str]] = {}
        for rid in sorted(state.robots.keys()):
            occupied_now.setdefault(state.robots[rid].position, []).append(rid)

        assigned_next: dict[str, Position] = {}
        reserved_next: dict[Position, list[str]] = {}
        turn_intent: dict[str, Position] = {}

        # Disaridan t=0/1 dugum ve kenar rezervasyonlari verildiyse yukle
        ext_res: Optional[ReservationTable] = None
        if reservations is not None:
            ext_res = ReservationTable(
                cell_capacities=state.warehouse.cell_capacities,
                hard_obstacles=hard_obstacles,
            )
            ext_res.load_external_reservations(reservations)

        def _ext_occupants_at_t1(pos: Position, ignore_rid: str) -> int:
            if ext_res is None:
                return 0
            in_reserved = set(reserved_next.get(pos, ()))
            in_reserved.add(ignore_rid)
            ext_rids: set[str] = set()
            for er in ext_res.vertex.get((pos, 1), ()):
                if er not in in_reserved:
                    ext_rids.add(er)
            for t_start, er in ext_res.permanent.get(pos, ()):
                if 1 >= t_start and er not in in_reserved:
                    ext_rids.add(er)
            return len(ext_rids)

        # 2. Sabit (BROKEN, CHARGING, islemdeki, hedefteki veya degraded bekleme tick'indeki) robotlari kilitle
        for rid in sorted(state.robots.keys()):
            robot = state.robots[rid]
            if is_stationary_robot(robot, goals) or not can_robot_move_at_tick(robot, state.tick):
                cur = robot.position
                assigned_next[rid] = cur
                reserved_next.setdefault(cur, []).append(rid)

        # 3. Aktif robotlari dinamik oncelik + yaslandirma sirasina gore diz
        active_rids: list[str] = []
        idle_rids: list[str] = []
        for rid in sorted(state.robots.keys()):
            if rid in assigned_next:
                continue
            if rid in goals:
                active_rids.append(rid)
            else:
                idle_rids.append(rid)

        def _pibt_order_key(rid: str) -> tuple[int, float, float, str]:
            robot = state.robots[rid]
            goal = goals[rid]
            h0 = self._distance_cache.distance(state, robot.position, goal, hard_obstacles)
            base_key = compute_priority_key(
                state, robot, goal, config=self.config.priority,
                heuristic_dist=h0 if math.isfinite(h0) else 1e6,
            )
            # Grup 0 (kritik batarya) her zaman en ustte; digerlerinde yaslanma + slack birlesir
            effective_score = base_key[1] - self._priority_age.get(rid, 0.0)
            return (base_key[0], effective_score, base_key[2], rid)

        active_rids.sort(key=_pibt_order_key)

        # Her aktif robotun hedef mesafe haritasini hazirla
        h_maps: dict[str, dict[Position, float]] = {}
        for rid in active_rids:
            h_maps[rid] = self._distance_cache.distances_to(state, goals[rid], hard_obstacles)

        inheritance_count = 0
        assignment_trail: list[tuple[str, Position]] = []

        def _rollback_to(
            trail_checkpoint: int,
            event_checkpoint: int,
            inheritance_checkpoint: int,
        ) -> None:
            nonlocal inheritance_count
            while len(assignment_trail) > trail_checkpoint:
                r_prev, pos_prev = assignment_trail.pop()
                if assigned_next.get(r_prev) == pos_prev:
                    del assigned_next[r_prev]
                turn_intent.pop(r_prev, None)
                if r_prev in reserved_next.get(pos_prev, ()):
                    reserved_next[pos_prev].remove(r_prev)
            if len(events) > event_checkpoint:
                del events[event_checkpoint:]
            inheritance_count = inheritance_checkpoint

        def _candidate_cells(rid: str, pushed: bool) -> list[Position]:
            robot = state.robots[rid]
            cur = robot.position
            walkable_nbs = [
                nb
                for nb in sorted(state.warehouse.adjacency.get(cur, {}).keys())
                if nb not in hard_obstacles
                and state.warehouse.cells.get(nb) != CellType.OBSTACLE
            ]
            cands = walkable_nbs + [cur]

            if rid in goals:
                h_map = h_maps.get(rid)
                if h_map is None:
                    h_map = self._distance_cache.distances_to(state, goals[rid], hard_obstacles)
                    h_maps[rid] = h_map
                def _active_cand_key(pos: Position) -> tuple[float, int, int, int, Position]:
                    t_pen = 0
                    if state.enable_turn_penalty and pos != cur:
                        rd = direction_between(cur, pos)
                        if rd is not None:
                            t_pen = turn_steps_between(robot.orientation, rd)
                    return (
                        h_map.get(pos, math.inf),
                        t_pen,
                        1 if (pos != cur and pos in occupied_now) else 0,
                        1 if pos == cur else 0,
                        pos,
                    )

                cands.sort(key=_active_cand_key)
                return cands

            # IDLE robot aday siralamasi
            must_vacate = pushed or (
                robot.status == RobotStatus.IDLE
                and (cur in station_cells or cur in throat_cells or cur in goal_positions)
            )
            if not must_vacate:
                # Rahatsiz edilmeyen bosta robot yerinde kalmayi tercih eder
                return [cur] + walkable_nbs

            cands.sort(
                key=lambda pos: (
                    1 if pos == cur else 0,
                    1 if pos in station_cells else 0,
                    1 if pos in goal_positions else 0,
                    1 if pos in throat_cells else 0,
                    1 if state.warehouse.cells.get(pos) == CellType.RACK else 0,
                    0 if state.warehouse.cells.get(pos) == CellType.PASSING_BAY else 1,
                    1 if (pos != cur and pos in occupied_now) else 0,
                    pos,
                )
            )
            return cands

        def _pibt_recursive(
            rid: str,
            forbidden_pos: Optional[Position],
            parent_rid: Optional[str],
            depth: int,
        ) -> bool:
            nonlocal inheritance_count
            cur = state.robots[rid].position
            pushed = parent_rid is not None
            candidates = _candidate_cells(rid, pushed=pushed)

            robot = state.robots[rid]
            for v in candidates:
                if forbidden_pos is not None and v == forbidden_pos:
                    continue

                # Motor donus cezasi aktifse ve hedef yon mevcut yonden farkliysa
                # robot bu tick'te fiziksel olarak cur'da kalip yalnizca doner
                req_dir = (
                    direction_between(cur, v)
                    if (state.enable_turn_penalty and v != cur)
                    else None
                )
                needs_turn = req_dir is not None and robot.orientation != req_dir
                if needs_turn:
                    if pushed:
                        # Itilen robot donus gerektiriyorsa bu tick'te cur'u bosaltamaz
                        continue
                    cur_cap = caps.get(cur, 1)
                    if len(reserved_next.get(cur, ())) + _ext_occupants_at_t1(cur, rid) >= cur_cap:
                        continue
                    assigned_next[rid] = cur
                    reserved_next.setdefault(cur, []).append(rid)
                    turn_intent[rid] = v
                    assignment_trail.append((rid, cur))
                    return True

                cap = caps.get(v, 1)
                if len(reserved_next.get(v, ())) + _ext_occupants_at_t1(v, rid) >= cap:
                    continue

                # Harici kenar rezervasyonu (swap) kontrolu
                if v != cur and ext_res is not None and not ext_res.is_edge_free(cur, v, 0, ignore_robot=rid):
                    continue

                # Kenar takasi kontrolu: v'deki atanmis bir robot cur'a gidiyorsa yasak
                if v != cur:
                    swap_conflict = any(
                        assigned_next.get(other) == cur
                        for other in occupied_now.get(v, ())
                        if other != rid
                    )
                    if swap_conflict:
                        continue

                # Gecici rezervasyon yap (tam rollback icin checkpoint al)
                trail_cp = len(assignment_trail)
                event_cp = len(events)
                inheritance_cp = inheritance_count
                assigned_next[rid] = v
                reserved_next.setdefault(v, []).append(rid)
                assignment_trail.append((rid, v))

                # v hucresinde su an oturan ve henuz atanmamis baska robot(lar) varsa it (priority inheritance)
                blockers = [
                    other
                    for other in occupied_now.get(v, ())
                    if other != rid and other not in assigned_next
                ]
                if v != cur and blockers and (len(reserved_next[v]) + _ext_occupants_at_t1(v, rid) + len(blockers) > cap):
                    if depth >= self.config.max_backtrack_depth:
                        _rollback_to(trail_cp, event_cp, inheritance_cp)
                        continue

                    all_vacated = True
                    pushed_children: list[str] = []
                    for blocker in blockers:
                        ok = _pibt_recursive(
                            blocker,
                            forbidden_pos=cur,
                            parent_rid=rid,
                            depth=depth + 1,
                        )
                        if not ok:
                            all_vacated = False
                            break
                        pushed_children.append(blocker)

                    if not all_vacated:
                        # Basarisiz itme -> bu dalda yapilan tum alt-zincir atamalarini, olaylarini ve sayacini geri al
                        _rollback_to(trail_cp, event_cp, inheritance_cp)
                        continue

                    inheritance_count += len(pushed_children)
                    for ch in pushed_children:
                        events.append(
                            DecisionEvent(
                                tick=state.tick,
                                category=EventCategory.YIELDING,
                                actors=[ch, rid],
                                reason=(
                                    f"[PIBT] {ch}, {rid} oncelik mirasiyla {v} hucresinden "
                                    f"{assigned_next[ch]} hucresine cekildi."
                                ),
                                metadata={
                                    "planner": "PIBT",
                                    "yielding_robot": ch,
                                    "priority_donor": rid,
                                    "from": v,
                                    "to": assigned_next[ch],
                                },
                            )
                        )

                return True

            # Hicbir aday calismadi:
            # Eger itilen alt-ajan ise False dondur ki ust-ajan backtrack etsin!
            if pushed:
                return False

            # Ust duzey ajan ise yerinde bekleme guvencesi
            assigned_next[rid] = cur
            reserved_next.setdefault(cur, []).append(rid)
            return False

        # 4. Tum aktif robotlari oncelik sirasiyla PIBT'ten gecir
        for rid in active_rids:
            if rid not in assigned_next:
                _pibt_recursive(rid, forbidden_pos=None, parent_rid=None, depth=0)

        # 5. Kalan (henuz itilmemis) IDLE robotlari isle (istasyon/kapi bosaltma dahil)
        for rid in idle_rids:
            if rid not in assigned_next:
                _pibt_recursive(rid, forbidden_pos=None, parent_rid=None, depth=0)

        self._last_inheritance_count = inheritance_count

        # 6. Paths sozlugunu olustur (donus niyeti varsa [cur, turn_target], aktif bekleyenler icin [cur, cur])
        paths: Paths = {}
        for rid, robot in state.robots.items():
            cur = robot.position
            nxt = assigned_next.get(rid, cur)
            if nxt != cur:
                paths[rid] = [cur, nxt]
            elif rid in turn_intent:
                paths[rid] = [cur, turn_intent[rid]]
            elif rid in goals and goals[rid] != cur and not is_stationary_robot(robot, goals):
                paths[rid] = [cur, cur]
            else:
                paths[rid] = [cur]

        # 7. Son guvenlik bariyeri (sifir carpisma / degismez tutarliligi)
        full_priority = active_rids + idle_rids + [
            rid for rid in sorted(state.robots.keys()) if rid not in set(active_rids) and rid not in set(idle_rids)
        ]
        events.extend(
            enforce_step_safety(
                state=state,
                goals=goals,
                paths=paths,
                hard_obstacles=hard_obstacles,
                priority_order=full_priority,
                planner_tag="PIBT",
                external_reservations=ext_res,
            )
        )
        return paths, events
