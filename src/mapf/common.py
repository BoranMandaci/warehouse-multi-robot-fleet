from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from heapq import heappop, heappush
import math
from pathlib import Path
from typing import Any, Mapping, Optional
import weakref
import yaml

from src.core.models import (
    CellType,
    DecisionEvent,
    Direction,
    EventCategory,
    Order,
    Position,
    RobotState,
    RobotStatus,
    SimulationState,
)


def manhattan(a: Position, b: Position) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def direction_between(u: Position, v: Position) -> Optional[Direction]:
    """Komsu iki hucre arasindaki hareket yonunu dondurur (engine.py ile birebir ayni)."""
    dx, dy = v[0] - u[0], v[1] - u[1]
    if (dx, dy) == (0, -1):
        return Direction.NORTH
    if (dx, dy) == (1, 0):
        return Direction.EAST
    if (dx, dy) == (0, 1):
        return Direction.SOUTH
    if (dx, dy) == (-1, 0):
        return Direction.WEST
    return None


def step_turn_towards(current: Direction, target: Direction) -> Direction:
    """Hedef yone dogru 90 derecelik tek donus adimi (engine.py ile birebir ayni)."""
    diff = (target.value - current.value) % 4
    if diff == 0:
        return current
    if diff in (1, 2):
        return Direction((current.value + 1) % 4)
    return Direction((current.value - 1) % 4)


def turn_steps_between(current: Direction, target: Direction) -> int:
    """Iki yon arasindaki minimum 90 derecelik donus sayisi (0, 1 veya 2)."""
    diff = (target.value - current.value) % 4
    return 2 if diff == 2 else (0 if diff == 0 else 1)


def is_robot_kinematics_active(
    state: SimulationState,
    robot: Optional[RobotState],
) -> bool:
    """Robot icin donus cezasi veya degraded hiz boleni aktif mi?"""
    if robot is None:
        return False
    return bool(
        state.enable_turn_penalty
        or (robot.is_degraded and max(1, robot.speed_divisor) > 1)
    )


def can_robot_move_at_tick(robot: RobotState, engine_tick: int) -> bool:
    """Robotun verilen motor tick'inde fiziksel olarak hareket/donus yapabilme durumu."""
    if not robot.is_degraded:
        return True
    return (engine_tick % max(1, robot.speed_divisor)) == 0


def kinematic_step_transition(
    state: SimulationState,
    robot: RobotState,
    cur: Position,
    nxt: Position,
    t: int,
    ori: Direction,
) -> tuple[int, Direction]:
    """(cur, t, ori) -> nxt gecisinin motor kinematigine gore (varis_t, yeni_ori) sonucu."""
    if nxt == cur:
        return t + 1, ori

    req_dir = direction_between(cur, nxt)
    cur_t = t
    cur_ori = ori
    speed_div = max(1, robot.speed_divisor) if robot.is_degraded else 1
    turn_pen = state.enable_turn_penalty

    while True:
        engine_tick = state.tick + cur_t
        if speed_div > 1 and (engine_tick % speed_div) != 0:
            cur_t += 1
            continue
        if turn_pen and req_dir is not None and cur_ori != req_dir:
            cur_ori = step_turn_towards(cur_ori, req_dir)
            cur_t += 1
            continue
        final_ori = req_dir if req_dir is not None else cur_ori
        return cur_t + 1, final_ori


def simulate_kinematic_trace(
    state: SimulationState,
    robot: RobotState,
    spatial_path: list[Position],
    max_ticks: Optional[int] = None,
) -> list[tuple[Position, Direction, int]]:
    """engine.py'nin spatial_path'i tick-tick nasil yurutucegini simule eder.

    Her t anindaki (pos, ori, spatial_idx) uclusunu dondurur.
    """
    if not spatial_path:
        return [(robot.position, robot.orientation, 0)]

    trace: list[tuple[Position, Direction, int]] = [(spatial_path[0], robot.orientation, 0)]
    if len(spatial_path) == 1:
        if max_ticks is not None:
            for _ in range(max_ticks):
                trace.append((spatial_path[0], robot.orientation, 0))
        return trace

    idx = 0
    ori = robot.orientation
    t = 0
    speed_div = max(1, robot.speed_divisor) if robot.is_degraded else 1
    turn_pen = state.enable_turn_penalty
    hard_cap = (
        max_ticks
        if max_ticks is not None
        else len(spatial_path) * (speed_div * 3 + 1) + 4
    )

    while t < hard_cap:
        if idx + 1 >= len(spatial_path):
            if max_ticks is None:
                break
            trace.append((spatial_path[-1], ori, idx))
            t += 1
            continue

        cur = spatial_path[idx]
        nxt = spatial_path[idx + 1]
        engine_tick = state.tick + t
        if nxt == cur:
            idx += 1
        elif speed_div > 1 and (engine_tick % speed_div) != 0:
            pass
        else:
            req_dir = direction_between(cur, nxt)
            if turn_pen and req_dir is not None and ori != req_dir:
                ori = step_turn_towards(ori, req_dir)
            else:
                if req_dir is not None:
                    ori = req_dir
                idx += 1
        t += 1
        trace.append((spatial_path[idx], ori, idx))

    return trace


def expand_kinematic_timeline(
    state: SimulationState,
    robot: Optional[RobotState],
    spatial_path: list[Position],
) -> list[Position]:
    """spatial_path'in her tick'teki fiziksel konum dizisini dondurur (kinematik kapaliysa sifir ek yuk)."""
    if not is_robot_kinematics_active(state, robot) or len(spatial_path) < 2:
        return spatial_path
    assert robot is not None
    return [pos for pos, _, _ in simulate_kinematic_trace(state, robot, spatial_path)]


def compute_path_cost(warehouse: Any, path: list[Position]) -> float:
    """Yonlu depo grafinda bir rotanin gercek kenar agirlikli (bekleme=1.0) toplam maliyetini hesaplar."""
    if len(path) < 2:
        return 0.0
    total = 0.0
    for u, v in zip(path, path[1:]):
        total += 1.0 if u == v else float(warehouse.edge_cost(u, v))
    return total


def start_heuristic(
    state: SimulationState,
    start: Position,
    h_map: Mapping[Position, float],
    hard_obstacles: frozenset[Position],
) -> float:
    """Baslangic hucresi icin kesin sezgisel; start tikali hucreyse acik komsulardan cikis mesafesini verir."""
    if start in h_map:
        return h_map[start]
    if start not in hard_obstacles:
        return math.inf
    best = math.inf
    for nb, weight in state.warehouse.adjacency.get(start, {}).items():
        if nb in hard_obstacles or state.warehouse.cells.get(nb) == CellType.OBSTACLE:
            continue
        d = h_map.get(nb, math.inf)
        if math.isfinite(d):
            cand = float(weight) + d
            if cand < best:
                best = cand
    return best


def start_hop_heuristic(
    state: SimulationState,
    start: Position,
    hop_map: Mapping[Position, int],
    hard_obstacles: frozenset[Position],
) -> int:
    """Baslangic hucresinden hedefe minimum adim (hop/tick) sayisini dondurur; ulasilamazsa -1."""
    if start in hop_map:
        return hop_map[start]
    if start not in hard_obstacles:
        return -1
    best = -1
    for nb in state.warehouse.adjacency.get(start, {}).keys():
        if nb in hard_obstacles or state.warehouse.cells.get(nb) == CellType.OBSTACLE:
            continue
        d = hop_map.get(nb)
        if d is not None:
            cand = 1 + d
            if best < 0 or cand < best:
                best = cand
    return best


def get_hard_obstacles(state: SimulationState) -> frozenset[Position]:
    """Dinamik tikali hucreler ve BROKEN durumdaki robot konumlarini dondurur."""
    obstacles = set(state.blocked_cells)
    for robot in state.robots.values():
        if robot.status == RobotStatus.BROKEN:
            obstacles.add(robot.position)
    return frozenset(obstacles)


def get_station_cells(state: SimulationState) -> set[Position]:
    return {
        pos
        for pos, ctype in state.warehouse.cells.items()
        if ctype in (CellType.PICKING_STATION, CellType.CHARGING_STATION)
    }


def get_station_throat_cells(state: SimulationState) -> set[Position]:
    """Tek girisli istasyonlarin kapi (throat) hucrelerini dondurur."""
    throats: set[Position] = set()
    for pos, ctype in state.warehouse.cells.items():
        if ctype in (CellType.PICKING_STATION, CellType.CHARGING_STATION):
            nbs = state.warehouse.get_neighbors(pos)
            if len(nbs) == 1:
                throats.add(nbs[0])
    return throats


def is_stationary_robot(robot: RobotState, goals: Mapping[str, Position]) -> bool:
    """Bu adimda kesinlikle yerinde kalmasi gereken robotlari belirler."""
    if robot.status in (RobotStatus.BROKEN, RobotStatus.CHARGING):
        return True
    if robot.remaining_action_ticks > 0:
        return True
    goal = goals.get(robot.robot_id)
    if goal is not None and goal == robot.position:
        return True
    return False


def should_reserve_idle_robot(
    state: SimulationState,
    robot: RobotState,
    goals: Mapping[str, Position],
    hard_obstacles: frozenset[Position],
    station_cells: Optional[set[Position]] = None,
    goal_positions: Optional[set[Position]] = None,
) -> bool:
    """Cikmaz cepteki veya kacis komsusu olmayan IDLE robotun ana cozucude rezerve edilmesini belirler."""
    if robot.status != RobotStatus.IDLE or robot.robot_id in goals:
        return False
    pos = robot.position
    st_cells = station_cells if station_cells is not None else get_station_cells(state)
    g_cells = goal_positions if goal_positions is not None else set(goals.values())
    # Istasyon veya baska robotun hedefindeki IDLE robot kenara cekilmelidir (plan_idle_yields)
    if pos in st_cells or pos in g_cells:
        return False

    walkable_nbs = [
        nb
        for nb in state.get_walkable_neighbors(pos)
        if nb not in hard_obstacles
    ]
    # Cikmaz cep / tek girisli gecis cebi: gelen aktif robotla kafa kafaya takas yapmadan cikamaz
    if len(walkable_nbs) <= 1:
        return True

    # Tum yuruyebilir komsulari sabit robotlarla doluysa da yerinden cikamaz
    stationary_positions = {
        r.position
        for other_id, r in state.robots.items()
        if other_id != robot.robot_id and is_stationary_robot(r, goals)
    }
    if all(nb in stationary_positions for nb in walkable_nbs):
        return True

    return False


@dataclass(frozen=True)
class PriorityConfig:
    """Dinamik oncelik siralamasi katsayilari (YAML uzerinden beslenir)."""
    critical_soc: float = 20.0
    express_due_bonus: float = 25.0
    carrying_bonus: float = 15.0
    wait_tick_weight: float = 1.5

    def __post_init__(self) -> None:
        if (
            self.critical_soc < 0.0
            or self.critical_soc > 100.0
            or not math.isfinite(self.critical_soc)
        ):
            raise ValueError(
                f"critical_soc [0.0, 100.0] araliginda sonlu sayi olmalidir: {self.critical_soc}"
            )
        if self.express_due_bonus < 0.0 or not math.isfinite(self.express_due_bonus):
            raise ValueError(
                f"express_due_bonus negatif olmayan sonlu sayi olmalidir: {self.express_due_bonus}"
            )
        if self.carrying_bonus < 0.0 or not math.isfinite(self.carrying_bonus):
            raise ValueError(
                f"carrying_bonus negatif olmayan sonlu sayi olmalidir: {self.carrying_bonus}"
            )
        if self.wait_tick_weight < 0.0 or not math.isfinite(self.wait_tick_weight):
            raise ValueError(
                f"wait_tick_weight negatif olmayan sonlu sayi olmalidir: {self.wait_tick_weight}"
            )

    @classmethod
    def from_dict(cls, data: Optional[Mapping[str, Any]]) -> PriorityConfig:
        if not data:
            return cls()
        return cls(
            critical_soc=float(data.get("critical_soc", 20.0)),
            express_due_bonus=float(data.get("express_due_bonus", 25.0)),
            carrying_bonus=float(data.get("carrying_bonus", 15.0)),
            wait_tick_weight=float(data.get("wait_tick_weight", 1.5)),
        )


def compute_priority_key(
    state: SimulationState,
    robot: RobotState,
    goal: Position,
    config: Optional[PriorityConfig] = None,
    heuristic_dist: float = 0.0,
) -> tuple[int, float, float, str]:
    """Acil teslim suresi, kritik batarya, yuklu tasima ve bekleme suresine gore oncelik anahtari.

    Kucuk deger daha yuksek oncelik anlamina gelir.
    """
    cfg = config or PriorityConfig()
    rid = robot.robot_id

    if (
        robot.status == RobotStatus.MOVING_TO_CHARGE
        and robot.battery_soc <= cfg.critical_soc
    ):
        return (0, robot.battery_soc, heuristic_dist, rid)

    if robot.active_order_id is not None and robot.active_order_id in state.orders:
        order = state.orders[robot.active_order_id]
        slack = float(order.due_time - state.tick)
        if order.priority >= 2:
            slack -= cfg.express_due_bonus
        if robot.status == RobotStatus.CARRYING:
            slack -= cfg.carrying_bonus
        slack -= cfg.wait_tick_weight * float(robot.wait_ticks)
        return (1, slack, heuristic_dist, rid)

    if robot.status == RobotStatus.MOVING_TO_CHARGE:
        score = robot.battery_soc - cfg.wait_tick_weight * float(robot.wait_ticks)
        return (2, score, heuristic_dist, rid)

    return (3, -cfg.wait_tick_weight * float(robot.wait_ticks), heuristic_dist, rid)


class DirectedDistanceCache:
    """Yonlu depo grafinda hedefe kesin en kisa yol mesafelerini (reverse Dijkstra) onbellekler."""

    def __init__(self, max_entries: int = 512) -> None:
        self._max_entries = max(16, int(max_entries))
        self._next_wh_token: int = 1
        # wh_id -> (monotonik benzersiz token, weakref) : GC sonrasi id() tekrari carpismasini onler
        self._wh_refs: dict[int, tuple[int, weakref.ref[Any]]] = {}
        self._rev_adj_key: Optional[tuple[int, int, frozenset[Position]]] = None
        self._rev_adj: dict[Position, list[tuple[Position, float]]] = {}
        self._dist_cache: dict[tuple[int, frozenset[Position], Position], dict[Position, float]] = {}
        self._hop_cache: dict[tuple[int, frozenset[Position], Position], dict[Position, int]] = {}

    def _invalidate_token(self, token: int) -> None:
        if self._rev_adj_key is not None and self._rev_adj_key[0] == token:
            self._rev_adj_key = None
            self._rev_adj = {}
        stale_keys = [k for k in self._dist_cache if k[0] == token]
        for k in stale_keys:
            self._dist_cache.pop(k, None)
        stale_hop_keys = [k for k in self._hop_cache if k[0] == token]
        for k in stale_hop_keys:
            self._hop_cache.pop(k, None)

    def _warehouse_token(self, warehouse: Any) -> int:
        wh_id = id(warehouse)
        entry = self._wh_refs.get(wh_id)
        if entry is not None:
            token, ref = entry
            if ref() is warehouse:
                return token
            self._wh_refs.pop(wh_id, None)
            self._invalidate_token(token)

        token = self._next_wh_token
        self._next_wh_token += 1

        def _on_finalize(_ref: Any, wid: int = wh_id, tok: int = token) -> None:
            cur = self._wh_refs.get(wid)
            if cur is not None and cur[0] == tok:
                self._wh_refs.pop(wid, None)
            self._invalidate_token(tok)

        try:
            self._wh_refs[wh_id] = (token, weakref.ref(warehouse, _on_finalize))
        except TypeError:
            # Weakref desteklemeyen mock/ozel nesnelerde eski onbellekle cakismayan taze token don
            pass
        return token

    def _get_reverse_adj(
        self,
        state: SimulationState,
        hard_obstacles: frozenset[Position],
    ) -> dict[Position, list[tuple[Position, float]]]:
        wh_token = self._warehouse_token(state.warehouse)
        key = (wh_token, len(state.warehouse.adjacency), hard_obstacles)
        if self._rev_adj_key == key:
            return self._rev_adj

        rev: dict[Position, list[tuple[Position, float]]] = {}
        for u, neighbors in state.warehouse.adjacency.items():
            if u in hard_obstacles:
                continue
            for v, cost in neighbors.items():
                if v in hard_obstacles:
                    continue
                rev.setdefault(v, []).append((u, float(cost)))
        for v in rev:
            rev[v].sort(key=lambda item: item[0])

        self._rev_adj_key = key
        self._rev_adj = rev
        return rev

    def distances_to(
        self,
        state: SimulationState,
        goal: Position,
        hard_obstacles: Optional[frozenset[Position]] = None,
    ) -> dict[Position, float]:
        obstacles = hard_obstacles if hard_obstacles is not None else get_hard_obstacles(state)
        wh_token = self._warehouse_token(state.warehouse)
        cache_key = (wh_token, obstacles, goal)
        cached = self._dist_cache.get(cache_key)
        if cached is not None:
            return cached

        if len(self._dist_cache) >= self._max_entries:
            self._dist_cache.clear()

        if (
            goal not in state.warehouse.cells
            or state.warehouse.cells[goal] == CellType.OBSTACLE
            or goal in obstacles
        ):
            result: dict[Position, float] = {}
            self._dist_cache[cache_key] = result
            return result

        rev_adj = self._get_reverse_adj(state, obstacles)
        dist: dict[Position, float] = {goal: 0.0}
        heap: list[tuple[float, Position]] = [(0.0, goal)]

        while heap:
            d, cur = heappop(heap)
            if d > dist.get(cur, math.inf):
                continue
            for prev_node, weight in rev_adj.get(cur, ()):
                nd = d + weight
                if nd < dist.get(prev_node, math.inf):
                    dist[prev_node] = nd
                    heappush(heap, (nd, prev_node))

        self._dist_cache[cache_key] = dist
        return dist

    def hop_distances_to(
        self,
        state: SimulationState,
        goal: Position,
        hard_obstacles: Optional[frozenset[Position]] = None,
    ) -> dict[Position, int]:
        """Kenar agirliklarindan bagimsiz olarak hedefe minimum adim (hop/tick) mesafesini (reverse BFS) onbellekler."""
        obstacles = hard_obstacles if hard_obstacles is not None else get_hard_obstacles(state)
        wh_token = self._warehouse_token(state.warehouse)
        cache_key = (wh_token, obstacles, goal)
        cached = self._hop_cache.get(cache_key)
        if cached is not None:
            return cached

        if len(self._hop_cache) >= self._max_entries:
            self._hop_cache.clear()

        if (
            goal not in state.warehouse.cells
            or state.warehouse.cells[goal] == CellType.OBSTACLE
            or goal in obstacles
        ):
            result: dict[Position, int] = {}
            self._hop_cache[cache_key] = result
            return result

        rev_adj = self._get_reverse_adj(state, obstacles)
        hops: dict[Position, int] = {goal: 0}
        queue: deque[Position] = deque([goal])
        while queue:
            cur = queue.popleft()
            next_hop = hops[cur] + 1
            for prev_node, _ in rev_adj.get(cur, ()):
                if prev_node not in hops:
                    hops[prev_node] = next_hop
                    queue.append(prev_node)

        self._hop_cache[cache_key] = hops
        return hops

    def distance(
        self,
        state: SimulationState,
        start: Position,
        goal: Position,
        hard_obstacles: Optional[frozenset[Position]] = None,
    ) -> float:
        if start == goal:
            return 0.0
        obstacles = hard_obstacles if hard_obstacles is not None else get_hard_obstacles(state)
        h_map = self.distances_to(state, goal, obstacles)
        return start_heuristic(state, start, h_map, obstacles)


def shortest_path_astar(
    state: SimulationState,
    start: Position,
    goal: Position,
    hard_obstacles: Optional[frozenset[Position]] = None,
    distance_cache: Optional[DirectedDistanceCache] = None,
    max_expansions: Optional[int] = None,
) -> Optional[list[Position]]:
    """Yonlu depo grafinda tek ajan icin en kisa A* yolunu hesaplar."""
    if start == goal:
        return [start]

    obstacles = hard_obstacles if hard_obstacles is not None else get_hard_obstacles(state)
    if goal in obstacles or goal not in state.warehouse.cells:
        return None
    if state.warehouse.cells[goal] == CellType.OBSTACLE:
        return None

    h_map = (
        distance_cache.distances_to(state, goal, obstacles)
        if distance_cache is not None
        else None
    )
    h0 = (
        start_heuristic(state, start, h_map, obstacles)
        if h_map is not None
        else float(manhattan(start, goal))
    )
    if not math.isfinite(h0):
        return None

    def h_fn(pos: Position) -> float:
        if pos == start:
            return h0
        if h_map is not None:
            return h_map.get(pos, math.inf)
        return float(manhattan(pos, goal))

    g_score: dict[Position, float] = {start: 0.0}
    came_from: dict[Position, Position] = {}
    open_heap: list[tuple[float, float, Position]] = [(h0, 0.0, start)]
    closed: set[Position] = set()
    expansions = 0

    while open_heap:
        _, g, cur = heappop(open_heap)
        if cur in closed:
            continue
        if cur == goal:
            path = [cur]
            while cur in came_from:
                cur = came_from[cur]
                path.append(cur)
            path.reverse()
            return path

        closed.add(cur)
        expansions += 1
        if max_expansions is not None and expansions > max_expansions:
            return None

        neighbors = state.warehouse.adjacency.get(cur, {})
        for nxt in sorted(neighbors.keys()):
            if nxt in closed or nxt in obstacles:
                continue
            if state.warehouse.cells.get(nxt) == CellType.OBSTACLE:
                continue
            h_val = h_fn(nxt)
            if not math.isfinite(h_val):
                continue
            tentative_g = g + float(neighbors[nxt])
            if tentative_g < g_score.get(nxt, math.inf):
                g_score[nxt] = tentative_g
                came_from[nxt] = cur
                heappush(open_heap, (tentative_g + h_val, tentative_g, nxt))

    return None


class ReservationTable:
    """3B (x, y, t) zaman-uzay dugum ve kenar rezervasyon tablosu."""

    def __init__(
        self,
        cell_capacities: Optional[Mapping[Position, int]] = None,
        hard_obstacles: Optional[frozenset[Position]] = None,
    ) -> None:
        self.cell_capacities: dict[Position, int] = dict(cell_capacities or {})
        self.hard_obstacles: frozenset[Position] = hard_obstacles or frozenset()
        self.vertex: dict[tuple[Position, int], list[str]] = {}
        self.edge: dict[tuple[Position, Position, int], list[str]] = {}
        self.permanent: dict[Position, list[tuple[int, str]]] = {}
        self.directed_flow: dict[tuple[Position, Position, int], int] = {}
        self.max_reserved_t: int = 0

    def capacity(self, pos: Position) -> int:
        return self.cell_capacities.get(pos, 1)

    def load_external_reservations(self, reservations: Optional[Mapping[Any, Any]]) -> None:
        """Disaridan verilen rezervasyonlari (varsa) tabloya isler."""
        if not reservations:
            return
        if isinstance(reservations, ReservationTable):
            for (pos, t), rids in reservations.vertex.items():
                for rid in rids:
                    self._add_vertex(pos, t, rid)
            for (u, v, t), rids in reservations.edge.items():
                for rid in rids:
                    self._add_edge(u, v, t, rid)
            for pos, entries in reservations.permanent.items():
                for t_start, rid in entries:
                    self._add_permanent(pos, t_start, rid)
            return

        vertex_ext = reservations.get("vertex") if isinstance(reservations, Mapping) else None
        if isinstance(vertex_ext, Mapping):
            for key, rids in vertex_ext.items():
                if isinstance(key, tuple) and len(key) == 2:
                    pos, t = key
                    if isinstance(rids, (list, tuple, set)):
                        for rid in rids:
                            self._add_vertex(pos, int(t), str(rid))
                    else:
                        self._add_vertex(pos, int(t), str(rids))

        edge_ext = reservations.get("edge") if isinstance(reservations, Mapping) else None
        if isinstance(edge_ext, Mapping):
            for key, rids in edge_ext.items():
                if isinstance(key, tuple) and len(key) == 3:
                    u, v, t = key
                    if isinstance(rids, (list, tuple, set)):
                        for rid in rids:
                            self._add_edge(u, v, int(t), str(rid))
                    else:
                        self._add_edge(u, v, int(t), str(rids))

    def _add_vertex(self, pos: Position, t: int, robot_id: str) -> None:
        occ = self.vertex.setdefault((pos, t), [])
        if robot_id not in occ:
            occ.append(robot_id)
        if t > self.max_reserved_t:
            self.max_reserved_t = t

    def _add_edge(self, u: Position, v: Position, t: int, robot_id: str) -> None:
        if u == v:
            return
        occ = self.edge.setdefault((u, v, t), [])
        if robot_id not in occ:
            occ.append(robot_id)
        self.directed_flow[(u, v, t)] = self.directed_flow.get((u, v, t), 0) + 1
        if t + 1 > self.max_reserved_t:
            self.max_reserved_t = t + 1

    def _add_permanent(self, pos: Position, t_start: int, robot_id: str) -> None:
        entries = self.permanent.setdefault(pos, [])
        if all(existing_rid != robot_id for _, existing_rid in entries):
            entries.append((t_start, robot_id))
        if t_start > self.max_reserved_t:
            self.max_reserved_t = t_start

    def reserve_stationary(self, robot_id: str, pos: Position, start_t: int = 0) -> None:
        self._add_vertex(pos, start_t, robot_id)
        self._add_permanent(pos, start_t, robot_id)

    def reserve_path(
        self,
        robot_id: str,
        path: list[Position],
        hold_at_end: bool = True,
        start_t: int = 0,
    ) -> None:
        if not path:
            return
        for idx, pos in enumerate(path):
            t = start_t + idx
            self._add_vertex(pos, t, robot_id)
            if idx + 1 < len(path):
                self._add_edge(pos, path[idx + 1], t, robot_id)
        if hold_at_end:
            self._add_permanent(path[-1], start_t + len(path) - 1, robot_id)

    def occupants_at(self, pos: Position, t: int, ignore_robot: Optional[str] = None) -> int:
        seen: set[str] = set()
        for rid in self.vertex.get((pos, t), ()):
            if rid != ignore_robot:
                seen.add(rid)
        for t_start, rid in self.permanent.get(pos, ()):
            if t >= t_start and rid != ignore_robot:
                seen.add(rid)
        return len(seen)

    def is_vertex_free(self, pos: Position, t: int, ignore_robot: Optional[str] = None) -> bool:
        if pos in self.hard_obstacles:
            return False
        return self.occupants_at(pos, t, ignore_robot=ignore_robot) < self.capacity(pos)

    def is_edge_free(
        self,
        u: Position,
        v: Position,
        t: int,
        ignore_robot: Optional[str] = None,
    ) -> bool:
        if u == v:
            return True
        reverse_rids = self.edge.get((v, u, t), ())
        return all(rid == ignore_robot for rid in reverse_rids)

    def can_transition(
        self,
        u: Position,
        v: Position,
        t: int,
        ignore_robot: Optional[str] = None,
    ) -> bool:
        if u == v:
            # Zaten bulundugu hucrede kalmak (AISLE_BLOCKED altinda yakalansa bile) giris ihlali degildir
            return self.occupants_at(v, t + 1, ignore_robot=ignore_robot) < self.capacity(v)
        return self.is_vertex_free(v, t + 1, ignore_robot=ignore_robot) and self.is_edge_free(
            u, v, t, ignore_robot=ignore_robot
        )

    def can_hold_from(
        self,
        pos: Position,
        t_start: int,
        ignore_robot: Optional[str] = None,
    ) -> bool:
        """t >= t_start icin pos hucresinde kalmanin mevcut rezervasyonlarla cakismadigini kontrol eder."""
        if pos in self.hard_obstacles:
            return False
        cap = self.capacity(pos)
        for t in range(t_start, self.max_reserved_t + 1):
            if self.occupants_at(pos, t, ignore_robot=ignore_robot) >= cap:
                return False
        # t > max_reserved_t icin kalici tutuculari kontrol et
        perm_count = sum(
            1 for _, rid in self.permanent.get(pos, ()) if rid != ignore_robot
        )
        return perm_count < cap

    def corridor_density(
        self,
        pos: Position,
        t: int,
        neighbors: Optional[list[Position]] = None,
        time_window: int = 1,
        ignore_robot: Optional[str] = None,
    ) -> float:
        """Koridor rezervasyon yogunlugu rho_corridor(v, t) degerini [0, 1+] araliginda hesaplar."""
        cells_to_check = [pos] + (list(neighbors) if neighbors else [])
        total_slots = 0
        occupied_slots = 0
        t_min = max(0, t - time_window)
        t_max = t + time_window
        for cell in cells_to_check:
            cap = max(1, self.capacity(cell))
            for tt in range(t_min, t_max + 1):
                total_slots += cap
                occupied_slots += self.occupants_at(cell, tt, ignore_robot=ignore_robot)
        if total_slots == 0:
            return 0.0
        return float(occupied_slots) / float(total_slots)

    def has_reverse_flow(
        self,
        u: Position,
        v: Position,
        t: int,
        time_window: int = 1,
    ) -> bool:
        """u -> v gecisinde yakin zaman penceresinde v -> u ters yonlu akis olup olmadigini dondurur."""
        if u == v:
            return False
        t_min = max(0, t - time_window)
        t_max = t + time_window
        for tt in range(t_min, t_max + 1):
            if self.directed_flow.get((v, u, tt), 0) > 0:
                return True
        return False


def plan_idle_yields(
    state: SimulationState,
    goals: Mapping[str, Position],
    paths: dict[str, list[Position]],
    hard_obstacles: frozenset[Position],
    active_desired_next: set[Position],
    planner_tag: str = "MAPF",
) -> list[DecisionEvent]:
    """Istasyon, kapi veya aktif koridor tikayan IDLE robotlari guvenle kenara ceker (yield)."""
    events: list[DecisionEvent] = []
    station_cells = get_station_cells(state)
    throat_cells = get_station_throat_cells(state)
    goal_positions = set(goals.values())

    # Mevcut ve planlanan t+1 konumlari ile gecisleri topla
    occupied_now: dict[Position, list[str]] = {}
    for rid, robot in state.robots.items():
        occupied_now.setdefault(robot.position, []).append(rid)

    next_occ: dict[Position, list[str]] = {}
    moves_t1: set[tuple[Position, Position]] = set()
    for rid, path in paths.items():
        if rid not in state.robots:
            continue
        cur = state.robots[rid].position
        nxt = path[1] if len(path) >= 2 else cur
        next_occ.setdefault(nxt, []).append(rid)
        if cur != nxt:
            moves_t1.add((cur, nxt))

    idle_rids = sorted(
        rid
        for rid, robot in state.robots.items()
        if rid not in goals
        and rid not in paths
        and robot.status == RobotStatus.IDLE
    )

    for rid in idle_rids:
        robot = state.robots[rid]
        cur = robot.position
        urgent_vacate = (
            cur in station_cells
            or cur in goal_positions
            or cur in active_desired_next
            or cur in next_occ
        )
        throat_vacate = cur in throat_cells

        target = cur
        if urgent_vacate or throat_vacate:
            candidates: list[Position] = []
            for nb in sorted(state.get_walkable_neighbors(cur)):
                if nb in hard_obstacles:
                    continue
                cap = state.warehouse.cell_capacities.get(nb, 1)
                if len(next_occ.get(nb, ())) >= cap:
                    continue
                if (nb, cur) in moves_t1:
                    continue
                # Baska henuz planlanmamis IDLE robotun ustune girme
                other_unplanned = any(
                    other_rid != rid and other_rid not in paths
                    for other_rid in occupied_now.get(nb, ())
                )
                if other_unplanned and cap <= 1:
                    continue
                candidates.append(nb)

            if candidates:
                candidates.sort(
                    key=lambda nb: (
                        nb in station_cells,
                        nb in goal_positions or nb in active_desired_next,
                        nb in throat_cells,
                        state.warehouse.cells.get(nb) == CellType.RACK,
                        state.warehouse.cells.get(nb) != CellType.PASSING_BAY,
                        nb,
                    )
                )
                best = candidates[0]
                allow = urgent_vacate or (
                    best not in station_cells
                    and best not in goal_positions
                    and best not in throat_cells
                )
                if allow:
                    target = best
                    events.append(
                        DecisionEvent(
                            tick=state.tick,
                            category=EventCategory.YIELDING,
                            actors=[rid],
                            reason=(
                                f"[{planner_tag}] {rid} bosta oldugu icin {cur} hucresini "
                                f"bosaltip {target} hucresine cekildi."
                            ),
                            metadata={"from": cur, "to": target, "planner": planner_tag},
                        )
                    )

        next_occ.setdefault(target, []).append(rid)
        if target != cur:
            moves_t1.add((cur, target))
            paths[rid] = [cur, target]
        else:
            paths[rid] = [cur]

    return events


def enforce_step_safety(
    state: SimulationState,
    goals: Mapping[str, Position],
    paths: dict[str, list[Position]],
    hard_obstacles: frozenset[Position],
    priority_order: Optional[list[str]] = None,
    planner_tag: str = "MAPF",
    external_reservations: Optional[ReservationTable] = None,
) -> list[DecisionEvent]:
    """t -> t+1 tek adimda sifir vertex/edge carpismasi ve fiziksel tutarlilik garantisi uygular."""
    events: list[DecisionEvent] = []
    ordered_rids = (
        list(priority_order)
        if priority_order is not None
        else sorted(state.robots.keys())
    )
    # Eksik robot varsa deterministik ekle
    seen = set(ordered_rids)
    for rid in sorted(state.robots.keys()):
        if rid not in seen:
            ordered_rids.append(rid)

    intended: dict[str, Position] = {}
    for rid in ordered_rids:
        robot = state.robots[rid]
        cur = robot.position
        path = paths.get(rid)
        if is_stationary_robot(robot, goals):
            intended[rid] = cur
            paths[rid] = [cur]
            continue
        if not path or path[0] != cur:
            intended[rid] = cur
            paths[rid] = [cur, cur] if rid in goals and goals[rid] != cur else [cur]
            continue
        nxt = path[1] if len(path) >= 2 else cur
        if (
            nxt != cur
            and (
                nxt in hard_obstacles
                or not state.warehouse.is_valid_move(cur, nxt)
                or state.warehouse.cells.get(nxt) == CellType.OBSTACLE
            )
        ):
            intended[rid] = cur
            paths[rid] = [cur, cur] if rid in goals and goals[rid] != cur else [cur]
            continue
        # Motor kinematigi farkindaligi: degraded yavaslama veya donus tick'inde robot
        # fiziksel olarak t+1'de cur'da kalir; paths[rid] korunur ki engine donusu uygulayabilsin
        if nxt != cur:
            degraded_hold = not can_robot_move_at_tick(robot, state.tick)
            req_dir = direction_between(cur, nxt) if state.enable_turn_penalty else None
            turn_hold = (
                state.enable_turn_penalty
                and req_dir is not None
                and robot.orientation != req_dir
            )
            if degraded_hold or turn_hold:
                intended[rid] = cur
                continue
        intended[rid] = nxt

    # Sabit noktaya ulasana kadar vertex & edge takas catismalarini oncelige gore coz
    priority_rank = {rid: idx for idx, rid in enumerate(ordered_rids)}

    def _hold(rid: str, reason: str, blocker: Optional[str] = None) -> None:
        cur = state.robots[rid].position
        old_target = intended[rid]
        intended[rid] = cur
        old_path = paths.get(rid, [cur])
        if rid in goals and goals[rid] != cur:
            # Bekleme adimini rotanin basina ekle ki engine wait_ticks saysin
            tail = old_path[1:] if len(old_path) >= 2 and old_path[1] != cur else []
            paths[rid] = [cur, cur] + tail
        else:
            paths[rid] = [cur]
        actors = [rid, blocker] if blocker is not None else [rid]
        events.append(
            DecisionEvent(
                tick=state.tick,
                category=EventCategory.YIELDING,
                actors=actors,
                reason=reason,
                metadata={
                    "planner": planner_tag,
                    "held_at": cur,
                    "blocked_target": old_target,
                },
            )
        )

    # 0. Harici rezervasyon kontrolu (t=0 kenar takasi ve t=1 dugum engelleri)
    if external_reservations is not None:
        for rid in ordered_rids:
            cur = state.robots[rid].position
            nxt = intended[rid]
            if nxt == cur:
                continue
            if not external_reservations.can_transition(cur, nxt, 0, ignore_robot=rid):
                _hold(
                    rid,
                    f"[{planner_tag}] {rid}, harici rezervasyon nedeniyle {nxt} hucresine girmeden bekledi.",
                )

    changed = True
    while changed:
        changed = False

        # 1. Edge/swap cakismasi: u -> v ve v -> u
        for rid in ordered_rids:
            cur = state.robots[rid].position
            nxt = intended[rid]
            if cur == nxt:
                continue
            for other_rid in ordered_rids:
                if other_rid == rid:
                    continue
                o_cur = state.robots[other_rid].position
                o_nxt = intended[other_rid]
                if o_cur == nxt and o_nxt == cur:
                    # Her iki robotu da durdur (swap imkansiz)
                    _hold(
                        other_rid,
                        f"[{planner_tag}] {other_rid}, {rid} ile kenar takasi carpismasini onlemek icin bekledi.",
                        blocker=rid,
                    )
                    _hold(
                        rid,
                        f"[{planner_tag}] {rid}, {other_rid} ile kenar takasi carpismasini onlemek icin bekledi.",
                        blocker=other_rid,
                    )
                    changed = True
                    break
            if changed:
                break
        if changed:
            continue

        # 2. Vertex cakismasi: ayni hucreye kapasite ustu giris
        occ_map: dict[Position, list[str]] = {}
        for rid in ordered_rids:
            occ_map.setdefault(intended[rid], []).append(rid)

        for pos, rids_at_pos in occ_map.items():
            cap = state.warehouse.cell_capacities.get(pos, 1)
            ext_rids: set[str] = set()
            if external_reservations is not None:
                in_group = set(rids_at_pos)
                for er in external_reservations.vertex.get((pos, 1), ()):
                    if er not in in_group:
                        ext_rids.add(er)
                for t_start, er in external_reservations.permanent.get(pos, ()):
                    if 1 >= t_start and er not in in_group:
                        ext_rids.add(er)
            if len(rids_at_pos) + len(ext_rids) <= cap:
                continue
            # Yerinde duran robotlar kesinlikle kalir; hareket edenlerden dusuk oncelikliler durdurulur
            stayers = [r for r in rids_at_pos if intended[r] == state.robots[r].position]
            movers = [r for r in rids_at_pos if intended[r] != state.robots[r].position]
            movers.sort(key=lambda r: priority_rank[r])

            allowed_movers = max(0, cap - len(stayers) - len(ext_rids))
            held_movers = movers[allowed_movers:]
            blocker = stayers[0] if stayers else (movers[0] if movers else None)
            for loser in held_movers:
                _hold(
                    loser,
                    f"[{planner_tag}] {loser}, {pos} hucresi dolu/rezerveli oldugu icin bekledi.",
                    blocker=blocker,
                )
                changed = True
            if changed:
                break

    return events


def load_mapf_yaml_section(config_path: str | Path) -> dict[str, Any]:
    """YAML dosyasindan 'mapf' bolumunu okur."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        return {}
    sec = raw.get("mapf") if "mapf" in raw else raw
    return dict(sec) if isinstance(sec, dict) else {}
