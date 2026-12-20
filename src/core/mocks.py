from __future__ import annotations

from collections import deque
from typing import Any, Callable, Optional

from src.core.interfaces import (
    Assignments,
    BaseEnergyManager,
    BasePathPlanner,
    BaseTaskAllocator,
    ChargingDecisions,
    Paths,
)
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


class MockTaskAllocator(BaseTaskAllocator):
    """Bekleyen siparisleri bosta (IDLE) olan robotlara sirayla atar."""

    def allocate(
        self,
        state: SimulationState,
        orders: list[Order],
        cost_fn: Optional[Callable[[RobotState, Order, SimulationState], float]] = None,
    ) -> tuple[Assignments, list[DecisionEvent]]:
        assignments: Assignments = {}
        events: list[DecisionEvent] = []

        idle_robots = sorted(
            (
                r for r in state.robots.values()
                if r.status == RobotStatus.IDLE
                and r.active_order_id is None
                and r.target_charging_station_id is None
            ),
            key=lambda r: r.is_degraded,
        )

        for order, robot in zip(orders, idle_robots):
            assignments[order.order_id] = robot.robot_id
            events.append(
                DecisionEvent(
                    tick=state.tick,
                    category=EventCategory.ALLOCATION,
                    actors=[robot.robot_id, order.order_id],
                    reason=f"[Mock] {order.order_id} siparisi {robot.robot_id} robotuna atandi.",
                )
            )

        return assignments, events


class MockPathPlanner(BasePathPlanner):
    """Basit BFS + tek adimlik yerel cakisma kacinmali sahte rota planlayici."""

    def __init__(self) -> None:
        self._last_wait_reason_key: dict[str, Optional[tuple[str, Position]]] = {}

    def _bfs_next_step(
        self,
        state: SimulationState,
        start: Position,
        goal: Position,
    ) -> Position:
        if start == goal:
            return start

        queue: deque[tuple[Position, Optional[Position]]] = deque([(start, None)])
        visited: set[Position] = {start}

        while queue:
            curr, first_step = queue.popleft()
            for nxt in state.get_walkable_neighbors(curr):
                if nxt in visited:
                    continue
                step = nxt if first_step is None else first_step
                if nxt == goal:
                    return step
                visited.add(nxt)
                queue.append((nxt, step))

        return start

    def plan_paths(
        self,
        state: SimulationState,
        goals: dict[str, Position],
        reservations: Optional[dict[Any, Any]] = None,
    ) -> tuple[Paths, list[DecisionEvent]]:
        paths: Paths = {}
        events: list[DecisionEvent] = []

        occupied_now: set[Position] = {r.position for r in state.robots.values()}
        reserved_next: set[Position] = set()
        goal_positions: set[Position] = set(goals.values())

        station_cells: set[Position] = {
            pos
            for pos, ct in state.warehouse.cells.items()
            if ct in (CellType.PICKING_STATION, CellType.CHARGING_STATION)
        }
        station_throat_cells: set[Position] = set()
        for st_pos in station_cells:
            nbs = state.warehouse.get_neighbors(st_pos)
            if len(nbs) == 1:
                station_throat_cells.add(nbs[0])

        needed_next_cells: set[Position] = set()
        for active_rid, active_goal in goals.items():
            active_robot = state.robots.get(active_rid)
            if active_robot is not None and active_robot.position != active_goal:
                nxt_cell = self._bfs_next_step(state, active_robot.position, active_goal)
                if nxt_cell != active_robot.position:
                    needed_next_cells.add(nxt_cell)

        for rid, robot in state.robots.items():
            cur = robot.position
            goal = goals.get(rid)

            if robot.status in (RobotStatus.BROKEN, RobotStatus.CHARGING):
                self._last_wait_reason_key[rid] = None
                reserved_next.add(cur)
                paths[rid] = [cur]
                continue

            if goal is None:
                self._last_wait_reason_key[rid] = None
                urgent_vacate = robot.status == RobotStatus.IDLE and (
                    cur in station_cells
                    or cur in goal_positions
                    or cur in needed_next_cells
                )
                throat_vacate = (
                    robot.status == RobotStatus.IDLE and cur in station_throat_cells
                )
                target = cur
                if urgent_vacate or throat_vacate:
                    free_neighbors = [
                        nb for nb in state.get_walkable_neighbors(cur)
                        if nb not in occupied_now and nb not in reserved_next
                    ]
                    if free_neighbors:
                        free_neighbors.sort(
                            key=lambda nb: (
                                nb in station_cells,
                                nb in goal_positions or nb in needed_next_cells,
                                nb in station_throat_cells,
                                state.warehouse.cells.get(nb) == CellType.RACK,
                            )
                        )
                        best_nb = free_neighbors[0]
                        allow_move = urgent_vacate or (
                            best_nb not in station_cells
                            and best_nb not in goal_positions
                            and best_nb not in station_throat_cells
                        )
                        if allow_move:
                            target = best_nb
                            events.append(
                                DecisionEvent(
                                    tick=state.tick,
                                    category=EventCategory.YIELDING,
                                    actors=[rid],
                                    reason=f"[Mock] {rid} bosta oldugu icin {cur} noktasini bosaltip {target} hucresine cekildi.",
                                )
                            )
                reserved_next.add(target)
                paths[rid] = [cur] if target == cur else [cur, target]
                continue

            if cur == goal:
                self._last_wait_reason_key[rid] = None
                reserved_next.add(cur)
                paths[rid] = [cur]
                continue

            cand = self._bfs_next_step(state, cur, goal)
            if cand == cur:
                target = cur
                wait_key = ("unreachable", goal)
                if self._last_wait_reason_key.get(rid) != wait_key:
                    self._last_wait_reason_key[rid] = wait_key
                    events.append(
                        DecisionEvent(
                            tick=state.tick,
                            category=EventCategory.YIELDING,
                            actors=[rid],
                            reason=f"[Mock] {rid} hedefe ({goal}) ulasilabilir yol bulunamadigi icin bekledi.",
                        )
                    )
            elif cand not in occupied_now and cand not in reserved_next:
                target = cand
                self._last_wait_reason_key[rid] = None
            else:
                target = cur
                wait_key = ("occupied", cand)
                if self._last_wait_reason_key.get(rid) != wait_key:
                    self._last_wait_reason_key[rid] = wait_key
                    events.append(
                        DecisionEvent(
                            tick=state.tick,
                            category=EventCategory.YIELDING,
                            actors=[rid],
                            reason=f"[Mock] {rid} onundeki hucre ({cand}) dolu oldugu icin bekledi.",
                        )
                    )

            reserved_next.add(target)
            paths[rid] = [cur, target]

        return paths, events


class MockEnergyManager(BaseEnergyManager):
    """Mesafe duyarli dengeli sarj dagitimli sahte enerji yoneticisi."""

    def __init__(self, low_battery_threshold: float = 20.0) -> None:
        self.low_battery_threshold = low_battery_threshold

    def evaluate_energy(
        self,
        robot: RobotState,
        task: Order,
        state: SimulationState,
    ) -> float:
        return 5.0

    def decide_charging(
        self,
        state: SimulationState,
    ) -> tuple[ChargingDecisions, list[DecisionEvent]]:
        decisions: ChargingDecisions = {}
        events: list[DecisionEvent] = []

        all_chargers = [
            s for s in state.stations.values()
            if s.station_type == CellType.CHARGING_STATION
            and s.position not in state.blocked_cells
        ]
        if not all_chargers:
            return decisions, events

        # Bu adimda zaten baska robotlarca hedeflenen istasyon yukunu takip et
        assigned_load: dict[str, int] = {
            s.station_id: len(s.active_robots) for s in all_chargers
        }
        for r in state.robots.values():
            if r.status == RobotStatus.MOVING_TO_CHARGE and r.target_charging_station_id in assigned_load:
                assigned_load[r.target_charging_station_id] += 1

        for robot in state.robots.values():
            if (
                robot.status == RobotStatus.IDLE
                and robot.active_order_id is None
                and robot.target_charging_station_id is None
                and robot.battery_soc <= self.low_battery_threshold
            ):
                available = [
                    s for s in all_chargers if assigned_load[s.station_id] < s.capacity
                ]
                pool = available or all_chargers
                station = min(
                    pool,
                    key=lambda s: (
                        assigned_load[s.station_id],
                        abs(s.position[0] - robot.position[0])
                        + abs(s.position[1] - robot.position[1]),
                    ),
                )
                assigned_load[station.station_id] += 1
                decisions[robot.robot_id] = station.station_id
                events.append(
                    DecisionEvent(
                        tick=state.tick,
                        category=EventCategory.CHARGING,
                        actors=[robot.robot_id, station.station_id],
                        reason=f"[Mock] {robot.robot_id} pil %{robot.battery_soc:.1f} ile {station.station_id} sarj istasyonuna yonlendirildi.",
                    )
                )

        return decisions, events

    def compute_moo_score(self, metrics: dict[str, float]) -> float:
        return float(metrics.get("completed_orders", 0.0))