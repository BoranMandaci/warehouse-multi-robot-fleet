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
    DecisionEvent,
    EventCategory,
    Order,
    Position,
    RobotState,
    RobotStatus,
    SimulationState,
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

        idle_robots = [
            r for r in state.robots.values()
            if r.status == RobotStatus.IDLE and r.active_order_id is None
        ]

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

    def _bfs_next_step(
        self,
        state: SimulationState,
        start: Position,
        goal: Position,
    ) -> Position:
        if start == goal:
            return start

        queue: deque[tuple[Position, list[Position]]] = deque([(start, [start])])
        visited: set[Position] = {start}

        while queue:
            curr, path = queue.popleft()
            for nxt in state.warehouse.get_neighbors(curr):
                if nxt in state.blocked_cells or nxt in visited:
                    continue
                new_path = path + [nxt]
                if nxt == goal:
                    return new_path[1]
                visited.add(nxt)
                queue.append((nxt, new_path))

        return start  # Yol bulunamazsa bekle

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

        for rid, robot in state.robots.items():
            cur = robot.position
            goal = goals.get(rid)

            if robot.status == RobotStatus.BROKEN:
                target = cur
            elif goal is None:
                # Bosta kalan robot istasyon uzerinde veya baska robotun hedefindeyse kenara cekilir
                cell_type = state.warehouse.cells.get(cur)
                must_vacate = robot.status == RobotStatus.IDLE and (
                    cell_type in (CellType.PICKING_STATION, CellType.CHARGING_STATION)
                    or cur in goal_positions
                )
                target = cur
                if must_vacate:
                    free_neighbors = [
                        nb for nb in state.warehouse.get_neighbors(cur)
                        if nb not in state.blocked_cells
                        and nb not in occupied_now
                        and nb not in reserved_next
                    ]
                    preferred = [nb for nb in free_neighbors if nb not in goal_positions]
                    candidates = preferred or free_neighbors
                    if candidates:
                        target = candidates[0]
                        events.append(
                            DecisionEvent(
                                tick=state.tick,
                                category=EventCategory.YIELDING,
                                actors=[rid],
                                reason=f"[Mock] {rid} bosta oldugu icin {cur} noktasini bosaltip {target} hucresine cekildi.",
                            )
                        )
            elif cur == goal:
                target = cur
            else:
                cand = self._bfs_next_step(state, cur, goal)
                if cand not in occupied_now and cand not in reserved_next:
                    target = cand
                else:
                    target = cur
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
    """Sabit tuketimli ve basit esikli sahte enerji yoneticisi."""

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

        charging_stations = [
            s for s in state.stations.values()
            if s.station_type.value == "charging_station" and not s.is_full
        ]
        if not charging_stations:
            return decisions, events

        for robot in state.robots.values():
            if (
                robot.status == RobotStatus.IDLE
                and robot.battery_soc <= self.low_battery_threshold
            ):
                station = charging_stations[0]
                decisions[robot.robot_id] = station.station_id
                events.append(
                    DecisionEvent(
                        tick=state.tick,
                        category=EventCategory.CHARGING,
                        actors=[robot.robot_id, station.station_id],
                        reason=f"[Mock] {robot.robot_id} pil %{robot.battery_soc:.1f} ile sarja yonlendirildi.",
                    )
                )

        return decisions, events

    def compute_moo_score(self, metrics: dict[str, float]) -> float:
        return float(metrics.get("completed_orders", 0.0))