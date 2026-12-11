from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Callable, Optional

from src.core.interfaces import (
    BaseEnergyManager,
    BasePathPlanner,
    BaseTaskAllocator,
)
from src.core.models import (
    DecisionEvent,
    EventCategory,
    Order,
    OrderStatus,
    Position,
    RobotStatus,
    SimulationState,
)


@dataclass
class EngineConfig:
    """YAML uzerinden beslenecek motor parametreleri."""
    step_battery_drain: float = 0.2
    idle_battery_drain: float = 0.05
    charge_rate_per_tick: float = 5.0


@dataclass
class TickSummary:
    """Her adimda WebSocket (Rol 5) ve deney kayitlarina gidecek ozet."""
    tick: int
    planning_time_ns: int
    completed_orders: int
    active_orders: int
    events: list[DecisionEvent] = field(default_factory=list)


class InvariantViolationError(RuntimeError):
    """Carpisma, kapasite veya enerji kurali ihlal edildiginde firlatilir."""


class SimulationEngine:
    """7 asamali ayrik zamanli depo filo simulasyon motoru."""

    def __init__(
        self,
        state: SimulationState,
        path_planner: BasePathPlanner,
        task_allocator: BaseTaskAllocator,
        energy_manager: BaseEnergyManager,
        config: Optional[EngineConfig] = None,
        order_generator: Optional[Callable[[int], list[Order]]] = None,
        fault_injector: Optional[Callable[[SimulationState], list[DecisionEvent]]] = None,
    ) -> None:
        self.state = state
        self.path_planner = path_planner
        self.task_allocator = task_allocator
        self.energy_manager = energy_manager
        self.config = config or EngineConfig()
        self.order_generator = order_generator
        self.fault_injector = fault_injector
        self.event_log: list[DecisionEvent] = []

    def step(self) -> TickSummary:
        """Simulasyonu tek bir zaman adimi (t -> t+1) ilerletir."""
        self.state.tick += 1
        tick_events: list[DecisionEvent] = []
        prev_positions: dict[str, Position] = {
            rid: r.position for rid, r in self.state.robots.items()
        }

        # 1. Siparis Varisi
        tick_events.extend(self._stage_1_order_arrivals())

        # 2. Ariza ve Olay Enjeksiyonu
        tick_events.extend(self._stage_2_fault_injection())

        # 3. Enerji ve Sarj Guncellemesi
        tick_events.extend(self._stage_3_energy_and_charging())

        # 4 & 5. Gorev Dagitimi ve MAPF Rota Planlama (CPU suresi olculur)
        t_start = time.perf_counter_ns()
        tick_events.extend(self._stage_4_task_allocation())
        tick_events.extend(self._stage_5_path_planning())
        planning_time_ns = time.perf_counter_ns() - t_start

        # 6. Fiziksel Ilerleme ve Istasyon Islemleri
        tick_events.extend(self._stage_6_physical_advance())

        # 7. Kati Dogrulama ve Telemetri
        self._stage_7_verify_invariants(prev_positions)

        self.event_log.extend(tick_events)
        completed = sum(
            1 for o in self.state.orders.values() if o.status == OrderStatus.COMPLETED
        )
        active = len(self.state.orders) - completed

        return TickSummary(
            tick=self.state.tick,
            planning_time_ns=planning_time_ns,
            completed_orders=completed,
            active_orders=active,
            events=tick_events,
        )

    def run(self, num_ticks: int) -> list[TickSummary]:
        """Motoru belirtilen adim sayisi boyunca kosturur."""
        return [self.step() for _ in range(num_ticks)]

    def _stage_1_order_arrivals(self) -> list[DecisionEvent]:
        events: list[DecisionEvent] = []
        if self.order_generator is None:
            return events

        new_orders = self.order_generator(self.state.tick)
        for order in new_orders:
            self.state.orders[order.order_id] = order
            events.append(
                DecisionEvent(
                    tick=self.state.tick,
                    category=EventCategory.SYSTEM,
                    actors=[order.order_id],
                    reason=f"Yeni siparis sisteme girdi: {order.order_id}",
                )
            )
        return events

    def _stage_2_fault_injection(self) -> list[DecisionEvent]:
        if self.fault_injector is None:
            return []
        return self.fault_injector(self.state)

    def _stage_3_energy_and_charging(self) -> list[DecisionEvent]:
        events: list[DecisionEvent] = []
        for robot in self.state.robots.values():
            if robot.status == RobotStatus.CHARGING:
                robot.battery_soc = min(100.0, robot.battery_soc + self.config.charge_rate_per_tick)
                if robot.battery_soc >= 100.0:
                    robot.status = RobotStatus.IDLE

        _, charge_events = self.energy_manager.decide_charging(self.state)
        events.extend(charge_events)
        return events

    def _stage_4_task_allocation(self) -> list[DecisionEvent]:
        pending_orders = [
            o for o in self.state.orders.values()
            if o.status == OrderStatus.PENDING and o.arrival_time <= self.state.tick
        ]
        if not pending_orders:
            return []

        assignments, events = self.task_allocator.allocate(self.state, pending_orders)
        for order_id, robot_id in assignments.items():
            order = self.state.orders[order_id]
            robot = self.state.robots[robot_id]
            order.assigned_robot_id = robot_id
            order.status = OrderStatus.ASSIGNED
            robot.active_order_id = order_id
            robot.status = RobotStatus.MOVING_TO_PICKUP

        return events

    def _stage_5_path_planning(self) -> list[DecisionEvent]:
        goals: dict[str, Position] = {}
        for rid, robot in self.state.robots.items():
            if robot.status == RobotStatus.BROKEN or robot.active_order_id is None:
                continue
            order = self.state.orders[robot.active_order_id]
            if robot.status == RobotStatus.MOVING_TO_PICKUP:
                goals[rid] = order.rack_node
            elif robot.status == RobotStatus.CARRYING:
                goals[rid] = self.state.stations[order.target_station_id].position

        paths, events = self.path_planner.plan_paths(self.state, goals)
        for rid, path in paths.items():
            if rid in self.state.robots:
                self.state.robots[rid].path = path
        return events

    def _stage_6_physical_advance(self) -> list[DecisionEvent]:
        events: list[DecisionEvent] = []

        for robot in self.state.robots.values():
            if robot.status == RobotStatus.BROKEN:
                continue

            # Hareket ve enerji tuketimi
            moved = False
            if len(robot.path) >= 2:
                next_pos = robot.path[1]
                if not self.state.warehouse.is_valid_move(robot.position, next_pos):
                    raise InvariantViolationError(
                        f"Gecersiz hareket: {robot.robot_id} {robot.position} -> {next_pos}"
                    )
                if next_pos != robot.position:
                    robot.position = next_pos
                    moved = True
                else:
                    robot.wait_ticks += 1
                robot.path = robot.path[1:]

            drain = self.config.step_battery_drain if moved else self.config.idle_battery_drain
            robot.battery_soc = max(0.0, robot.battery_soc - drain)
            robot.total_energy_consumed += drain

            if robot.battery_soc <= 0.0:
                robot.status = RobotStatus.BROKEN
                events.append(
                    DecisionEvent(
                        tick=self.state.tick,
                        category=EventCategory.CHARGING,
                        actors=[robot.robot_id],
                        reason=f"BATTERY_DEPLETED: {robot.robot_id} bataryasi tukendi.",
                    )
                )
                continue

            # Raf yukleme ve hazirlama istasyonuna teslim kontrolu
            if robot.active_order_id is None:
                continue
            order = self.state.orders[robot.active_order_id]

            if robot.status == RobotStatus.MOVING_TO_PICKUP and robot.position == order.rack_node:
                order.status = OrderStatus.PICKED_UP
                robot.status = RobotStatus.CARRYING
                robot.load_weight = order.weight
                events.append(
                    DecisionEvent(
                        tick=self.state.tick,
                        category=EventCategory.SYSTEM,
                        actors=[robot.robot_id, order.order_id],
                        reason=f"{robot.robot_id}, {order.order_id} siparisini raftan aldi.",
                    )
                )
            elif robot.status == RobotStatus.CARRYING:
                station = self.state.stations[order.target_station_id]
                if robot.position == station.position:
                    order.status = OrderStatus.COMPLETED
                    order.completion_time = self.state.tick
                    robot.status = RobotStatus.IDLE
                    robot.active_order_id = None
                    robot.load_weight = 0.0
                    robot.completed_orders += 1
                    events.append(
                        DecisionEvent(
                            tick=self.state.tick,
                            category=EventCategory.SYSTEM,
                            actors=[robot.robot_id, order.order_id, station.station_id],
                            reason=f"{robot.robot_id}, {order.order_id} siparisini {station.station_id} istasyonuna teslim etti.",
                        )
                    )

        return events

    def _stage_7_verify_invariants(self, prev_positions: dict[str, Position]) -> None:
        """Faz 0 temel carpisma ve enerji dogrulamasi (Faz 1'de verifier.py'ye genisletilecek)."""
        curr_positions: dict[str, Position] = {}
        occupied: dict[Position, str] = {}

        for rid, robot in self.state.robots.items():
            if robot.battery_soc < 0.0:
                raise InvariantViolationError(f"Negatif batarya: {rid} = {robot.battery_soc}")

            # 1. Dugum carpismasi (Vertex conflict)
            if robot.position in occupied:
                other = occupied[robot.position]
                raise InvariantViolationError(
                    f"Tick {self.state.tick}: Dugum carpismasi ({robot.position}) -> {rid} ve {other}"
                )
            occupied[robot.position] = rid
            curr_positions[rid] = robot.position

        # 2. Kenar takas carpismasi (Edge/swap conflict)
        rids = list(curr_positions.keys())
        for i in range(len(rids)):
            for j in range(i + 1, len(rids)):
                r1, r2 = rids[i], rids[j]
                if (
                    prev_positions[r1] == curr_positions[r2]
                    and prev_positions[r2] == curr_positions[r1]
                    and prev_positions[r1] != curr_positions[r1]
                ):
                    raise InvariantViolationError(
                        f"Tick {self.state.tick}: Kenar takas carpismasi -> {r1} ve {r2}"
                    )