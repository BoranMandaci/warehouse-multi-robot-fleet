from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Optional
import yaml

from src.core.faults import FaultInjector
from src.core.interfaces import (
    BaseEnergyManager,
    BasePathPlanner,
    BaseTaskAllocator,
)
from src.core.models import (
    CellType,
    DecisionEvent,
    Direction,
    EventCategory,
    Order,
    OrderStatus,
    Position,
    RobotState,
    RobotStatus,
    SimulationState,
)
from src.core.verifier import (
    InvariantViolationError,
    LatencyTracker,
    StateVerifier,
)

__all__ = [
    "EngineConfig",
    "InvariantViolationError",
    "SimulationEngine",
    "TickSummary",
]

ACTIVE_WAIT_STATUSES = {
    RobotStatus.MOVING_TO_PICKUP,
    RobotStatus.CARRYING,
    RobotStatus.MOVING_TO_CHARGE,
    RobotStatus.WAITING,
    RobotStatus.DEADLOCKED,
}

STATION_QUEUE_MAX_DISTANCE = 2


@dataclass
class EngineConfig:
    """YAML uzerinden beslenecek motor ve kinematik parametreleri."""
    enable_turn_penalty: bool = False
    enable_fault_preemption: bool = True
    pickup_duration_ticks: int = 1
    dropoff_duration_ticks: int = 1
    step_battery_drain: float = 0.20
    load_energy_coeff: float = 0.02
    turn_battery_drain: float = 0.10
    action_battery_drain: float = 0.15
    idle_battery_drain: float = 0.05
    charge_rate_per_tick: float = 5.0
    battery_capacity_wh: float = 500.0
    max_event_log_size: Optional[int] = None

    def __post_init__(self) -> None:
        if self.pickup_duration_ticks < 0 or self.dropoff_duration_ticks < 0:
            raise ValueError("pickup/dropoff islem sureleri negatif olamaz.")
        if (
            self.step_battery_drain < 0.0
            or self.load_energy_coeff < 0.0
            or self.turn_battery_drain < 0.0
            or self.action_battery_drain < 0.0
            or self.idle_battery_drain < 0.0
            or self.charge_rate_per_tick < 0.0
        ):
            raise ValueError("Enerji tuketim ve sarj parametreleri negatif olamaz.")
        if self.battery_capacity_wh <= 0.0:
            raise ValueError(f"battery_capacity_wh pozitif olmalidir: {self.battery_capacity_wh}")
        if self.max_event_log_size is not None and self.max_event_log_size < 1:
            raise ValueError("max_event_log_size en az 1 veya None olmalidir.")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> EngineConfig:
        if not isinstance(raw, Mapping):
            raw = {}
        sec = (raw.get("engine") or {}) if "engine" in raw else raw
        if not isinstance(sec, Mapping):
            sec = {}
        max_log = sec.get("max_event_log_size")
        return cls(
            enable_turn_penalty=bool(sec.get("enable_turn_penalty", False)),
            enable_fault_preemption=bool(sec.get("enable_fault_preemption", True)),
            pickup_duration_ticks=int(sec.get("pickup_duration_ticks", 1)),
            dropoff_duration_ticks=int(sec.get("dropoff_duration_ticks", 1)),
            step_battery_drain=float(sec.get("step_battery_drain", 0.20)),
            load_energy_coeff=float(sec.get("load_energy_coeff", 0.02)),
            turn_battery_drain=float(sec.get("turn_battery_drain", 0.10)),
            action_battery_drain=float(sec.get("action_battery_drain", 0.15)),
            idle_battery_drain=float(sec.get("idle_battery_drain", 0.05)),
            charge_rate_per_tick=float(sec.get("charge_rate_per_tick", 5.0)),
            battery_capacity_wh=float(sec.get("battery_capacity_wh", 500.0)),
            max_event_log_size=int(max_log) if max_log is not None else None,
        )

    @classmethod
    def from_yaml(cls, file_path: str | Path) -> EngineConfig:
        path = Path(file_path)
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        return cls.from_dict(raw)


@dataclass
class TickSummary:
    """Her adimda WebSocket (Rol 5) ve deney kayitlarina gidecek ozet."""
    tick: int
    planning_time_ns: int
    completed_orders: int
    active_orders: int
    allocation_time_ns: int = 0
    path_planning_time_ns: int = 0
    events: list[DecisionEvent] = field(default_factory=list)


@dataclass
class _StepIntents:
    was_charging: dict[str, bool] = field(default_factory=dict)
    moved: dict[str, bool] = field(default_factory=dict)
    turned: dict[str, bool] = field(default_factory=dict)
    did_action: dict[str, bool] = field(default_factory=dict)
    waited: dict[str, bool] = field(default_factory=dict)
    wants_move: dict[str, bool] = field(default_factory=dict)
    pop_wait_path: dict[str, bool] = field(default_factory=dict)
    intended: dict[str, Position] = field(default_factory=dict)
    kinematically_held: set[str] = field(default_factory=set)
    blocked_held: set[str] = field(default_factory=set)


def _manhattan(a: Position, b: Position) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _direction_between(u: Position, v: Position) -> Optional[Direction]:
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


def _step_turn_towards(current: Direction, target: Direction) -> Direction:
    diff = (target.value - current.value) % 4
    if diff == 0:
        return current
    if diff in (1, 2):
        return Direction((current.value + 1) % 4)
    return Direction((current.value - 1) % 4)


class SimulationEngine:
    """7 asamali ayrik zamanli, kinematik ve dogrulamali depo filo motoru."""

    def __init__(
        self,
        state: SimulationState,
        path_planner: BasePathPlanner,
        task_allocator: BaseTaskAllocator,
        energy_manager: BaseEnergyManager,
        config: Optional[EngineConfig] = None,
        order_generator: Optional[Callable[[int], list[Order]]] = None,
        fault_injector: Optional[Callable[[SimulationState], list[DecisionEvent]]] = None,
        verifier: Optional[StateVerifier] = None,
        allocation_cost_fn: Optional[Callable[[RobotState, Order, SimulationState], float]] = None,
        path_reservations: Optional[dict[Any, Any]] = None,
        contingency_handler: Optional[Callable[[SimulationState], list[DecisionEvent]]] = None,
        handover_policy=None,
    ) -> None:
        self.state = state
        self.path_planner = path_planner
        self.task_allocator = task_allocator
        self.energy_manager = energy_manager
        self.config = config or EngineConfig()
        self.state.enable_turn_penalty = self.config.enable_turn_penalty
        self.order_generator = order_generator
        self.fault_injector = fault_injector
        self.verifier = verifier or StateVerifier()
        self.allocation_cost_fn = allocation_cost_fn
        self.path_reservations = path_reservations
        self.contingency_handler = contingency_handler
        self.handover_policy = handover_policy

        self.latency_tracker = LatencyTracker()
        self.allocation_latency_tracker = LatencyTracker()
        self.path_planning_latency_tracker = LatencyTracker()
        self.event_log: list[DecisionEvent] = []
        self._last_tick_events: list[DecisionEvent] = []
        self._external_events: list[DecisionEvent] = []
        self._active_actions: dict[str, tuple[str, int]] = {}
        self._charged_this_tick: set[str] = set()
        self._replanned_this_tick: set[str] = set()
        self._deadlock_count: int = 0
        self._battery_depletion_count: int = 0
        self._cell_visits: dict[Position, int] = {}
        self._cell_waits: dict[Position, int] = {}

        # Baslangic (Tick 0) durumu ve mevcut siparislerin haritayla uyumu dogrulanir
        self.verifier.verify_initial_state(self.state)
        for order in self.state.orders.values():
            self._validate_order(order)

    def step(self) -> TickSummary:
        """Simulasyonu tek bir zaman adimi (t -> t+1) ilerletir."""
        self.state.tick += 1
        self.state.enable_turn_penalty = self.config.enable_turn_penalty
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

        # 4. Gorev Dagitimi ve Ariza Devri (CPU suresi ayri olculur)
        t_alloc = time.perf_counter_ns()
        tick_events.extend(self._stage_4_task_allocation())
        allocation_time_ns = time.perf_counter_ns() - t_alloc
        self.allocation_latency_tracker.record(allocation_time_ns)

        # 5. MAPF Rota Planlama (CPU suresi ayri olculur)
        t_plan = time.perf_counter_ns()
        tick_events.extend(self._stage_5_path_planning())
        path_planning_time_ns = time.perf_counter_ns() - t_plan
        self.path_planning_latency_tracker.record(path_planning_time_ns)

        planning_time_ns = allocation_time_ns + path_planning_time_ns
        self.latency_tracker.record(planning_time_ns)

        # Hareket oncesi durum/engel/batarya goruntusu
        pre_move_statuses: dict[str, RobotStatus] = {
            rid: r.status for rid, r in self.state.robots.items()
        }
        pre_move_blocked_cells: set[Position] = set(self.state.blocked_cells)
        pre_move_batteries: dict[str, float] = {
            rid: r.battery_soc for rid, r in self.state.robots.items()
        }

        # 6. Fiziksel Ilerleme, Kinematikler ve Istasyon Islemleri
        tick_events.extend(self._stage_6_physical_advance())

        # 7. Kati Dogrulama ve Telemetri
        self.verifier.verify_tick(
            self.state,
            prev_positions=prev_positions,
            prev_statuses=pre_move_statuses,
            prev_blocked_cells=pre_move_blocked_cells,
            prev_batteries=pre_move_batteries,
        )

        self._record_events(tick_events)
        completed = sum(
            1 for o in self.state.orders.values() if o.status == OrderStatus.COMPLETED
        )
        active = len(self.state.orders) - completed

        return TickSummary(
            tick=self.state.tick,
            planning_time_ns=planning_time_ns,
            allocation_time_ns=allocation_time_ns,
            path_planning_time_ns=path_planning_time_ns,
            completed_orders=completed,
            active_orders=active,
            events=tick_events,
        )

    def run(self, num_ticks: int) -> list[TickSummary]:
        return [self.step() for _ in range(num_ticks)]

    def _record_events(self, tick_events: list[DecisionEvent]) -> None:
        for ev in tick_events:
            if ev.category == EventCategory.DEADLOCK:
                self._deadlock_count += 1
            if (
                ev.metadata.get("event_code") == "BATTERY_DEPLETED"
                or "BATTERY_DEPLETED" in ev.reason
            ):
                self._battery_depletion_count += 1

        self._last_tick_events = tick_events
        self.event_log.extend(tick_events)
        max_len = self.config.max_event_log_size
        if max_len is not None and len(self.event_log) > max_len:
            self.event_log = self.event_log[-max_len:]

    def _mark_battery_depleted(self, robot: RobotState) -> DecisionEvent:
        robot.status = RobotStatus.BROKEN
        robot.path = [robot.position]
        self._active_actions.pop(robot.robot_id, None)
        robot.remaining_action_ticks = 0
        self._release_robot_from_stations(robot.robot_id)
        self.state.blocked_cells.add(robot.position)
        return DecisionEvent(
            tick=self.state.tick,
            category=EventCategory.CHARGING,
            actors=[robot.robot_id],
            reason=f"BATTERY_DEPLETED: {robot.robot_id} bataryasi tukendi.",
            metadata={"event_code": "BATTERY_DEPLETED", "position": robot.position},
        )

    def _validate_order(self, order: Order) -> None:
        rack_cell = self.state.warehouse.cells.get(order.rack_node)
        if rack_cell != CellType.RACK:
            raise ValueError(
                f"Gecersiz siparis {order.order_id}: rack_node {order.rack_node} "
                f"'{self.state.warehouse.name}' haritasinda RACK degil ({rack_cell})."
            )
        station = self.state.stations.get(order.target_station_id)
        if station is None or station.station_type != CellType.PICKING_STATION:
            raise ValueError(
                f"Gecersiz siparis {order.order_id}: target_station_id '{order.target_station_id}' "
                f"'{self.state.warehouse.name}' haritasinda PICKING_STATION olarak bulunamadi."
            )

    def record_external_event(self, event: DecisionEvent) -> None:
        """Canli arayuzden veya disaridan tetiklenen olaylari sonraki adimda kayda ekler."""
        self._external_events.append(event)

    def _ensure_fault_injector(self) -> FaultInjector:
        if isinstance(self.fault_injector, FaultInjector):
            return self.fault_injector
        if self.fault_injector is None:
            injector = FaultInjector()
            self.fault_injector = injector
            return injector
        raise TypeError("Mevcut fault_injector bir FaultInjector ornegi degil.")

    def trigger_breakdown(
        self,
        robot_id: str,
        duration_ticks: Optional[int] = None,
        reason: str = "",
    ) -> DecisionEvent:
        ev = self._ensure_fault_injector().trigger_breakdown(
            self.state, robot_id, duration_ticks=duration_ticks, reason=reason
        )
        self._active_actions.pop(robot_id, None)
        return ev

    def trigger_degraded(
        self,
        robot_id: str,
        speed_divisor: int = 2,
        duration_ticks: Optional[int] = None,
        reason: str = "",
    ) -> DecisionEvent:
        return self._ensure_fault_injector().trigger_degraded(
            self.state,
            robot_id,
            speed_divisor=speed_divisor,
            duration_ticks=duration_ticks,
            reason=reason,
        )

    def trigger_aisle_block(
        self,
        cells: list[Position],
        duration_ticks: Optional[int] = None,
        reason: str = "",
    ) -> DecisionEvent:
        return self._ensure_fault_injector().trigger_aisle_block(
            self.state, cells, duration_ticks=duration_ticks, reason=reason
        )

    def recover_fault(self, fault_id: str) -> Optional[DecisionEvent]:
        return self._ensure_fault_injector().recover_fault(self.state, fault_id)

    def _stage_1_order_arrivals(self) -> list[DecisionEvent]:
        events: list[DecisionEvent] = []
        if self.order_generator is None:
            return events

        for order in self.order_generator(self.state.tick):
            self._validate_order(order)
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
        events: list[DecisionEvent] = list(self._external_events)
        self._external_events.clear()
        if self.fault_injector is not None:
            events.extend(self.fault_injector(self.state))
        return events

    def _stage_3_energy_and_charging(self) -> list[DecisionEvent]:
        events: list[DecisionEvent] = []
        self._charged_this_tick.clear()

        # 0. Baslangictan veya harici durumdan 0 pilli kalan robotlari hareket oncesi BROKEN yap
        for robot in self.state.robots.values():
            if (
                robot.battery_soc <= 0.0
                and robot.status not in (RobotStatus.BROKEN, RobotStatus.CHARGING)
            ):
                events.append(self._mark_battery_depleted(robot))

        # 1. Sarjda olan robotlarin dolumunu ilerlet ve hedefe ulasanlari serbest birak
        for rid, robot in self.state.robots.items():
            if robot.status == RobotStatus.CHARGING:
                self._charged_this_tick.add(rid)
                delta = self.energy_manager.compute_charge_delta(
                    robot, self.config.charge_rate_per_tick
                )
                robot.battery_soc = min(100.0, robot.battery_soc + max(0.0, delta))
                target_soc = min(100.0, max(0.0, robot.charging_target_soc))
                if robot.battery_soc >= target_soc - 1e-9:
                    self._release_robot_from_stations(rid)
                    robot.target_charging_station_id = None
                    robot.charging_target_soc = 100.0
                    robot.status = RobotStatus.IDLE
                    events.append(
                        DecisionEvent(
                            tick=self.state.tick,
                            category=EventCategory.CHARGING,
                            actors=[rid],
                            reason=f"{rid} sarj islemini tamamladi (%{robot.battery_soc:.1f}).",
                            metadata={"battery_soc": round(robot.battery_soc, 2)},
                        )
                    )

        # 1b. Hedef sarj istasyonu tikali hale gelen MOVING_TO_CHARGE robotlari serbest birak
        for rid, robot in self.state.robots.items():
            if (
                robot.status == RobotStatus.MOVING_TO_CHARGE
                and robot.target_charging_station_id is not None
            ):
                target_st = self.state.stations.get(robot.target_charging_station_id)
                if target_st is None or target_st.position in self.state.blocked_cells:
                    old_sid = robot.target_charging_station_id
                    self._release_robot_from_stations(rid)
                    robot.target_charging_station_id = None
                    robot.charging_target_soc = 100.0
                    robot.status = RobotStatus.IDLE
                    events.append(
                        DecisionEvent(
                            tick=self.state.tick,
                            category=EventCategory.CHARGING,
                            actors=[rid, old_sid],
                            reason=f"{rid} hedefledigi {old_sid} sarj istasyonu tikandigi icin yeniden yonlendirmeye acildi.",
                            metadata={"blocked_station_id": old_sid},
                        )
                    )

        # 2. Yeni sarj kararlarini uygula (eski istasyon/kuyruk sizintilarini onleyerek)
        decisions, charge_events = self.energy_manager.decide_charging(self.state)
        events.extend(charge_events)

        for rid, sid in decisions.items():
            if rid not in self.state.robots or sid not in self.state.stations:
                continue
            robot = self.state.robots[rid]
            station = self.state.stations[sid]
            if (
                robot.status == RobotStatus.BROKEN
                or station.station_type != CellType.CHARGING_STATION
                or station.position in self.state.blocked_cells
                or robot.active_order_id is not None
            ):
                continue

            if (
                robot.status == RobotStatus.CHARGING
                and robot.target_charging_station_id == sid
                and robot.position == station.position
            ):
                continue

            # Farkli istasyona yonlendiriliyorsa onceki istasyon/kuyruk kayitlarini temizle
            if robot.target_charging_station_id != sid or robot.status == RobotStatus.CHARGING:
                self._release_robot_from_stations(rid)

            robot.target_charging_station_id = sid
            if robot.position == station.position and (
                rid in station.active_robots or not station.is_full
            ):
                if rid not in station.active_robots:
                    station.active_robots.append(rid)
                if rid in station.queue:
                    station.queue.remove(rid)
                station.reservations.pop(rid, None)
                robot.status = RobotStatus.CHARGING
            else:
                eta = self.state.tick + _manhattan(robot.position, station.position)
                station.reservations[rid] = eta
                robot.status = RobotStatus.MOVING_TO_CHARGE

        return events

    def _reclaim_order(self, robot, order) -> None:
        order.status = OrderStatus.PENDING
        order.assigned_robot_id = None
        order.reassignment_count += 1
        self.verifier.picked_up_verified.discard(order.order_id)
        self._active_actions.pop(robot.robot_id, None)
        self._release_robot_from_stations(robot.robot_id)
        robot.active_order_id = None
        robot.load_weight = 0.0
        robot.remaining_action_ticks = 0
        robot.path = [robot.position]
        if robot.status != RobotStatus.BROKEN:
            robot.status = RobotStatus.IDLE

    def _apply_role3_handovers(self) -> list[DecisionEvent]:
        return self.handover_policy.resolve(
            self.state,
            self.task_allocator,
            self.allocation_cost_fn,
            lambda rid: rid in self._active_actions,
            self._reclaim_order,
        )
        from src.scheduling.assignment_costs import AssignmentCosts, eligible_robots
        from src.scheduling.architecture_modes import CoupledAllocator

        state = self.state
        events = []
        tentative_handovers: dict[str, str] = {}

        admission = self.allocation_cost_fn
        if isinstance(self.task_allocator, CoupledAllocator):
            def admission(robot, order, state):
                if self.allocation_cost_fn is not None and self.allocation_cost_fn(robot, order, state) == float("inf"):
                    return float("inf")
                return self.task_allocator.pair_cost(
                    robot, order, state, {**tentative_handovers, order.order_id: robot.robot_id}
                )
        costs = AssignmentCosts(state, admission)

        def reclaim(robot, order):
            order.status = OrderStatus.PENDING
            order.assigned_robot_id = None
            order.reassignment_count += 1
            self.verifier.picked_up_verified.discard(order.order_id)
            self._active_actions.pop(robot.robot_id, None)
            self._release_robot_from_stations(robot.robot_id)
            robot.active_order_id = None
            robot.load_weight = 0.0
            robot.remaining_action_ticks = 0
            robot.path = [robot.position]
            if robot.status != RobotStatus.BROKEN:
                robot.status = RobotStatus.IDLE

        requests = self.handover_policy.propose(state)
        for request in sorted(requests, key=lambda item: (-state.orders[item.order_id].priority,
                                                           state.orders[item.order_id].due_time, item.order_id)):
            source, order = state.robots[request.source_robot_id], state.orders[request.order_id]
            carrying = order.status == OrderStatus.PICKED_UP
            if order.status not in (OrderStatus.ASSIGNED, OrderStatus.PICKED_UP):
                continue
            if (
                source.status != RobotStatus.BROKEN
                and source.robot_id in self._active_actions
                and self._active_actions[source.robot_id][0] == "dropoff"
            ):
                continue
            candidates = []
            for robot in eligible_robots(state):
                score = costs(robot, order)
                if score < float("inf"):
                    candidates.append((0, score, robot.robot_id, None))
            if not candidates:
                for robot in state.robots.values():
                    incumbent = state.orders.get(robot.active_order_id)
                    if (robot.status == RobotStatus.MOVING_TO_PICKUP and not robot.is_degraded
                            and robot.robot_id != source.robot_id
                            and robot.robot_id not in self._active_actions and incumbent is not None
                            and incumbent.status == OrderStatus.ASSIGNED and incumbent.priority < order.priority):
                        score = costs(robot, order)
                        if score < float("inf"):
                            candidates.append((incumbent.priority, score, robot.robot_id, incumbent))
            if source.status != RobotStatus.BROKEN and not candidates:
                continue
            reclaim(source, order)
            replacement_id, displaced_id = None, None
            if candidates:
                _, score, replacement_id, displaced = min(candidates)
                replacement = state.robots[replacement_id]
                if displaced is not None:
                    reclaim(replacement, displaced)
                    displaced_id = displaced.order_id
                else:
                    if replacement.status == RobotStatus.MOVING_TO_CHARGE or replacement.target_charging_station_id:
                        self._release_robot_from_stations(replacement_id)
                    replacement.target_charging_station_id = None
                    replacement.charging_target_soc = 100.0
                    replacement.path = [replacement.position]
                order.status = OrderStatus.ASSIGNED
                order.assigned_robot_id = replacement_id
                replacement.active_order_id = order.order_id
                replacement.status = RobotStatus.MOVING_TO_PICKUP
                tentative_handovers[order.order_id] = replacement_id
                events.append(DecisionEvent(state.tick, EventCategory.ALLOCATION,
                                            [replacement_id, order.order_id], "Assigned reclaimed order",
                                            metadata={"strategy": "handover", "score": score,
                                                      "order_id": order.order_id, "robot_id": replacement_id}))
            events.append(DecisionEvent(state.tick, EventCategory.FAULT_HANDOVER,
                                        [source.robot_id, order.order_id], request.reason,
                                        metadata={"order_id": order.order_id, "from_robot": source.robot_id,
                                                  "to_robot": replacement_id, "displaced_order_id": displaced_id,
                                                  "was_carrying": carrying,
                                                  "reassignment_count": order.reassignment_count}))
        return events

    def _stage_4_task_allocation(self) -> list[DecisionEvent]:
        events: list[DecisionEvent] = []

        # 1. Arizalanan robotlarin yarim kalan gorevlerinin devri
        if self.contingency_handler is not None:
            events.extend(self.contingency_handler(self.state))
        elif self.config.enable_fault_preemption and self.handover_policy is not None:
            events.extend(self._apply_role3_handovers())
        elif self.config.enable_fault_preemption:
            for rid, robot in self.state.robots.items():
                if robot.status == RobotStatus.BROKEN and robot.active_order_id is not None:
                    oid = robot.active_order_id
                    order = self.state.orders.get(oid)
                    if order is not None and order.status in (
                        OrderStatus.ASSIGNED,
                        OrderStatus.PICKED_UP,
                    ):
                        was_carrying = order.status == OrderStatus.PICKED_UP
                        order.status = OrderStatus.PENDING
                        order.assigned_robot_id = None
                        order.reassignment_count += 1
                        self.verifier.picked_up_verified.discard(oid)
                        robot.active_order_id = None
                        robot.load_weight = 0.0
                        reason_text = (
                            f"PREEMPTION: Tasima sirasinda arizalanan {rid} robotunun {oid} "
                            f"siparisi raftan yeniden toplanmak uzere dagitima acildi."
                            if was_carrying
                            else f"PREEMPTION: Arizalanan {rid} robotunun {oid} siparisi yeniden dagitima acildi."
                        )
                        events.append(
                            DecisionEvent(
                                tick=self.state.tick,
                                category=EventCategory.FAULT_HANDOVER,
                                actors=[rid, oid],
                                reason=reason_text,
                                metadata={
                                    "order_id": oid,
                                    "from_robot": rid,
                                    "was_carrying": was_carrying,
                                    "reassignment_count": order.reassignment_count,
                                },
                            )
                        )

        pending_orders = [
            o for o in self.state.orders.values()
            if o.status == OrderStatus.PENDING and o.arrival_time <= self.state.tick
        ]
        if not pending_orders:
            return events

        assignments, alloc_events = self.task_allocator.allocate(
            self.state, pending_orders, cost_fn=self.allocation_cost_fn
        )
        events.extend(alloc_events)

        assigned_robots: set[str] = set()
        for order_id, robot_id in assignments.items():
            if order_id not in self.state.orders or robot_id not in self.state.robots:
                continue
            order = self.state.orders[order_id]
            robot = self.state.robots[robot_id]
            if (
                order.status != OrderStatus.PENDING
                or robot_id in assigned_robots
                or robot.active_order_id is not None
                or robot.status not in (RobotStatus.IDLE, RobotStatus.MOVING_TO_CHARGE)
            ):
                continue

            if robot.status == RobotStatus.MOVING_TO_CHARGE or robot.target_charging_station_id:
                self._release_robot_from_stations(robot_id)

            assigned_robots.add(robot_id)
            order.assigned_robot_id = robot_id
            order.status = OrderStatus.ASSIGNED
            robot.active_order_id = order_id
            robot.target_charging_station_id = None
            robot.charging_target_soc = 100.0
            robot.status = RobotStatus.MOVING_TO_PICKUP

        return events

    def _stage_5_path_planning(self) -> list[DecisionEvent]:
        goals: dict[str, Position] = {}
        for rid, robot in self.state.robots.items():
            if robot.status == RobotStatus.BROKEN:
                continue
            if (
                rid in self._active_actions
                or robot.status == RobotStatus.CHARGING
                or rid in self._charged_this_tick
            ):
                goals[rid] = robot.position
                continue
            if (
                robot.status == RobotStatus.MOVING_TO_CHARGE
                and robot.target_charging_station_id is not None
            ):
                st = self.state.stations.get(robot.target_charging_station_id)
                if st is not None:
                    goals[rid] = st.position
                continue
            if robot.active_order_id is None:
                continue

            order = self.state.orders[robot.active_order_id]
            if robot.status == RobotStatus.MOVING_TO_PICKUP:
                goals[rid] = order.rack_node
            elif robot.status == RobotStatus.CARRYING:
                goals[rid] = self.state.stations[order.target_station_id].position

        paths, events = self.path_planner.plan_paths(
            self.state, goals, reservations=self.path_reservations
        )
        self._replanned_this_tick = set()
        for rid, path in paths.items():
            if rid in self.state.robots:
                self.state.robots[rid].path = path
                self._replanned_this_tick.add(rid)
        return events

    def _release_robot_from_stations(self, robot_id: str) -> None:
        self.state.release_robot_from_stations(robot_id)

    def _complete_pickup(self, robot: RobotState, order: Order) -> DecisionEvent:
        order.status = OrderStatus.PICKED_UP
        robot.status = RobotStatus.CARRYING
        robot.load_weight = order.weight
        robot.remaining_action_ticks = 0
        return DecisionEvent(
            tick=self.state.tick,
            category=EventCategory.SYSTEM,
            actors=[robot.robot_id, order.order_id],
            reason=f"{robot.robot_id}, {order.order_id} siparisini raftan aldi.",
        )

    def _complete_dropoff(
        self,
        robot: RobotState,
        order: Order,
        station_id: str,
    ) -> DecisionEvent:
        station = self.state.stations[station_id]
        if robot.robot_id in station.active_robots:
            station.active_robots.remove(robot.robot_id)
        if robot.robot_id in station.queue:
            station.queue.remove(robot.robot_id)
        station.reservations.pop(robot.robot_id, None)
        order.status = OrderStatus.COMPLETED
        order.completion_time = self.state.tick
        robot.status = RobotStatus.IDLE
        robot.active_order_id = None
        robot.load_weight = 0.0
        robot.remaining_action_ticks = 0
        robot.completed_orders += 1
        return DecisionEvent(
            tick=self.state.tick,
            category=EventCategory.SYSTEM,
            actors=[robot.robot_id, order.order_id, station_id],
            reason=f"{robot.robot_id}, {order.order_id} siparisini {station_id} istasyonuna teslim etti.",
        )

    def _plan_kinematic_intents(self) -> _StepIntents:
        intents = _StepIntents()
        for rid, robot in self.state.robots.items():
            intents.was_charging[rid] = (
                robot.status == RobotStatus.CHARGING or rid in self._charged_this_tick
            )
            intents.moved[rid] = False
            intents.turned[rid] = False
            intents.did_action[rid] = False
            intents.waited[rid] = False
            intents.wants_move[rid] = False
            intents.pop_wait_path[rid] = False
            intents.intended[rid] = robot.position

            if robot.status == RobotStatus.BROKEN:
                self._active_actions.pop(rid, None)
                robot.remaining_action_ticks = 0
                self._release_robot_from_stations(rid)
                continue

            if intents.was_charging[rid]:
                continue

            if rid in self._active_actions and (
                robot.remaining_action_ticks <= 0 or robot.active_order_id is None
            ):
                self._active_actions.pop(rid, None)

            if rid in self._active_actions:
                intents.did_action[rid] = True
                continue

            can_move_this_tick = (
                not robot.is_degraded
                or (self.state.tick % max(1, robot.speed_divisor) == 0)
            )
            if len(robot.path) < 2:
                continue

            if robot.path[0] != robot.position:
                if rid in self._replanned_this_tick:
                    raise InvariantViolationError(
                        f"Gecersiz rota baslangici: {rid} konum {robot.position}, "
                        f"rota baslangici {robot.path[0]}"
                    )
                robot.path = [robot.position]
                continue

            next_pos = robot.path[1]
            if not self.state.warehouse.is_valid_move(robot.position, next_pos):
                raise InvariantViolationError(
                    f"Gecersiz hareket: {rid} {robot.position} -> {next_pos}"
                )
            if next_pos == robot.position:
                intents.waited[rid] = True
                intents.pop_wait_path[rid] = True
            elif next_pos in self.state.blocked_cells:
                intents.waited[rid] = True
                intents.kinematically_held.add(rid)
                intents.blocked_held.add(rid)
                robot.path = [robot.position]
            elif not can_move_this_tick:
                intents.waited[rid] = True
                intents.kinematically_held.add(rid)
            else:
                req_dir = _direction_between(robot.position, next_pos)
                if (
                    self.config.enable_turn_penalty
                    and req_dir is not None
                    and robot.orientation != req_dir
                ):
                    robot.orientation = _step_turn_towards(robot.orientation, req_dir)
                    robot.total_turns += 1
                    intents.turned[rid] = True
                    intents.kinematically_held.add(rid)
                else:
                    intents.intended[rid] = next_pos
                    intents.wants_move[rid] = True

        return intents

    def _resolve_cascade_holds(self, intents: _StepIntents) -> list[DecisionEvent]:
        events: list[DecisionEvent] = []
        held_positions: set[Position] = {
            self.state.robots[r].position for r in intents.kinematically_held
        }
        blocked_held_positions: set[Position] = {
            self.state.robots[r].position for r in intents.blocked_held
        }
        stationary_positions: set[Position] = {
            self.state.robots[r].position
            for r, is_moving in intents.wants_move.items()
            if not is_moving
        }
        changed = True
        while changed:
            changed = False
            for rid, is_moving in list(intents.wants_move.items()):
                if not is_moving:
                    continue
                target = intents.intended[rid]
                robot = self.state.robots[rid]
                invalidate_cached_path = False
                if target in blocked_held_positions:
                    invalidate_cached_path = True
                    reason = (
                        f"{rid} onundeki robot dinamik engel nedeniyle durdugu icin "
                        f"{target} hucresine girmedi ve onbellek rotasi kesildi."
                    )
                elif target in held_positions:
                    reason = (
                        f"{rid} onundeki robot donus/yavaslama nedeniyle bekledigi icin "
                        f"{target} hucresine girmedi."
                    )
                elif (
                    self.state.warehouse.cell_capacities.get(target, 1) == 1
                    and rid not in self._replanned_this_tick
                    and target in stationary_positions
                ):
                    invalidate_cached_path = True
                    reason = (
                        f"{rid} onbellekli rotasindaki {target} hucresinde duran robot oldugu icin "
                        f"bekledi ve onbellek rotasi kesildi."
                    )
                else:
                    continue

                intents.wants_move[rid] = False
                intents.intended[rid] = robot.position
                intents.kinematically_held.add(rid)
                held_positions.add(robot.position)
                stationary_positions.add(robot.position)
                intents.waited[rid] = True
                if invalidate_cached_path:
                    intents.blocked_held.add(rid)
                    blocked_held_positions.add(robot.position)
                    robot.path = [robot.position]
                events.append(
                    DecisionEvent(
                        tick=self.state.tick,
                        category=EventCategory.YIELDING,
                        actors=[rid],
                        reason=reason,
                    )
                )
                changed = True

            if not changed:
                movers_by_target: dict[Position, list[str]] = {}
                for rid, is_moving in intents.wants_move.items():
                    if is_moving:
                        movers_by_target.setdefault(intents.intended[rid], []).append(rid)
                for target, movers in movers_by_target.items():
                    cap = self.state.warehouse.cell_capacities.get(target, 1)
                    if len(movers) <= cap:
                        continue
                    cached_movers = [r for r in movers if r not in self._replanned_this_tick]
                    if not cached_movers:
                        continue
                    hold_rid = cached_movers[-1]
                    hold_robot = self.state.robots[hold_rid]
                    intents.wants_move[hold_rid] = False
                    intents.intended[hold_rid] = hold_robot.position
                    intents.kinematically_held.add(hold_rid)
                    held_positions.add(hold_robot.position)
                    stationary_positions.add(hold_robot.position)
                    intents.waited[hold_rid] = True
                    intents.blocked_held.add(hold_rid)
                    blocked_held_positions.add(hold_robot.position)
                    hold_robot.path = [hold_robot.position]
                    events.append(
                        DecisionEvent(
                            tick=self.state.tick,
                            category=EventCategory.YIELDING,
                            actors=[hold_rid],
                            reason=(
                                f"{hold_rid} onbellekli rotasinda {target} hucresinde cakisma "
                                f"riski olustugu icin bekledi ve onbellek rotasi kesildi."
                            ),
                        )
                    )
                    changed = True
                    break

            if not changed:
                moving_rids = sorted(rid for rid, is_moving in intents.wants_move.items() if is_moving)
                for idx, r1 in enumerate(moving_rids):
                    p1 = self.state.robots[r1].position
                    t1 = intents.intended[r1]
                    for r2 in moving_rids[idx + 1 :]:
                        p2 = self.state.robots[r2].position
                        t2 = intents.intended[r2]
                        if t1 == p2 and t2 == p1:
                            if r1 in self._replanned_this_tick and r2 in self._replanned_this_tick:
                                continue
                            hold_rid = r2 if r2 not in self._replanned_this_tick else r1
                            hold_robot = self.state.robots[hold_rid]
                            intents.wants_move[hold_rid] = False
                            intents.intended[hold_rid] = hold_robot.position
                            intents.kinematically_held.add(hold_rid)
                            held_positions.add(hold_robot.position)
                            stationary_positions.add(hold_robot.position)
                            intents.waited[hold_rid] = True
                            intents.blocked_held.add(hold_rid)
                            blocked_held_positions.add(hold_robot.position)
                            hold_robot.path = [hold_robot.position]
                            events.append(
                                DecisionEvent(
                                    tick=self.state.tick,
                                    category=EventCategory.YIELDING,
                                    actors=[hold_rid],
                                    reason=(
                                        f"{hold_rid} onbellekli rotasinda kenar takasi riski "
                                        f"olustugu icin bekledi ve onbellek rotasi kesildi."
                                    ),
                                )
                            )
                            changed = True
                            break
                    if changed:
                        break
        return events

    def _start_or_complete_action(
        self,
        robot: RobotState,
        order: Order,
        action_type: str,
        duration: int,
        intents: _StepIntents,
    ) -> Optional[DecisionEvent]:
        rid = robot.robot_id
        if duration <= 0:
            return (
                self._complete_pickup(robot, order)
                if action_type == "pickup"
                else self._complete_dropoff(robot, order, order.target_station_id)
            )
        if not intents.moved[rid]:
            intents.did_action[rid] = True
            if duration == 1:
                return (
                    self._complete_pickup(robot, order)
                    if action_type == "pickup"
                    else self._complete_dropoff(robot, order, order.target_station_id)
                )
            self._active_actions[rid] = (action_type, duration - 1)
            robot.remaining_action_ticks = duration - 1
            return None

        self._active_actions[rid] = (action_type, duration)
        robot.remaining_action_ticks = duration
        return None

    def _advance_robot_operations(
        self,
        robot: RobotState,
        intents: _StepIntents,
    ) -> list[DecisionEvent]:
        events: list[DecisionEvent] = []
        rid = robot.robot_id

        if rid in self._active_actions:
            action_type, rem = self._active_actions[rid]
            rem -= 1
            robot.remaining_action_ticks = max(0, rem)
            if rem <= 0:
                self._active_actions.pop(rid, None)
                if robot.active_order_id is not None:
                    order = self.state.orders[robot.active_order_id]
                    if action_type == "pickup":
                        events.append(self._complete_pickup(robot, order))
                    elif action_type == "dropoff":
                        events.append(
                            self._complete_dropoff(robot, order, order.target_station_id)
                        )
            else:
                self._active_actions[rid] = (action_type, rem)
            return events

        # Sarj istasyonu yakin kuyruk takibi (kenetlenme _stage_6_physical_advance icinde yapilir)
        if (
            robot.status == RobotStatus.MOVING_TO_CHARGE
            and robot.target_charging_station_id is not None
        ):
            c_station = self.state.stations.get(robot.target_charging_station_id)
            if (
                c_station is not None
                and c_station.is_full
                and intents.waited[rid]
                and _manhattan(robot.position, c_station.position) <= STATION_QUEUE_MAX_DISTANCE
                and rid not in c_station.queue
            ):
                c_station.queue.append(rid)

        # Raf yukleme ve hazirlama istasyonu teslim baslatma
        if robot.active_order_id is not None:
            order = self.state.orders[robot.active_order_id]
            if (
                robot.status == RobotStatus.MOVING_TO_PICKUP
                and robot.position == order.rack_node
            ):
                ev = self._start_or_complete_action(
                    robot, order, "pickup", self.config.pickup_duration_ticks, intents
                )
                if ev is not None:
                    events.append(ev)
            elif robot.status == RobotStatus.CARRYING:
                p_station = self.state.stations[order.target_station_id]
                if robot.position == p_station.position:
                    if rid in p_station.active_robots or not p_station.is_full:
                        if rid in p_station.queue:
                            p_station.queue.remove(rid)
                        if rid not in p_station.active_robots:
                            p_station.active_robots.append(rid)
                        ev = self._start_or_complete_action(
                            robot,
                            order,
                            "dropoff",
                            self.config.dropoff_duration_ticks,
                            intents,
                        )
                        if ev is not None:
                            events.append(ev)
                elif (
                    p_station.is_full
                    and intents.waited[rid]
                    and _manhattan(robot.position, p_station.position) <= STATION_QUEUE_MAX_DISTANCE
                    and rid not in p_station.queue
                ):
                    p_station.queue.append(rid)

        return events

    def _cleanup_stale_station_queues(self) -> None:
        for sid, station in self.state.stations.items():
            if station.queue:
                valid_queue: list[str] = []
                for rid in station.queue:
                    robot = self.state.robots.get(rid)
                    if robot is None or robot.status == RobotStatus.BROKEN:
                        continue
                    if station.station_type == CellType.CHARGING_STATION:
                        still_targeting = (
                            robot.status == RobotStatus.MOVING_TO_CHARGE
                            and robot.target_charging_station_id == sid
                        )
                    else:
                        order = (
                            self.state.orders.get(robot.active_order_id)
                            if robot.active_order_id is not None
                            else None
                        )
                        still_targeting = (
                            robot.status == RobotStatus.CARRYING
                            and order is not None
                            and order.target_station_id == sid
                        )
                    if still_targeting:
                        valid_queue.append(rid)
                station.queue = valid_queue

            if station.reservations:
                stale_res: list[str] = []
                for rid in station.reservations:
                    robot = self.state.robots.get(rid)
                    if robot is None or robot.status == RobotStatus.BROKEN:
                        stale_res.append(rid)
                        continue
                    if station.station_type == CellType.CHARGING_STATION:
                        still_reserved = (
                            robot.status == RobotStatus.MOVING_TO_CHARGE
                            and robot.target_charging_station_id == sid
                        )
                    else:
                        order = (
                            self.state.orders.get(robot.active_order_id)
                            if robot.active_order_id is not None
                            else None
                        )
                        still_reserved = (
                            robot.status in (RobotStatus.MOVING_TO_PICKUP, RobotStatus.CARRYING)
                            and order is not None
                            and order.target_station_id == sid
                        )
                    if not still_reserved:
                        stale_res.append(rid)
                for rid in stale_res:
                    station.reservations.pop(rid, None)

    def _consume_step_energy(
        self,
        robot: RobotState,
        intents: _StepIntents,
    ) -> float:
        rid = robot.robot_id
        base_drain = 0.0
        if intents.moved[rid]:
            base_drain += (
                self.config.step_battery_drain
                + self.config.load_energy_coeff * robot.load_weight
            )
        if intents.turned[rid]:
            base_drain += self.config.turn_battery_drain
        if intents.did_action[rid]:
            base_drain += self.config.action_battery_drain
        if not intents.moved[rid] and not intents.turned[rid] and not intents.did_action[rid]:
            base_drain += self.config.idle_battery_drain

        drain = self.energy_manager.compute_step_drain(
            robot=robot,
            moved=intents.moved[rid],
            turned=intents.turned[rid],
            did_action=intents.did_action[rid],
            default_drain=base_drain,
        )
        drain = max(0.0, float(drain))
        prev_soc = robot.battery_soc
        robot.battery_soc = max(0.0, prev_soc - drain)
        actual_drain = max(0.0, prev_soc - robot.battery_soc)
        robot.total_energy_consumed += actual_drain
        return actual_drain

    def _will_start_stationary_action(
        self,
        robot: RobotState,
        intents: _StepIntents,
    ) -> bool:
        rid = robot.robot_id
        if rid in self._active_actions or intents.moved[rid] or robot.active_order_id is None:
            return False
        order = self.state.orders[robot.active_order_id]
        if (
            robot.status == RobotStatus.MOVING_TO_PICKUP
            and robot.position == order.rack_node
            and self.config.pickup_duration_ticks > 0
        ):
            return True
        if robot.status == RobotStatus.CARRYING:
            p_station = self.state.stations[order.target_station_id]
            if (
                robot.position == p_station.position
                and (rid in p_station.active_robots or not p_station.is_full)
                and self.config.dropoff_duration_ticks > 0
            ):
                return True
        return False

    def _stage_6_physical_advance(self) -> list[DecisionEvent]:
        intents = self._plan_kinematic_intents()
        events = self._resolve_cascade_holds(intents)

        for rid, robot in self.state.robots.items():
            if robot.status == RobotStatus.BROKEN or intents.was_charging[rid]:
                continue

            if intents.wants_move[rid]:
                next_pos = intents.intended[rid]
                req_dir = _direction_between(robot.position, next_pos)
                if req_dir is not None:
                    robot.orientation = req_dir
                robot.position = next_pos
                robot.path = robot.path[1:]
                intents.moved[rid] = True
                robot.total_distance += 1
                robot.total_load_distance = round(
                    robot.total_load_distance + robot.load_weight, 4
                )
                self._cell_visits[robot.position] = (
                    self._cell_visits.get(robot.position, 0) + 1
                )
            elif intents.pop_wait_path[rid] and len(robot.path) >= 2:
                robot.path = robot.path[1:]

            if intents.waited[rid] and robot.status in ACTIVE_WAIT_STATUSES:
                robot.wait_ticks += 1
                self._cell_waits[robot.position] = (
                    self._cell_waits.get(robot.position, 0) + 1
                )

            if self._will_start_stationary_action(robot, intents):
                intents.did_action[rid] = True

            # Musait sarj pedine ulasan robotun kenetlenme kontrolu
            docking_station = None
            if (
                rid not in self._active_actions
                and robot.status == RobotStatus.MOVING_TO_CHARGE
                and robot.target_charging_station_id is not None
            ):
                c_station = self.state.stations.get(robot.target_charging_station_id)
                if (
                    c_station is not None
                    and robot.position == c_station.position
                    and (rid in c_station.active_robots or not c_station.is_full)
                ):
                    docking_station = c_station

            # Enerji tuketimi islem tamamlamadan once uygulanir (yetersiz pille teslim/yukleme onlenir)
            self._consume_step_energy(robot, intents)

            if docking_station is not None:
                if rid not in docking_station.active_robots:
                    docking_station.active_robots.append(rid)
                if rid in docking_station.queue:
                    docking_station.queue.remove(rid)
                docking_station.reservations.pop(rid, None)
                robot.status = RobotStatus.CHARGING
                if robot.battery_soc <= 0.0:
                    robot.battery_soc = 0.01
                continue

            if robot.battery_soc <= 0.0:
                events.append(self._mark_battery_depleted(robot))
                continue

            events.extend(self._advance_robot_operations(robot, intents))

        self._cleanup_stale_station_queues()
        return events

    @staticmethod
    def _jain_index(values: list[float]) -> float:
        if not values:
            return 0.0
        sum_x = sum(values)
        sum_x2 = sum(x * x for x in values)
        if sum_x <= 0.0 or sum_x2 <= 0.0:
            return 0.0
        return (sum_x * sum_x) / (len(values) * sum_x2)

    def build_kpi_summary(self) -> dict[str, Any]:
        """Raporlama ve canli arayuz icin standart KPI sozlugu uretir."""
        completed_orders = [
            o for o in self.state.orders.values() if o.status == OrderStatus.COMPLETED
        ]
        uncompleted_orders = [
            o
            for o in self.state.orders.values()
            if o.status != OrderStatus.COMPLETED and o.arrival_time <= self.state.tick
        ]
        n_completed = len(completed_orders)
        makespan = max((o.completion_time or 0) for o in completed_orders) if completed_orders else 0
        total_tardiness = sum(
            max(0, (o.completion_time or 0) - o.due_time) for o in completed_orders
        )
        mean_tardiness = total_tardiness / n_completed if n_completed > 0 else 0.0
        overdue_active_orders = sum(
            1 for o in uncompleted_orders if self.state.tick > o.due_time
        )
        uncompleted_tardiness = sum(
            max(0, self.state.tick - o.due_time) for o in uncompleted_orders
        )
        throughput_per_1000 = (
            (n_completed / self.state.tick) * 1000.0 if self.state.tick > 0 else 0.0
        )

        total_wait = sum(r.wait_ticks for r in self.state.robots.values())
        denom = max(1, len(self.state.robots) * max(1, self.state.tick))
        wait_ratio = total_wait / denom

        total_energy_pct = sum(r.total_energy_consumed for r in self.state.robots.values())
        wh_per_pct = self.config.battery_capacity_wh / 100.0
        total_energy_wh = total_energy_pct * wh_per_pct

        jain_fairness = self._jain_index(
            [float(r.completed_orders) for r in self.state.robots.values()]
        )
        jain_fairness_load_distance = self._jain_index(
            [float(r.total_load_distance) for r in self.state.robots.values()]
        )
        total_distance = sum(r.total_distance for r in self.state.robots.values())
        total_load_distance = sum(r.total_load_distance for r in self.state.robots.values())
        reassigned_orders = sum(o.reassignment_count for o in self.state.orders.values())

        latency_summary = self.latency_tracker.summary_ms()
        latency_summary["allocation"] = self.allocation_latency_tracker.summary_ms()
        latency_summary["path_planning"] = self.path_planning_latency_tracker.summary_ms()

        energy_per_order_pct = round(total_energy_pct / n_completed, 3) if n_completed > 0 else 0.0
        return {
            "tick": self.state.tick,
            "completed_orders": n_completed,
            "total_orders": len(self.state.orders),
            "makespan": makespan,
            "throughput_per_1000": round(throughput_per_1000, 3),
            "total_tardiness": total_tardiness,
            "mean_tardiness": round(mean_tardiness, 3),
            "overdue_active_orders": overdue_active_orders,
            "uncompleted_tardiness": uncompleted_tardiness,
            "reassigned_orders": reassigned_orders,
            "wait_ratio": round(wait_ratio, 4),
            "total_distance": total_distance,
            "total_load_distance": round(total_load_distance, 3),
            "total_energy": round(total_energy_pct, 3),
            "total_energy_pct": round(total_energy_pct, 3),
            "energy_per_order": energy_per_order_pct,
            "energy_per_order_pct": energy_per_order_pct,
            "total_energy_wh": round(total_energy_wh, 3),
            "energy_per_order_wh": round(total_energy_wh / n_completed, 3) if n_completed > 0 else 0.0,
            "jain_fairness_index": round(jain_fairness, 4),
            "jain_fairness_load_distance": round(jain_fairness_load_distance, 4),
            "deadlock_count": self._deadlock_count,
            "battery_depletion_count": self._battery_depletion_count,
            "latency_ms": latency_summary,
        }

    def get_congestion_heatmap(self) -> dict[str, Any]:
        """Rol 5 canli koridor yogunluk isi haritasi icin gecis ve bekleme sayaclari."""
        return {
            "visits": [[x, y, c] for (x, y), c in sorted(self._cell_visits.items()) if c > 0],
            "waits": [[x, y, c] for (x, y), c in sorted(self._cell_waits.items()) if c > 0],
        }

    def get_static_map_payload(self) -> dict[str, Any]:
        """WebSocket acilisinda tek sefer gonderilebilecek statik depo harita verisi."""
        wh = self.state.warehouse
        return {
            "name": wh.name,
            "width": wh.width,
            "height": wh.height,
            "cells": [
                [wh.cells[(x, y)].value for x in range(wh.width)]
                for y in range(wh.height)
            ],
        }

    def to_snapshot(self, include_static_map: bool = True) -> dict[str, Any]:
        """Rol 5 (FastAPI + WebSocket) icin JSON-uyumlu anlik durum veya delta fotografi."""
        status_counts = {s.value: 0 for s in OrderStatus}
        for o in self.state.orders.values():
            status_counts[o.status.value] += 1

        wh = self.state.warehouse
        warehouse_payload: dict[str, Any] = (
            self.get_static_map_payload()
            if include_static_map
            else {"name": wh.name, "width": wh.width, "height": wh.height}
        )

        pending_events: list[DecisionEvent] = list(self._external_events)
        if isinstance(self.fault_injector, FaultInjector):
            pending_events.extend(self.fault_injector.get_pending_manual_events())
        snapshot_events = list(self._last_tick_events) + pending_events

        return {
            "tick": self.state.tick,
            "enable_turn_penalty": self.state.enable_turn_penalty,
            "warehouse": warehouse_payload,
            "blocked_cells": [[x, y] for (x, y) in sorted(self.state.blocked_cells)],
            "robots": [
                {
                    "id": r.robot_id,
                    "x": r.position[0],
                    "y": r.position[1],
                    "orientation": r.orientation.name,
                    "status": r.status.value,
                    "battery_soc": round(r.battery_soc, 2),
                    "load_weight": r.load_weight,
                    "active_order_id": r.active_order_id,
                    "target_charging_station_id": r.target_charging_station_id,
                    "is_degraded": r.is_degraded,
                    "remaining_action_ticks": r.remaining_action_ticks,
                    "path": [[p[0], p[1]] for p in r.path],
                }
                for r in self.state.robots.values()
            ],
            "stations": [
                {
                    "id": s.station_id,
                    "type": s.station_type.value,
                    "x": s.position[0],
                    "y": s.position[1],
                    "capacity": s.capacity,
                    "active_robots": list(s.active_robots),
                    "reservations": dict(s.reservations),
                    "queue": list(s.queue),
                }
                for s in self.state.stations.values()
            ],
            "orders_summary": status_counts,
            "events": [
                {
                    "tick": e.tick,
                    "category": e.category.value,
                    "actors": list(e.actors),
                    "reason": e.reason,
                    "cost_delta": e.cost_delta,
                    "metadata": dict(e.metadata),
                }
                for e in snapshot_events
            ],
            "kpis": self.build_kpi_summary(),
        }
