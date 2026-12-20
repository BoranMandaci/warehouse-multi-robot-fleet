from dataclasses import dataclass
from math import inf

from src.core.models import DecisionEvent, EventCategory, OrderStatus, RobotStatus, SimulationState
from src.scheduling.assignment_costs import AssignmentCosts, eligible_robots


def _admission_cost_fn(task_allocator, allocation_cost_fn, tentative_handovers=None):
    """Tahsisci (allocator) `pair_cost` destekliyorsa onun skorunu kullanir.

    Somut `CoupledAllocator` sinifina `isinstance` ile bagli kalmak yerine
    protokol (duck-typing) tabanli denetim yapar; boylece bu modul herhangi
    bir Rol 3 tahsis uygulamasina somut olarak baglanmaz.
    """
    pair_cost = getattr(task_allocator, 'pair_cost', None)
    if not callable(pair_cost):
        return allocation_cost_fn

    def admission(robot, order, state):
        if allocation_cost_fn is not None and allocation_cost_fn(robot, order, state) == inf:
            return inf
        tentative = dict(tentative_handovers or {})
        tentative[order.order_id] = robot.robot_id
        return pair_cost(robot, order, state, tentative)

    return admission


@dataclass(frozen=True)
class HandoverRequest:
    source_robot_id: str
    order_id: str
    reason: str


class ContingencyHandler:
    def __init__(self, degraded_after_ticks: int):
        if type(degraded_after_ticks) is not int or degraded_after_ticks < 1:
            raise ValueError('degraded_after_ticks must be a positive integer')
        self.degraded_after_ticks = degraded_after_ticks
        self._since: dict[str, int] = {}

    def propose(self, state: SimulationState) -> list[HandoverRequest]:
        self._since = {rid: self._since.get(rid, state.tick) for rid, robot in state.robots.items()
                       if robot.is_degraded}
        requests = []
        for rid, robot in sorted(state.robots.items()):
            if robot.active_order_id is None:
                continue
            if robot.status == RobotStatus.BROKEN:
                requests.append(HandoverRequest(rid, robot.active_order_id, 'breakdown'))
            elif rid in self._since and state.tick - self._since[rid] + 1 >= self.degraded_after_ticks:
                requests.append(HandoverRequest(rid, robot.active_order_id, 'prolonged degradation'))
        return requests

    def resolve(self, state, task_allocator, allocation_cost_fn, is_mid_action, reclaim):
        """Rol 1 motorunun delege ettigi tam devri (handover) cozumleme kancasi.

        Hangi siparislerin devredilecegini (propose) ve adaylarin nasil
        skorlanip yeniden atanacagini (maliyet/uygunluk) tek bir strateji
        noktasinda toplar. Rol 1 motoru (`SimulationEngine`) bu metodu yalnizca
        enjekte edilen `handover_policy` uzerinden cagirir; Rol 3'un somut
        maliyet/tahsis siniflarini (`AssignmentCosts`, `CoupledAllocator` vb.)
        dogrudan bilmek zorunda kalmaz.

        `is_mid_action(robot_id)`: robotun motorun o anki tur icinde zaten bir
        eylemde oldugunu bildiren Rol 1 geri cagirisi (callback).
        `reclaim(robot, order)`: siparisi havuza geri alan Rol 1 geri cagirisi.
        """
        events: list[DecisionEvent] = []
        tentative_handovers: dict[str, str] = {}
        costs = AssignmentCosts(
            state,
            _admission_cost_fn(task_allocator, allocation_cost_fn, tentative_handovers),
        )
        requests = self.propose(state)
        for request in sorted(requests, key=lambda item: (-state.orders[item.order_id].priority,
                                                           state.orders[item.order_id].due_time, item.order_id)):
            source, order = state.robots[request.source_robot_id], state.orders[request.order_id]
            carrying = order.status == OrderStatus.PICKED_UP
            if order.status not in (OrderStatus.ASSIGNED, OrderStatus.PICKED_UP):
                continue
            if source.status != RobotStatus.BROKEN and carrying and is_mid_action(source.robot_id):
                continue
            candidates = []
            for robot in eligible_robots(state):
                score = costs(robot, order)
                if score < inf:
                    candidates.append((0, score, robot.robot_id, None))
            if not candidates:
                for robot in state.robots.values():
                    incumbent = state.orders.get(robot.active_order_id)
                    if (robot.status == RobotStatus.MOVING_TO_PICKUP and not robot.is_degraded
                            and robot.robot_id != source.robot_id
                            and not is_mid_action(robot.robot_id) and incumbent is not None
                            and incumbent.status == OrderStatus.ASSIGNED and incumbent.priority < order.priority):
                        score = costs(robot, order)
                        if score < inf:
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
                        state.release_robot_from_stations(replacement_id)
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
