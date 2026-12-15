from dataclasses import dataclass
from math import inf, isfinite
from typing import Mapping, Protocol

from src.core.interfaces import AssignmentTravelEstimate, BaseTaskAllocator
from src.core.models import Order, RobotState, SimulationState


class CongestionEstimator(Protocol):
    def estimate_ticks(self, state: SimulationState, robot: RobotState, order: Order,
                       tentative: Mapping[str, str]) -> float: ...


@dataclass(frozen=True)
class EnergyQuote:
    task_soc: float
    charger_wait_ticks: float
    can_accept: bool


class CoupledAllocator(BaseTaskAllocator):
    def __init__(self, allocator, estimator: CongestionEstimator, energy_quote, *,
                 congestion_threshold_ticks, min_improvement, energy_weight, queue_weight):
        values = congestion_threshold_ticks, min_improvement, energy_weight, queue_weight
        if any(not isfinite(v) or v < 0 for v in values):
            raise ValueError('Coupled configuration values must be finite and nonnegative')
        self.allocator, self.estimator, self.energy_quote = allocator, estimator, energy_quote
        self.threshold, self.improvement, self.energy_weight, self.queue_weight = values
        self.estimate_assignment = getattr(estimator, 'estimate_assignment', None)

    def pair_cost(self, robot, order, state, proposal=None):
        tentative = proposal or {}
        if self.estimate_assignment is None:
            ticks = self.estimator.estimate_ticks(state, robot, order, tentative)
            estimate = AssignmentTravelEstimate(ticks, ticks)
        else:
            estimate = self.estimate_assignment(state, robot, order, tentative)
        if not isfinite(estimate.routing_cost) or not isfinite(estimate.elapsed_ticks):
            return inf
        quote = self.energy_quote(state, robot, order, estimate.elapsed_ticks)
        if not quote.can_accept:
            return inf
        return estimate.routing_cost + self.energy_weight * quote.task_soc + self.queue_weight * quote.charger_wait_ticks

    def allocate(self, state, orders, cost_fn=None):
        def score(proposal):
            def pair(robot, order, state):
                if cost_fn is not None and cost_fn(robot, order, state) == inf:
                    return inf
                return self.pair_cost(robot, order, state, proposal)
            return pair

        def admitted(proposal, events):
            while True:
                pair = score(proposal)
                prices = {oid: pair(state.robots[rid], by_id[oid], state) for oid, rid in proposal.items()}
                if all(isfinite(price) for price in prices.values()):
                    break
                proposal = {oid: rid for oid, rid in proposal.items() if isfinite(prices[oid])}
            return proposal, [event for event in events if event.metadata.get('order_id') in proposal], sum(prices.values())

        by_id = {order.order_id: order for order in orders}
        initial, events = self.allocator.allocate(state, orders, score({}))
        retained, retained_events, baseline = admitted(initial, events)
        travel = self.estimator.estimate_ticks
        if len(retained) == len(initial) and not any(
            travel(state, state.robots[rid], by_id[oid], initial)
            - travel(state, state.robots[rid], by_id[oid], {}) > self.threshold
            for oid, rid in initial.items()
        ):
            return retained, retained_events
        revised, revised_events = self.allocator.allocate(state, orders, score(initial))
        revised, revised_events, candidate = admitted(revised, revised_events)
        if len(revised) > len(retained) or (len(revised) == len(retained)
                and candidate < baseline and baseline - candidate >= self.improvement):
            return revised, revised_events
        return retained, retained_events
