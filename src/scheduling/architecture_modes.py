from dataclasses import dataclass
from math import inf, isfinite
from typing import Mapping, Protocol

from src.core.interfaces import BaseTaskAllocator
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

    def allocate(self, state, orders, cost_fn=None):
        def travel(robot, order, proposal):
            return self.estimator.estimate_ticks(state, robot, order, proposal)

        def score(proposal):
            def pair(robot, order, state):
                ticks = travel(robot, order, proposal)
                if ticks == inf or (cost_fn is not None and cost_fn(robot, order, state) == inf):
                    return inf
                quote = self.energy_quote(state, robot, order, ticks)
                if not quote.can_accept:
                    return inf
                return ticks + self.energy_weight * quote.task_soc + self.queue_weight * quote.charger_wait_ticks
            return pair

        initial, events = self.allocator.allocate(state, orders, score({}))
        if not any(travel(state.robots[rid], state.orders[oid], initial)
                   - travel(state.robots[rid], state.orders[oid], {}) > self.threshold
                   for oid, rid in initial.items()):
            return initial, events
        revised, revised_events = self.allocator.allocate(state, orders, score(initial))
        if len(revised) < len(initial) or revised == initial:
            return initial, events

        def total(proposal):
            pair = score(proposal)
            return sum(pair(state.robots[rid], state.orders[oid], state) for oid, rid in proposal.items())

        baseline, candidate = total(initial), total(revised)
        if isfinite(candidate) and (len(revised) > len(initial)
                                    or (candidate < baseline and baseline - candidate >= self.improvement)):
            return revised, revised_events
        return initial, events
