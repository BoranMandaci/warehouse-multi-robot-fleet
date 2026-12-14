import numpy as np
from scipy.optimize import linear_sum_assignment

from src.core.interfaces import BaseTaskAllocator
from src.scheduling.assignment_costs import AssignmentCosts, eligible_robots, pending_orders
from src.scheduling.greedy_allocator import allocation_event


class HungarianAllocator(BaseTaskAllocator):
    def __init__(self, batch_window_ticks: int):
        if type(batch_window_ticks) is not int or batch_window_ticks < 1:
            raise ValueError('batch_window_ticks must be a positive integer')
        self.batch_window_ticks = batch_window_ticks

    def allocate(self, state, orders, cost_fn=None):
        if state.tick % self.batch_window_ticks:
            return {}, []
        robots = eligible_robots(state)
        orders = sorted(pending_orders(state, orders), key=lambda order: order.order_id)
        if not robots or not orders:
            return {}, []
        costs = AssignmentCosts(state, cost_fn)
        scores = np.array([[costs(robot, order) for order in orders] for robot in robots])
        if not np.isfinite(scores).any():
            return {}, []
        scale = max(1.0, scores[np.isfinite(scores)].max())
        matrix = np.full((len(robots), len(orders) + len(robots)), len(robots) + 1.0)
        matrix[:, :len(orders)] = scores / scale
        assignments = {}
        events = []
        rows, columns = linear_sum_assignment(matrix)
        for row, column in zip(rows, columns):
            if column >= len(orders):
                continue
            oid, rid = orders[column].order_id, robots[row].robot_id
            assignments[oid] = rid
            events.append(allocation_event(state.tick, 'hungarian', oid, rid, float(scores[row, column])))
        return assignments, events
