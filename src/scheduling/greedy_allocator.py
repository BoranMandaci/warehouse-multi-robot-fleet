from math import inf

from src.core.interfaces import BaseTaskAllocator
from src.core.models import DecisionEvent, EventCategory
from src.scheduling.assignment_costs import AssignmentCosts, eligible_robots, pending_orders


def allocation_event(tick, strategy, order_id, robot_id, score):
    return DecisionEvent(tick, EventCategory.ALLOCATION, [robot_id, order_id],
                         f'{strategy}: assigned {order_id} to {robot_id}',
                         metadata={'strategy': strategy, 'score': score,
                                   'order_id': order_id, 'robot_id': robot_id})


class GreedyAllocator(BaseTaskAllocator):
    def allocate(self, state, orders, cost_fn=None):
        robots = eligible_robots(state)
        costs = AssignmentCosts(state, cost_fn)
        assignments = {}
        events = []
        for order in pending_orders(state, orders):
            if not robots:
                break
            score, index = min((costs(robot, order), index) for index, robot in enumerate(robots))
            if score == inf:
                continue
            robot_id = robots.pop(index).robot_id
            assignments[order.order_id] = robot_id
            events.append(allocation_event(state.tick, 'greedy', order.order_id, robot_id, score))
        return assignments, events
