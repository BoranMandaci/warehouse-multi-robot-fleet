from heapq import heappop, heappush
from math import inf, isnan

from src.core.models import CellType, OrderStatus, RobotStatus


def _distances(state, start):
    distances = {start: 0.0}
    queue = [(0.0, start)]
    while queue:
        cost, position = heappop(queue)
        if cost != distances[position]:
            continue
        for neighbor, weight in state.warehouse.adjacency.get(position, {}).items():
            if not state.is_cell_traversable(neighbor):
                continue
            candidate = cost + weight
            if candidate < distances.get(neighbor, inf):
                distances[neighbor] = candidate
                heappush(queue, (candidate, neighbor))
    return distances


def directed_distance(state, start, goal):
    if not state.is_cell_traversable(goal):
        return inf
    return _distances(state, start).get(goal, inf)


def eligible_robots(state):
    return sorted((robot for robot in state.robots.values()
                   if robot.status == RobotStatus.IDLE and not robot.is_degraded
                   and robot.active_order_id is None
                   and robot.target_charging_station_id is None), key=lambda robot: robot.robot_id)


def pending_orders(state, orders):
    return sorted((order for order in orders if order.status == OrderStatus.PENDING
                   and order.arrival_time <= state.tick),
                  key=lambda order: (-order.priority, order.due_time, order.arrival_time, order.order_id))


class AssignmentCosts:
    def __init__(self, state, cost_fn):
        self.state = state
        self.cost_fn = cost_fn
        self.cache = {}

    def distance(self, start, goal):
        if not self.state.is_cell_traversable(goal):
            return inf
        if start not in self.cache:
            self.cache[start] = _distances(self.state, start)
        return self.cache[start].get(goal, inf)

    def __call__(self, robot, order):
        station = self.state.stations.get(order.target_station_id)
        if station is None or station.station_type != CellType.PICKING_STATION:
            return inf
        if self.distance(order.rack_node, station.position) == inf:
            return inf
        distance = self.distance(robot.position, order.rack_node)
        if distance == inf or self.cost_fn is None:
            return distance
        cost = self.cost_fn(robot, order, self.state)
        if isnan(cost) or cost < 0:
            raise ValueError('Assignment cost must be nonnegative and not NaN')
        return cost
