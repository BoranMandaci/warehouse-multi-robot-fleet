from math import inf, isfinite

from src.core.interfaces import BaseTaskAllocator
from src.scheduling.assignment_costs import AssignmentCosts, eligible_robots, pending_orders
from src.scheduling.greedy_allocator import allocation_event


class CbbaAllocator(BaseTaskAllocator):
    """Synchronous CBBA over a fully connected simulated fleet."""

    def __init__(self, bundle_size: int, max_rounds: int, queue_weight: float, battery_weight: float):
        if bundle_size < 1 or max_rounds < 1:
            raise ValueError('CBBA bundle size and round limit must be positive')
        if any(not isfinite(value) or value < 0 for value in (queue_weight, battery_weight)):
            raise ValueError('CBBA weights must be finite and nonnegative')
        self.bundle_size = bundle_size
        self.max_rounds = max_rounds
        self.queue_weight = queue_weight
        self.battery_weight = battery_weight

    def allocate(self, state, orders, cost_fn=None):
        robots = eligible_robots(state)
        orders = {order.order_id: order for order in pending_orders(state, orders)}
        costs = AssignmentCosts(state, cost_fn)
        stops = {oid: state.stations[order.target_station_id].position
                 for oid, order in orders.items() if order.target_station_id in state.stations}
        bundles = {robot.robot_id: {} for robot in robots}
        routes = {robot.robot_id: [] for robot in robots}
        winners = {}
        for _ in range(self.max_rounds):
            previous = winners
            proposals = {}
            for robot in robots:
                rid = robot.robot_id
                bundle, route = bundles[rid], routes[rid]
                penalty = (self.queue_weight * len(robot.planned_order_queue)
                           + self.battery_weight * (100 - robot.battery_soc))
                while len(bundle) < self.bundle_size:
                    best = (inf, '', 0)
                    for oid, order in orders.items():
                        if oid in bundle:
                            continue
                        base = costs(robot, order)
                        if not isfinite(base):
                            continue
                        direct = costs.distance(robot.position, order.rack_node)
                        for i in range(len(route) + 1):
                            start = stops[route[i - 1]] if i else robot.position
                            extra = costs.distance(start, order.rack_node) - direct
                            if i < len(route):
                                next_rack = orders[route[i]].rack_node
                                extra += costs.distance(stops[oid], next_rack) - costs.distance(start, next_rack)
                            if not isfinite(extra):
                                continue
                            score = max(0.0, base + penalty + extra)
                            if isfinite(score) and (score, rid) < previous.get(oid, (inf, '')):
                                best = min(best, (score, oid, -i))
                    score, oid, reverse_index = best
                    if not isfinite(score):
                        break
                    bundle[oid] = score
                    route.insert(-reverse_index, oid)
                for oid, score in bundle.items():
                    proposals[oid] = min(proposals.get(oid, (inf, '')), (score, rid))
            winners = {}
            for rid, bundle in bundles.items():
                lost = False
                for oid in tuple(bundle):
                    lost |= proposals[oid][1] != rid
                    if lost:
                        del bundle[oid]
                        routes[rid].remove(oid)
                    else:
                        winners[oid] = proposals[oid]
            if winners == previous:
                break
        assignments = {}
        events = []
        for rid, route in routes.items():
            if route:
                oid = route[0]
                assignments[oid] = rid
                events.append(allocation_event(state.tick, 'cbba', oid, rid, winners[oid][0]))
        return assignments, events
