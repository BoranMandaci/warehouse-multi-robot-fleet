from math import inf, nan

import pytest

from src.core.models import (
    CellType, EventCategory, Order, OrderStatus, RobotState, RobotStatus,
    SimulationState, StationState, WarehouseGraph,
)
from src.scheduling.auction_cbba import CbbaAllocator


def _state(robot_ids, order_ids):
    rack, station = (0, 0), (1, 0)
    warehouse = WarehouseGraph('auction', 2, 1,
        {rack: CellType.RACK, station: CellType.PICKING_STATION},
        {rack: {station: 1}, station: {rack: 1}})
    robots = {robot_id: RobotState(robot_id, station) for robot_id in robot_ids}
    orders = {order_id: Order(order_id, 0, 10, 1, rack, 'P', 1) for order_id in order_ids}
    return SimulationState(4, warehouse, robots, orders,
                           {'P': StationState('P', CellType.PICKING_STATION, station)})


def _contention_cost(robot, order, _state):
    return {('A', 'x'): 2, ('A', 'y'): 3,
            ('B', 'x'): 1, ('B', 'z'): 5,
            ('C', 'y'): 4, ('C', 'z'): 6}.get((robot.robot_id, order.order_id), inf)


def test_cbba_releases_suffix_and_rebids():
    state = _state('ABC', 'xyz')
    assignments, events = CbbaAllocator(2, 8, 0, 0).allocate(
        state, list(state.orders.values()), _contention_cost,
    )
    assert assignments == {'x': 'B', 'y': 'A'}
    assert len(events) == 2  # B's retained suffix z is not a live assignment.
    assert all(not robot.planned_order_queue for robot in state.robots.values())
    assert all(order.status == OrderStatus.PENDING for order in state.orders.values())


def test_round_limit_never_dispatches_unconfirmed_winners():
    state = _state('ABC', 'xyz')
    assignments, events = CbbaAllocator(2, 1, 0, 0).allocate(
        state, list(state.orders.values()), _contention_cost,
    )
    # A's winning bid for y depended on x, which B won in the first exchange.
    assert assignments == {'x': 'B'}
    assert len(events) == 1
    assert events[0].category == EventCategory.ALLOCATION
    assert events[0].tick == 4
    assert events[0].actors == ['B', 'x']
    assert events[0].metadata == {'strategy': 'cbba', 'score': 1, 'order_id': 'x', 'robot_id': 'B'}


def test_cbba_breaks_bid_ties_independently_of_input_order():
    allocator = CbbaAllocator(1, 8, 0, 0)
    forward = _state('AB', 'xy')
    reversed_ = _state('BA', 'yx')
    expected = {'x': 'A', 'y': 'B'}
    assert allocator.allocate(forward, list(forward.orders.values()))[0] == expected
    assert allocator.allocate(reversed_, list(reversed_.orders.values()))[0] == expected


def test_cbba_bundle_capacity_limits_speculative_wins():
    state = _state('AB', 'xy')
    orders = list(state.orders.values())
    assert CbbaAllocator(1, 8, 0, 0).allocate(state, orders)[0] == {'x': 'A', 'y': 'B'}
    assert CbbaAllocator(2, 8, 0, 0).allocate(state, orders)[0] == {'x': 'A'}


def test_cbba_dispatches_the_cheapest_insertion_at_the_route_head():
    state = _state('A', 'xy')
    start, near, far, station = [(i, 0) for i in range(4)]
    state.warehouse = WarehouseGraph('insertion', 4, 1,
        {start: CellType.AISLE, near: CellType.RACK, far: CellType.RACK,
         station: CellType.PICKING_STATION},
        {start: {near: 1}, near: {start: 1, far: 1}, far: {near: 1, station: 1},
         station: {far: 1}})
    state.stations['P'].position = station
    state.robots['A'].position = start
    state.orders['x'].rack_node = far
    state.orders['y'].rack_node = near

    def cost(_robot, order, _state):
        return {'x': 1, 'y': 2}[order.order_id]

    orders = list(state.orders.values())
    assert CbbaAllocator(1, 8, 0, 0).allocate(state, orders, cost)[0] == {'x': 'A'}
    assert CbbaAllocator(2, 8, 0, 0).allocate(state, orders, cost)[0] == {'y': 'A'}


@pytest.mark.parametrize(('queue_weight', 'battery_weight', 'queue', 'soc'), [
    (2, 0, ['queued'], 100),
    (0, 1, [], 98),
])
def test_cbba_penalizes_queue_and_battery(queue_weight, battery_weight, queue, soc):
    state = _state('AB', 'x')
    state.robots['A'].planned_order_queue = queue.copy()
    state.robots['A'].battery_soc = soc

    def cost(robot, _order, _state):
        return {'A': 1, 'B': 2}[robot.robot_id]

    orders = list(state.orders.values())
    assert CbbaAllocator(2, 8, 0, 0).allocate(state, orders, cost)[0] == {'x': 'A'}
    assert CbbaAllocator(2, 8, queue_weight, battery_weight).allocate(state, orders, cost)[0] == {'x': 'B'}
    assert state.robots['A'].planned_order_queue == queue


def test_cbba_filters_ineligible_robots_and_orders():
    state = _state('ABCDEFG', 'vwxyz')
    state.robots['A'].status = RobotStatus.BROKEN
    state.robots['B'].is_degraded = True
    state.robots['C'].active_order_id = 'active'
    state.robots['D'].target_charging_station_id = 'charger'
    state.robots['F'].position = (2, 0)  # No directed route to the rack.
    state.orders['v'].arrival_time = 5
    state.orders['w'].status = OrderStatus.ASSIGNED
    state.orders['x'].target_station_id = 'missing'

    def cost(robot, order, _state):
        return inf if robot.robot_id == 'G' or order.order_id == 'z' else 1

    assignments, events = CbbaAllocator(2, 8, 0, 0).allocate(state, list(state.orders.values()), cost)
    assert assignments == {'y': 'E'}
    assert [event.actors for event in events] == [['E', 'y']]


@pytest.mark.parametrize('cost', [-1, nan])
def test_cbba_rejects_invalid_costs(cost):
    state = _state('A', 'x')
    with pytest.raises(ValueError, match='Assignment cost'):
        CbbaAllocator(2, 8, 0, 0).allocate(state, list(state.orders.values()), lambda *_: cost)
