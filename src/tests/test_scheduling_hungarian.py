from math import inf

import pytest

from src.core.models import (
    CellType,
    EventCategory,
    Order,
    OrderStatus,
    RobotState,
    RobotStatus,
    SimulationState,
    StationState,
    WarehouseGraph,
)
from src.scheduling.hungarian_allocator import HungarianAllocator


def _state(robot_ids, order_ids, *, tick=4):
    aisle, rack, station = (0, 0), (1, 0), (2, 0)
    warehouse = WarehouseGraph(
        'batch', 3, 1,
        {aisle: CellType.AISLE, rack: CellType.RACK, station: CellType.PICKING_STATION},
        {aisle: {rack: 1}, rack: {station: 1}, station: {}},
    )
    return SimulationState(
        tick, warehouse,
        {rid: RobotState(rid, aisle) for rid in robot_ids},
        {oid: Order(oid, 0, 10, 1, rack, 'P', 1) for oid in order_ids},
        {'P': StationState('P', CellType.PICKING_STATION, station)},
    )


def _commit(state, order_id, robot_id):
    order, robot = state.orders[order_id], state.robots[robot_id]
    order.status = OrderStatus.ASSIGNED
    order.assigned_robot_id = robot_id
    robot.status = RobotStatus.MOVING_TO_PICKUP
    robot.active_order_id = order_id


def test_hungarian_minimizes_total_cost_and_reports_original_scores():
    state = _state(['r1', 'r2'], ['a', 'b'])
    costs = {('r1', 'a'): 1, ('r1', 'b'): 2, ('r2', 'a'): 2, ('r2', 'b'): 100}
    assignments, events = HungarianAllocator(4).allocate(
        state, list(state.orders.values()), lambda r, o, _: costs[r.robot_id, o.order_id],
    )

    assert assignments == {'b': 'r1', 'a': 'r2'}
    assert len(events) == 2
    assert [event.metadata for event in events] == [
        {'strategy': 'hungarian', 'order_id': 'b', 'robot_id': 'r1', 'score': 2},
        {'strategy': 'hungarian', 'order_id': 'a', 'robot_id': 'r2', 'score': 2},
    ]
    assert [(event.tick, event.category, event.actors) for event in events] == [
        (4, EventCategory.ALLOCATION, ['r1', 'b']),
        (4, EventCategory.ALLOCATION, ['r2', 'a']),
    ]


@pytest.mark.parametrize(('robot_ids', 'order_ids'), [
    (['r1', 'r2', 'r3'], ['a', 'b', 'c', 'd']),
    (['r1', 'r2', 'r3', 'r4'], ['a', 'b', 'c']),
])
def test_hungarian_matches_maximum_feasible_cardinality(robot_ids, order_ids):
    state = _state(robot_ids, order_ids)
    costs = {('r1', 'a'): 0, ('r1', 'b'): 1e20, ('r2', 'a'): 1}
    assignments, events = HungarianAllocator(4).allocate(
        state, list(state.orders.values()),
        lambda r, o, _: costs.get((r.robot_id, o.order_id), inf),
    )

    assert assignments == {'b': 'r1', 'a': 'r2'}
    assert len(events) == 2


def test_hungarian_emits_nothing_when_all_pairs_are_forbidden():
    state = _state(['r1', 'r2'], ['a'])
    assert HungarianAllocator(4).allocate(state, list(state.orders.values()), lambda *_: inf) == ({}, [])


def test_batch_waits_for_window_boundary():
    state = _state(['r1'], ['a'], tick=3)
    allocator = HungarianAllocator(4)
    orders = list(state.orders.values())

    assert allocator.allocate(state, orders) == ({}, [])
    state.tick = 4
    assert allocator.allocate(state, orders)[0] == {'a': 'r1'}


def test_batch_retries_unmatched_at_next_window():
    state = _state(['r1'], ['a', 'b'])
    allocator = HungarianAllocator(4)
    orders = list(state.orders.values())
    cost = lambda _, order, __: 1 if order.order_id == 'a' else 2

    assert allocator.allocate(state, orders, cost)[0] == {'a': 'r1'}
    _commit(state, 'a', 'r1')
    state.robots['r1'].status = RobotStatus.IDLE
    state.robots['r1'].active_order_id = None
    state.tick = 7
    assert allocator.allocate(state, orders, cost) == ({}, [])
    state.tick = 8
    assert allocator.allocate(state, orders, cost)[0] == {'b': 'r1'}


def test_batch_does_not_dispatch_an_already_committed_order_twice():
    state = _state(['r1', 'r2'], ['a'])
    allocator = HungarianAllocator(4)
    orders = list(state.orders.values())

    assert allocator.allocate(state, orders)[0] == {'a': 'r1'}
    assert state.orders['a'].status == OrderStatus.PENDING
    assert state.robots['r1'].active_order_id is None
    _commit(state, 'a', 'r1')
    assert allocator.allocate(state, orders) == ({}, [])


def test_hungarian_excludes_ineligible_robots_and_orders():
    state = _state(['degraded', 'charging', 'idle'], ['available', 'future', 'invalid'])
    state.robots['degraded'].is_degraded = True
    state.robots['charging'].target_charging_station_id = 'charger'
    state.orders['future'].arrival_time = 5
    state.orders['invalid'].target_station_id = 'missing'

    assignments, events = HungarianAllocator(4).allocate(state, list(state.orders.values()))
    assert assignments == {'available': 'idle'}
    assert len(events) == 1


def test_hungarian_equal_costs_use_stable_ids():
    state = _state(['r2', 'r1'], ['b', 'a'])
    state.orders['b'].priority = 2
    allocator = HungarianAllocator(4)
    orders = list(state.orders.values())
    first = allocator.allocate(state, orders)
    state.robots = dict(reversed(list(state.robots.items())))

    assert first[0] == {'a': 'r1', 'b': 'r2'}
    assert allocator.allocate(state, orders[::-1]) == first


@pytest.mark.parametrize('window', [0, -4, 1.5, True])
def test_batch_window_must_be_a_positive_integer(window):
    with pytest.raises(ValueError, match='batch_window_ticks'):
        HungarianAllocator(window)
