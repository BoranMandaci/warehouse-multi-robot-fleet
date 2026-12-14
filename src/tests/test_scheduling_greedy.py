from src.core.models import CellType, Order, RobotState, SimulationState, StationState, WarehouseGraph


def test_directed_cost_respects_closure_between_ticks():
    from src.scheduling.greedy_allocator import GreedyAllocator

    a, b, rack, station = (0, 0), (1, 0), (2, 0), (3, 0)
    warehouse = WarehouseGraph('directed', 4, 1,
        {a: CellType.AISLE, b: CellType.AISLE, rack: CellType.RACK,
         station: CellType.PICKING_STATION},
        {a: {b: 1}, b: {rack: 1}, rack: {station: 1}, station: {}})
    order = Order('order', 0, 10, 1, rack, 'P', 1)
    state = SimulationState(0, warehouse,
        {'near': RobotState('near', station), 'far': RobotState('far', a)},
        {order.order_id: order}, {'P': StationState('P', CellType.PICKING_STATION, station)})
    allocator = GreedyAllocator()
    assert allocator.allocate(state, [order])[0] == {'order': 'far'}
    state.tick += 1
    state.blocked_cells.add(b)
    assert allocator.allocate(state, [order])[0] == {}
    state.tick += 1
    state.blocked_cells.clear()
    assignments, events = allocator.allocate(state, [order])
    assert assignments == {'order': 'far'}
    assert len(events) == 1 and events[0].actors == ['far', 'order']
