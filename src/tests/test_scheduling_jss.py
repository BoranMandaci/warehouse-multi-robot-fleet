from src.core.models import CellType, Order, RobotState, SimulationState, StationState, WarehouseGraph


def test_ready_times_and_station_capacity():
    from src.scheduling.schedule_model import ScheduleConfig, build_instance, evaluate_schedule
    from src.scheduling.jss_metaheuristic import solve_jss

    a, b, p = (0, 0), (1, 0), (2, 0)
    warehouse = WarehouseGraph('shop', 3, 1,
        {a: CellType.RACK, b: CellType.RACK, p: CellType.PICKING_STATION},
        {a: {p: 1}, b: {p: 1}, p: {a: 1, b: 1}})
    orders = [Order('a', 3, 9, 1, a, 'P', 1), Order('b', 3, 9, 1, b, 'P', 1)]
    state = SimulationState(0, warehouse, {'A': RobotState('A', a), 'B': RobotState('B', b)},
                            {o.order_id: o for o in orders},
                            {'P': StationState('P', CellType.PICKING_STATION, p)})
    config = ScheduleConfig(50, 100, 5, 100, 1, 3, 5, (100, 100, 1))
    def run():
        instance = build_instance(state, orders, config)
        result = solve_jss(instance, seed=42, iterations=80, initial_temperature=10, cooling=.99)
        assert evaluate_schedule(instance, result.schedule) == result.metrics
        assert all(v.start >= 3 for route in result.schedule.values() for v in route)
        return result
    serial = run()
    assert serial.schedule == run().schedule
    state.stations['P'].capacity = 2
    assert run().metrics.makespan < serial.metrics.makespan
