from src.core.models import CellType, Order, RobotState, SimulationState, StationState, WarehouseGraph
from src.scheduling.schedule_model import ScheduleConfig, build_instance, evaluate_schedule


def test_proven_optimum_and_required_charging():
    from src.scheduling.milp_solver import optimality_gap_pct, solve_exact

    rack, station, charger = (0, 0), (1, 0), (0, 1)
    graph = WarehouseGraph('tiny', 2, 2,
        {rack: CellType.RACK, station: CellType.PICKING_STATION, charger: CellType.CHARGING_STATION},
        {rack: {station: 1}, station: {}, charger: {rack: 1}})
    order = Order('o', 3, 5, 1, rack, 'P', 0)
    state = SimulationState(0, graph, {'r': RobotState('r', charger, battery_soc=5)}, {'o': order},
        {'P': StationState('P', CellType.PICKING_STATION, station),
         'C': StationState('C', CellType.CHARGING_STATION, charger)})
    instance = build_instance(state, [order], ScheduleConfig(30, 100, 5, 100, 1, 1, 5, (100, 100, 0)))
    result = solve_exact(instance, time_limit_seconds=5, seed=1)
    assert result.status == 'OPTIMAL'
    assert result.schedule['r'][0].station == 'C'
    assert result.metrics == evaluate_schedule(instance, result.schedule)
    # Release at 3 plus two travel ticks and two service ticks gives 7.
    assert result.metrics.objective == 100 * (7 + (7 - order.due_time))
    assert optimality_gap_pct(990, 900) == 10
    state.stations.pop('C')
    instance = build_instance(state, [order], instance.config)
    assert solve_exact(instance, time_limit_seconds=5, seed=1).status == 'INFEASIBLE'
