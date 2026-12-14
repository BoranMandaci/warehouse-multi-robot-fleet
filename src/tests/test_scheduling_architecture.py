from src.scheduling.greedy_allocator import GreedyAllocator
from src.tests.test_scheduling_cbba import _state


def test_feedback_only_commits_improving_dispatch():
    from src.scheduling.architecture_modes import CoupledAllocator, EnergyQuote

    state = _state('AB', 'x')
    class Estimator:
        def estimate_ticks(self, state, robot, order, tentative):
            if robot.robot_id == 'A':
                return 20 if tentative else 1
            return 4

    allocator = CoupledAllocator(GreedyAllocator(), Estimator(), lambda *_: EnergyQuote(1, 0, True),
                                 congestion_threshold_ticks=4, min_improvement=1, energy_weight=1, queue_weight=1)
    assignments, events = allocator.allocate(state, list(state.orders.values()))
    assert assignments == {'x': 'B'}
    assert len(events) == 1 and events[0].actors == ['B', 'x']
    assert state.orders['x'].assigned_robot_id is None


def test_energy_quote_rejects_unreachable_charger():
    from src.core.models import CellType, StationState
    from src.energy_moo.charging_policies import WarehouseEnergyManager

    state = _state('A', 'x')
    robot, order = state.robots['A'], state.orders['x']
    charger = (2, 0)
    state.warehouse.cells[charger] = CellType.CHARGING_STATION
    state.stations['C'] = StationState('C', CellType.CHARGING_STATION, charger)
    manager = WarehouseEnergyManager()
    assert not manager.quote_assignment(state, robot, order, 1).can_accept
    state.warehouse.adjacency[state.stations['P'].position][charger] = 1
    assert manager.quote_assignment(state, robot, order, 1).can_accept


def test_feedback_drops_pair_with_insufficient_energy_even_without_replacement():
    from src.scheduling.architecture_modes import CoupledAllocator, EnergyQuote

    class Estimator:
        def estimate_ticks(self, state, robot, order, tentative):
            return 20 if tentative else 1

    state = _state('A', 'x')
    allocator = CoupledAllocator(GreedyAllocator(), Estimator(), lambda *args: EnergyQuote(1, 0, args[-1] < 10),
                                 congestion_threshold_ticks=4, min_improvement=1, energy_weight=1, queue_weight=1)
    assert allocator.allocate(state, list(state.orders.values())) == ({}, [])


def test_routing_penalty_does_not_consume_battery():
    from src.core.models import CellType, RobotStatus, StationState
    from src.energy_moo.charging_policies import WarehouseEnergyManager
    from src.mapf.congestion_astar import CongestionAStarConfig, CongestionAwareSTAStarPlanner
    from src.mapf.deadlock import DeadlockGuardedPlanner
    from src.scheduling.architecture_modes import CoupledAllocator

    state = _state('AB', 'x')
    order = state.orders['x']
    state.robots['A'].position = order.rack_node
    state.robots['A'].battery_soc = 10.0
    charger = (2, 0)
    station = state.stations['P'].position
    state.warehouse.cells[charger] = CellType.CHARGING_STATION
    state.warehouse.adjacency[station][charger] = 1
    state.stations['C'] = StationState('C', CellType.CHARGING_STATION, charger)
    waiting = state.robots['B']
    waiting.position, waiting.status = charger, RobotStatus.CHARGING
    planner = DeadlockGuardedPlanner(CongestionAwareSTAStarPlanner(
        CongestionAStarConfig(alpha=1800.0, beta=0.0, time_window=0)
    ))
    estimate = planner.estimate_assignment(state, state.robots['A'], order, {})
    assert estimate.elapsed_ticks == 1
    assert estimate.routing_cost == 601
    allocator = CoupledAllocator(GreedyAllocator(), planner, WarehouseEnergyManager().quote_assignment,
                                 congestion_threshold_ticks=4, min_improvement=1, energy_weight=1, queue_weight=1)
    assignments, events = allocator.allocate(state, list(state.orders.values()))
    assert assignments == {'x': 'A'}
    assert events[0].metadata['score'] > 500
