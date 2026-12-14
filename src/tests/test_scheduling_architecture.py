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
