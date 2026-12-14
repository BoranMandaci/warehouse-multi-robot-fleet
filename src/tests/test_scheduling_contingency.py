from src.core.models import OrderStatus, RobotStatus
from src.tests.test_scheduling_cbba import _state


def test_prolonged_degradation_triggers_reclaim_and_recovery_resets_timer():
    from src.scheduling.contingency_handler import ContingencyHandler

    state = _state('AB', 'x')
    robot, order = state.robots['A'], state.orders['x']
    robot.active_order_id = 'x'
    robot.status = RobotStatus.MOVING_TO_PICKUP
    order.assigned_robot_id = 'A'
    order.status = OrderStatus.ASSIGNED
    handler = ContingencyHandler(3)
    for tick, degraded in enumerate([True, True, False, True, True], 5):
        state.tick = tick
        robot.is_degraded = degraded
        assert handler.propose(state) == []
    state.tick += 1
    request, = handler.propose(state)
    assert (request.source_robot_id, request.order_id) == ('A', 'x')
    assert order.assigned_robot_id == 'A'
