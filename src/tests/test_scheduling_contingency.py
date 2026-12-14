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


def test_breakdown_reclaims_carried_order_for_verified_repickup():
    from src.core.engine import SimulationEngine
    from src.core.faults import FaultInjector
    from src.core.mocks import MockEnergyManager, MockPathPlanner
    from src.core.models import EventCategory, Order, RobotState, SimulationState
    from src.core.warehouse import load_warehouse_from_yaml
    from src.scheduling.contingency_handler import ContingencyHandler
    from src.scheduling.greedy_allocator import GreedyAllocator

    warehouse, stations = load_warehouse_from_yaml('assets/maps/mini_warehouse.yaml')
    source, replacement = RobotState('A', (3, 1)), RobotState('B', (2, 1))
    order = Order('x', 0, 25, 2, (2, 0), 'P1', 1)
    state = SimulationState(0, warehouse, {'A': source, 'B': replacement}, {'x': order}, stations)
    fault = FaultInjector()
    engine = SimulationEngine(state, MockPathPlanner(), GreedyAllocator(), MockEnergyManager(),
                              fault_injector=fault, handover_policy=ContingencyHandler(3))
    source.active_order_id, source.load_weight, source.status = 'x', 1, RobotStatus.CARRYING
    order.assigned_robot_id, order.status = 'A', OrderStatus.PICKED_UP
    engine.verifier.picked_up_verified.add('x')
    fault.trigger_breakdown(state, 'A')
    engine.step()
    assert source.position == (3, 1) and source.active_order_id is None and source.load_weight == 0
    assert order.reassignment_count == 1 and order.assigned_robot_id == 'B'
    handover = next(event for event in engine.event_log if event.category == EventCategory.FAULT_HANDOVER
                    and event.metadata.get('order_id') == 'x')
    assert handover.metadata['was_carrying'] and handover.metadata['to_robot'] == 'B'
    engine.run(20)
    assert order.status == OrderStatus.COMPLETED
