from pathlib import Path
import pytest

from src.core.faults import FaultInjector, FaultType, ScheduledFault
from src.core.models import (
    Order,
    OrderStatus,
    RobotState,
    RobotStatus,
    SimulationState,
)
from src.core.order_generator import (
    ArrivalProfile,
    OrderGenerator,
    OrderGeneratorConfig,
    StaticOrderReplay,
    load_orders_from_json,
    save_orders_to_json,
)
from src.core.verifier import InvariantViolationError, LatencyTracker, StateVerifier
from src.core.warehouse import load_warehouse_from_yaml


def _make_state() -> SimulationState:
    warehouse, stations = load_warehouse_from_yaml("assets/maps/mini_warehouse.yaml")
    robots = {
        "R1": RobotState(robot_id="R1", position=(1, 1)),
        "R2": RobotState(robot_id="R2", position=(2, 1)),
    }
    return SimulationState(tick=1, warehouse=warehouse, robots=robots, stations=stations)


def test_order_generator_is_deterministic_and_serializable(tmp_path: Path):
    g, st = load_warehouse_from_yaml("assets/maps/standard_bidirectional.yaml")
    cfg = OrderGeneratorConfig(seed=123, profile=ArrivalProfile.BURST, base_rate=0.3)

    orders_a = OrderGenerator(g, st, cfg).generate_horizon(50)
    orders_b = OrderGenerator(g, st, cfg).generate_horizon(50)

    assert len(orders_a) > 0
    assert [(o.order_id, o.arrival_time, o.rack_node, o.weight) for o in orders_a] == [
        (o.order_id, o.arrival_time, o.rack_node, o.weight) for o in orders_b
    ]

    json_path = save_orders_to_json(orders_a, tmp_path / "orders.json")
    loaded = load_orders_from_json(json_path)
    replay = StaticOrderReplay(loaded)
    assert sum(len(replay(t)) for t in range(1, 51)) == len(orders_a)


def test_fault_injector_scheduled_and_recovery():
    state = _make_state()
    injector = FaultInjector(
        scheduled_faults=[
            ScheduledFault(
                trigger_tick=2,
                fault_type=FaultType.BREAKDOWN,
                target_robot_id="R1",
                duration_ticks=3,
            ),
            ScheduledFault(
                trigger_tick=2,
                fault_type=FaultType.DEGRADED,
                target_robot_id="R2",
                speed_divisor=3,
                duration_ticks=2,
            ),
            ScheduledFault(
                trigger_tick=3,
                fault_type=FaultType.AISLE_BLOCKED,
                target_cells=[(3, 1)],
                duration_ticks=2,
            ),
        ]
    )

    state.tick = 2
    ev2 = injector(state)
    assert len(ev2) == 2
    assert state.robots["R1"].status == RobotStatus.BROKEN
    assert (1, 1) in state.blocked_cells
    assert state.robots["R2"].is_degraded is True
    assert state.robots["R2"].speed_divisor == 3

    state.tick = 3
    injector(state)
    assert (3, 1) in state.blocked_cells

    # Tick 4'te R2'nin yavaslama suresi dolar
    state.tick = 4
    injector(state)
    assert state.robots["R2"].is_degraded is False
    assert state.robots["R2"].speed_divisor == 1

    # Tick 5'te R1 arizasi ve (3,1) koridor tikanikligi cozulur
    state.tick = 5
    injector(state)
    assert state.robots["R1"].status == RobotStatus.IDLE
    assert (1, 1) not in state.blocked_cells
    assert (3, 1) not in state.blocked_cells


def test_verifier_catches_collisions_and_violations():
    verifier = StateVerifier()

    # 1. Dugum carpismasi
    state = _make_state()
    prev = {"R1": (1, 1), "R2": (2, 1)}
    state.robots["R2"].position = (1, 1)
    with pytest.raises(InvariantViolationError, match="Dugum carpismasi"):
        verifier.verify_tick(state, prev)

    # 2. Kenar takas carpismasi
    state = _make_state()
    state.robots["R1"].position = (2, 1)
    state.robots["R2"].position = (1, 1)
    with pytest.raises(InvariantViolationError, match="Kenar takas"):
        verifier.verify_tick(state, prev)

    # 3. Engelli hucreye giris
    state = _make_state()
    state.blocked_cells.add((3, 1))
    state.robots["R2"].position = (3, 1)
    with pytest.raises(InvariantViolationError, match="Engelli/tikali"):
        verifier.verify_tick(state, prev)

    # 4. Istasyon kapasite asimi
    state = _make_state()
    state.stations["C1"].active_robots = ["R1", "R2"]  # capacity=1
    with pytest.raises(InvariantViolationError, match="Istasyon kapasite"):
        verifier.verify_tick(state, prev)

    # 5. Raftan alinmadan tamamlanan siparis
    state = _make_state()
    state.orders["O1"] = Order(
        order_id="O1",
        arrival_time=1,
        due_time=10,
        priority=1,
        rack_node=(2, 0),
        target_station_id="P1",
        weight=4.0,
        completion_time=2,
        status=OrderStatus.COMPLETED,
    )
    with pytest.raises(InvariantViolationError, match="Siparis butunlugu"):
        verifier.verify_tick(state, prev)


def test_latency_tracker_percentiles():
    tracker = LatencyTracker()
    for ns in [1_000_000, 2_000_000, 3_000_000, 10_000_000]:
        tracker.record(ns)
    stats = tracker.summary_ms()
    assert stats["max_ms"] == pytest.approx(10.0)
    assert stats["p50_ms"] == pytest.approx(2.5)