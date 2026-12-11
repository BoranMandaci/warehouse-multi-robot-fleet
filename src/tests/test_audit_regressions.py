import pytest

from src.core.engine import EngineConfig, SimulationEngine
from src.core.faults import FaultInjector, FaultType, ScheduledFault
from src.core.interfaces import BasePathPlanner
from src.core.mocks import MockEnergyManager, MockPathPlanner, MockTaskAllocator
from src.core.models import (
    Direction,
    Order,
    OrderStatus,
    RobotState,
    RobotStatus,
    SimulationState,
)
from src.core.order_generator import OrderGeneratorConfig, StaticOrderReplay
from src.core.verifier import InvariantViolationError, StateVerifier
from src.core.warehouse import (
    build_asymmetric_bottleneck_spec,
    load_warehouse_from_dict,
    load_warehouse_from_yaml,
    validate_warehouse_graph,
)


def test_k1_battery_depletion_while_moving_does_not_crash():
    wh, st = load_warehouse_from_yaml("assets/maps/mini_warehouse.yaml")
    robots = {"R1": RobotState(robot_id="R1", position=(1, 1), battery_soc=0.15)}
    orders = {
        "O1": Order("O1", 1, 30, 1, (2, 0), "P1", 2.0),
    }
    state = SimulationState(tick=0, warehouse=wh, robots=robots, orders=orders, stations=st)
    engine = SimulationEngine(
        state=state,
        path_planner=MockPathPlanner(),
        task_allocator=MockTaskAllocator(),
        energy_manager=MockEnergyManager(),
    )

    engine.run(3)
    assert state.robots["R1"].battery_soc == 0.0
    assert state.robots["R1"].status == RobotStatus.BROKEN
    assert state.robots["R1"].position in state.blocked_cells
    assert engine.build_kpi_summary()["battery_depletion_count"] == 1


def test_k2_full_charging_lifecycle_and_no_drain_while_charging():
    wh, st = load_warehouse_from_yaml("assets/maps/mini_warehouse.yaml")
    robots = {
        "R1": RobotState(robot_id="R1", position=(5, 2), battery_soc=15.0),
        "R2": RobotState(
            robot_id="R2",
            position=(6, 2),
            status=RobotStatus.CHARGING,
            target_charging_station_id="C1",
            battery_soc=98.0,
        ),
    }
    st["C1"].active_robots.append("R2")
    state = SimulationState(tick=0, warehouse=wh, robots=robots, stations=st)
    engine = SimulationEngine(
        state=state,
        path_planner=MockPathPlanner(),
        task_allocator=MockTaskAllocator(),
        energy_manager=MockEnergyManager(low_battery_threshold=20.0),
        config=EngineConfig(charge_rate_per_tick=10.0),
    )

    # 1. tick: R2 %98 -> %100 olup C1'den serbest kalmali, pili dusmemeli
    engine.step()
    assert state.robots["R2"].battery_soc == pytest.approx(100.0)
    assert state.robots["R2"].status == RobotStatus.IDLE
    assert "R2" not in st["C1"].active_robots

    # Sonraki adimlarda R1 C1'e gidip %100 sarj olup IDLE'a donmeli
    engine.run(15)
    assert state.robots["R1"].battery_soc >= 99.0
    assert state.robots["R1"].status == RobotStatus.IDLE
    assert "R1" not in st["C1"].active_robots


def test_k4_and_y2_breakdown_preemption_and_no_zombie_recovery():
    wh, st = load_warehouse_from_yaml("assets/maps/mini_warehouse.yaml")

    # 1. Preemption acikken bekleyen baska siparis olmasa bile R2 gorevi devralmali (K-4)
    robots = {
        "R1": RobotState(robot_id="R1", position=(1, 1)),
        "R2": RobotState(robot_id="R2", position=(5, 3)),
    }
    orders = {"O1": Order("O1", 1, 40, 1, (2, 0), "P1", 3.0)}
    state = SimulationState(tick=0, warehouse=wh, robots=robots, orders=orders, stations=st)
    faults = FaultInjector([ScheduledFault(2, FaultType.BREAKDOWN, target_robot_id="R1", duration_ticks=4)])
    engine = SimulationEngine(
        state=state,
        path_planner=MockPathPlanner(),
        task_allocator=MockTaskAllocator(),
        energy_manager=MockEnergyManager(),
        config=EngineConfig(enable_fault_preemption=True),
        fault_injector=faults,
    )
    engine.run(20)
    assert state.orders["O1"].status == OrderStatus.COMPLETED
    assert state.orders["O1"].assigned_robot_id == "R2"
    assert state.robots["R1"].status == RobotStatus.IDLE
    assert state.robots["R1"].active_order_id is None

    # 2. Preemption kapaliyken gecici BREAKDOWN bitince R1 zombie olmadan goreve devam etmeli (Y-2)
    wh2, st2 = load_warehouse_from_yaml("assets/maps/mini_warehouse.yaml")
    robots2 = {"R1": RobotState(robot_id="R1", position=(1, 1))}
    orders2 = {"O1": Order("O1", 1, 40, 1, (2, 0), "P1", 3.0)}
    state2 = SimulationState(tick=0, warehouse=wh2, robots=robots2, orders=orders2, stations=st2)
    faults2 = FaultInjector([ScheduledFault(2, FaultType.BREAKDOWN, target_robot_id="R1", duration_ticks=3)])
    engine2 = SimulationEngine(
        state=state2,
        path_planner=MockPathPlanner(),
        task_allocator=MockTaskAllocator(),
        energy_manager=MockEnergyManager(),
        config=EngineConfig(enable_fault_preemption=False),
        fault_injector=faults2,
    )
    engine2.run(20)
    assert state2.orders["O1"].status == OrderStatus.COMPLETED
    assert state2.robots["R1"].status == RobotStatus.IDLE


def test_y1_verifier_catches_wrong_dropoff_teleport_and_zero_battery():
    wh, st = load_warehouse_from_yaml("assets/maps/mini_warehouse.yaml")
    verifier = StateVerifier()

    # Isinlanma kontrolu
    state = SimulationState(
        tick=1,
        warehouse=wh,
        robots={"R1": RobotState(robot_id="R1", position=(5, 3))},
        stations=st,
    )
    with pytest.raises(InvariantViolationError, match="isinlanma"):
        verifier.verify_tick(state, prev_positions={"R1": (1, 1)})

    # Hedef istasyon disinda teslim kontrolu
    state2 = SimulationState(
        tick=2,
        warehouse=wh,
        robots={"R1": RobotState(robot_id="R1", position=(2, 0))},
        orders={"O1": Order("O1", 1, 20, 1, (2, 0), "P1", 2.0, assigned_robot_id="R1", status=OrderStatus.PICKED_UP)},
        stations=st,
    )
    verifier.verify_tick(state2, prev_positions={"R1": (2, 0)})
    state2.robots["R1"].position = (2, 1)  # P1 = (0, 2) degil!
    state2.orders["O1"].status = OrderStatus.COMPLETED
    state2.orders["O1"].completion_time = 2
    with pytest.raises(InvariantViolationError, match="Teslim noktasi"):
        verifier.verify_tick(state2, prev_positions={"R1": (2, 0)})

    # Sifir batarya BROKEN olmadan kalirsa hata vermeli
    state3 = SimulationState(
        tick=1,
        warehouse=wh,
        robots={"R1": RobotState(robot_id="R1", position=(1, 1), battery_soc=0.0, status=RobotStatus.IDLE)},
        stations=st,
    )
    with pytest.raises(InvariantViolationError, match="Sifir bataryali"):
        verifier.verify_tick(state3, prev_positions={"R1": (1, 1)})


def test_y3_following_move_with_turn_penalty_does_not_collide():
    class FollowingPlanner(BasePathPlanner):
        def plan_paths(self, state, goals, reservations=None):
            return {
                "R1": [state.robots["R1"].position, (3, 1)],
                "R2": [state.robots["R2"].position, (2, 1)],
            }, []

    wh, st = load_warehouse_from_yaml("assets/maps/mini_warehouse.yaml")
    robots = {
        "R1": RobotState(robot_id="R1", position=(2, 1), orientation=Direction.NORTH),
        "R2": RobotState(robot_id="R2", position=(1, 1), orientation=Direction.EAST),
    }
    state = SimulationState(tick=0, warehouse=wh, robots=robots, stations=st)
    engine = SimulationEngine(
        state=state,
        path_planner=FollowingPlanner(),
        task_allocator=MockTaskAllocator(),
        energy_manager=MockEnergyManager(),
        config=EngineConfig(enable_turn_penalty=True),
    )

    # 1. tick: R1 doguya doner, R2 (2,1)'e carpmaz (guvenle (1,1)'de bekler)
    engine.step()
    assert state.robots["R1"].position == (2, 1)
    assert state.robots["R1"].orientation == Direction.EAST
    assert state.robots["R2"].position == (1, 1)

    # 2. tick: Ikisi de cakismadan ilerler
    engine.step()
    assert state.robots["R1"].position == (3, 1)
    assert state.robots["R2"].position == (2, 1)


def test_y4_and_o4_topology_corner_rack_and_small_asymmetric_map():
    # Y-4: Tek yonlu haritada ust ana arterden kose rafa dikey giris kapali olmali
    g_ow, _ = load_warehouse_from_yaml("assets/maps/one_way_aisle.yaml")
    assert (3, 1) not in g_ow.get_neighbors((3, 2))
    assert (3, 2) not in g_ow.get_neighbors((3, 1))

    # O-4: Kucuk shelf_height degerlerinde asymmetric_bottleneck istasyonlari cakismamali
    for h in (3, 5, 7):
        spec = build_asymmetric_bottleneck_spec(num_rack_blocks=2, shelf_height=h)
        g, st = load_warehouse_from_dict(spec)
        info = validate_warehouse_graph(g, st)
        assert info["picking_stations"] == 2
        assert info["charging_stations"] == 2


def test_o1_o2_o3_o5_o6_metrics_replay_degraded_and_yaml():
    # O-1: Bosta robotlar wait_ratio'yu sisirmemeli
    wh, st = load_warehouse_from_yaml("assets/maps/mini_warehouse.yaml")
    state = SimulationState(
        tick=0,
        warehouse=wh,
        robots={"R1": RobotState(robot_id="R1", position=(1, 1))},
        stations=st,
    )
    engine = SimulationEngine(
        state=state,
        path_planner=MockPathPlanner(),
        task_allocator=MockTaskAllocator(),
        energy_manager=MockEnergyManager(),
    )
    engine.run(10)
    assert engine.build_kpi_summary()["wait_ratio"] == 0.0

    # O-2: StaticOrderReplay ayni listeyi bozmadan ikinci kez oynatabilmeli
    replay = StaticOrderReplay([Order("O1", 1, 20, 1, (2, 0), "P1", 2.0)])
    first = replay(1)
    first[0].status = OrderStatus.COMPLETED
    second = replay(1)
    assert second[0].status == OrderStatus.PENDING

    # O-3: Cakisan DEGRADED arizalarinda ilk ariza bitince ikincisi korunmali
    inj = FaultInjector(
        [
            ScheduledFault(1, FaultType.DEGRADED, target_robot_id="R1", speed_divisor=2, duration_ticks=2),
            ScheduledFault(1, FaultType.DEGRADED, target_robot_id="R1", speed_divisor=3, duration_ticks=5),
        ]
    )
    state.tick = 1
    inj(state)
    assert state.robots["R1"].speed_divisor == 3
    state.tick = 3  # Ilk ariza bitti, ikinci (divisor=3) hala aktif
    inj(state)
    assert state.robots["R1"].is_degraded is True
    assert state.robots["R1"].speed_divisor == 3

    # O-5: Zaten rafta baslayan robot pickup_duration_ticks=1 ile tam 1 tick'te almali
    wh3, st3 = load_warehouse_from_yaml("assets/maps/mini_warehouse.yaml")
    state3 = SimulationState(
        tick=0,
        warehouse=wh3,
        robots={"R1": RobotState(robot_id="R1", position=(2, 0))},
        orders={"O1": Order("O1", 1, 20, 1, (2, 0), "P1", 2.0)},
        stations=st3,
    )
    eng3 = SimulationEngine(
        state=state3,
        path_planner=MockPathPlanner(),
        task_allocator=MockTaskAllocator(),
        energy_manager=MockEnergyManager(),
        config=EngineConfig(pickup_duration_ticks=1),
    )
    eng3.step()
    assert state3.orders["O1"].status == OrderStatus.PICKED_UP

    # O-6: YAML yukleyiciler ve genisletilmis snapshot/KPI alanlari
    og_cfg = OrderGeneratorConfig.from_yaml("simulation/configs/default_sim.yaml")
    assert og_cfg.seed == 42
    fl_inj = FaultInjector.from_yaml("simulation/configs/default_sim.yaml")
    assert fl_inj(state3) == []
    snap = eng3.to_snapshot()
    assert "cells" in snap["warehouse"]
    assert "reservations" in snap["stations"][0]
    assert "jain_fairness_index" in snap["kpis"]
    assert "allocation" in snap["kpis"]["latency_ms"]