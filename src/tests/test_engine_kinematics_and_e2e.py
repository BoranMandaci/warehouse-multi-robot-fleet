import json

from src.core.engine import EngineConfig, SimulationEngine
from src.core.faults import FaultInjector, FaultType, ScheduledFault
from src.core.mocks import MockEnergyManager, MockPathPlanner, MockTaskAllocator
from src.core.models import (
    Direction,
    Order,
    OrderStatus,
    RobotState,
    SimulationState,
)
from src.core.order_generator import (
    ArrivalProfile,
    OrderGenerator,
    OrderGeneratorConfig,
)
from src.core.warehouse import load_warehouse_from_yaml


def test_turn_penalty_and_processing_durations():
    warehouse, stations = load_warehouse_from_yaml("assets/maps/mini_warehouse.yaml")
    # R1 kuzeye bakiyor; (1,1) -> (2,1) doguya gitmek icin 1 kez 90 derece donmeli
    robots = {
        "R1": RobotState(robot_id="R1", position=(1, 1), orientation=Direction.NORTH),
    }
    orders = {
        "O1": Order(
            order_id="O1",
            arrival_time=1,
            due_time=40,
            priority=1,
            rack_node=(2, 0),
            target_station_id="P1",
            weight=3.0,
        )
    }
    state = SimulationState(tick=0, warehouse=warehouse, robots=robots, orders=orders, stations=stations)
    cfg = EngineConfig(
        enable_turn_penalty=True,
        pickup_duration_ticks=2,
        dropoff_duration_ticks=2,
    )
    engine = SimulationEngine(
        state=state,
        path_planner=MockPathPlanner(),
        task_allocator=MockTaskAllocator(),
        energy_manager=MockEnergyManager(),
        config=cfg,
    )

    engine.run(30)

    assert state.orders["O1"].status == OrderStatus.COMPLETED
    assert state.robots["R1"].total_turns >= 2
    assert state.robots["R1"].completed_orders == 1


def test_degraded_robot_moves_slower():
    warehouse, stations = load_warehouse_from_yaml("assets/maps/standard_bidirectional.yaml")
    # Iki ayni senaryo: biri normal, biri speed_divisor=3 yavaslatilmis
    def run_once(degraded: bool) -> int:
        robots = {"R1": RobotState(robot_id="R1", position=(1, 2))}
        orders = {
            "O1": Order(
                order_id="O1",
                arrival_time=1,
                due_time=100,
                priority=1,
                rack_node=(3, 2),
                target_station_id="P1",
                weight=2.0,
            )
        }
        state = SimulationState(tick=0, warehouse=warehouse, robots=robots, orders=orders, stations=stations)
        faults = (
            FaultInjector(
                [ScheduledFault(trigger_tick=1, fault_type=FaultType.DEGRADED, target_robot_id="R1", speed_divisor=3)]
            )
            if degraded
            else None
        )
        engine = SimulationEngine(
            state=state,
            path_planner=MockPathPlanner(),
            task_allocator=MockTaskAllocator(),
            energy_manager=MockEnergyManager(),
            config=EngineConfig(pickup_duration_ticks=0, dropoff_duration_ticks=0),
            fault_injector=faults,
        )
        engine.run(40)
        return state.orders["O1"].completion_time or 999

    normal_time = run_once(degraded=False)
    degraded_time = run_once(degraded=True)
    assert degraded_time > normal_time


def test_deterministic_reproducibility_with_yaml_config():
    cfg = EngineConfig.from_yaml("simulation/configs/default_sim.yaml")

    def execute_run() -> dict:
        warehouse, stations = load_warehouse_from_yaml("assets/maps/standard_bidirectional.yaml")
        robots = {
            "R1": RobotState(robot_id="R1", position=(1, 1)),
            "R2": RobotState(robot_id="R2", position=(1, 9)),
            "R3": RobotState(robot_id="R3", position=(14, 5)),
        }
        state = SimulationState(tick=0, warehouse=warehouse, robots=robots, stations=stations)
        gen = OrderGenerator(
            warehouse,
            stations,
            OrderGeneratorConfig(seed=77, profile=ArrivalProfile.POISSON, base_rate=0.2),
        )
        engine = SimulationEngine(
            state=state,
            path_planner=MockPathPlanner(),
            task_allocator=MockTaskAllocator(),
            energy_manager=MockEnergyManager(),
            config=cfg,
            order_generator=gen,
        )
        engine.run(60)
        snap = engine.to_snapshot()
        # JSON serilestirme kontrolu (Rol 5 WebSocket uyumlulugu)
        serialized = json.dumps(snap)
        assert len(serialized) > 100
        kpis = engine.build_kpi_summary()
        kpis.pop("latency_ms")  # CPU suresi donanima gore degisir
        return kpis

    run_a = execute_run()
    run_b = execute_run()
    assert run_a == run_b
    assert run_a["total_orders"] > 0