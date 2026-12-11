from pathlib import Path

from src.core.engine import SimulationEngine
from src.core.mocks import MockEnergyManager, MockPathPlanner, MockTaskAllocator
from src.core.models import Order, OrderStatus, RobotState, SimulationState
from src.core.warehouse import load_warehouse_from_yaml
from src.core.models import (
    CellType,
    DecisionEvent,
    EventCategory,
    Order,
    Position,
    RobotState,
    RobotStatus,
    SimulationState,
)

MAP_PATH = Path("assets/maps/mini_warehouse.yaml")


def test_load_mini_warehouse():
    warehouse, stations = load_warehouse_from_yaml(MAP_PATH)

    assert warehouse.name == "mini_warehouse"
    assert warehouse.width == 7
    assert warehouse.height == 5
    assert "P1" in stations
    assert "C1" in stations
    # Engel olan (0, 0) komsuluk grafina dahil edilmemeli
    assert (0, 0) not in warehouse.adjacency
    # Koridor (1, 1) gecerli komsulara sahip olmali
    assert (2, 1) in warehouse.get_neighbors((1, 1))


def test_engine_runs_end_to_end_with_mocks():
    warehouse, stations = load_warehouse_from_yaml(MAP_PATH)

    robots = {
        "R1": RobotState(robot_id="R1", position=(1, 1)),
        "R2": RobotState(robot_id="R2", position=(5, 3)),
    }
    orders = {
        "O1": Order(
            order_id="O1",
            arrival_time=1,
            due_time=30,
            priority=1,
            rack_node=(2, 0),
            target_station_id="P1",
            weight=5.0,
        ),
        "O2": Order(
            order_id="O2",
            arrival_time=1,
            due_time=30,
            priority=2,
            rack_node=(4, 4),
            target_station_id="P1",
            weight=8.0,
        ),
    }

    state = SimulationState(
        tick=0,
        warehouse=warehouse,
        robots=robots,
        orders=orders,
        stations=stations,
    )

    engine = SimulationEngine(
        state=state,
        path_planner=MockPathPlanner(),
        task_allocator=MockTaskAllocator(),
        energy_manager=MockEnergyManager(),
    )

    summaries = engine.run(num_ticks=25)

    assert len(summaries) == 25
    assert all(s.planning_time_ns >= 0 for s in summaries)
    assert state.orders["O1"].status == OrderStatus.COMPLETED
    assert state.orders["O2"].status == OrderStatus.COMPLETED
    assert state.robots["R1"].completed_orders + state.robots["R2"].completed_orders == 2
    assert len(engine.event_log) > 0