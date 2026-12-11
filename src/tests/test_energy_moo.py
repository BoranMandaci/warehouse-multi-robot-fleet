from __future__ import annotations

import numpy as np
import yaml

from src.core.engine import EngineConfig, SimulationEngine
from src.core.mocks import MockPathPlanner, MockTaskAllocator
from src.core.models import (
    CellType,
    Order,
    RobotState,
    SimulationState,
    StationState,
    WarehouseGraph,
)
from src.energy_moo import (
    BatteryModel,
    BatteryPhysicsConfig,
    MOOOptimizer,
    WarehouseEnergyManager,
)


def _build_mini_state(initial_soc: float = 100.0) -> SimulationState:
    wh = WarehouseGraph(name="test_energy_wh", width=5, height=3)
    for x in range(5):
        for y in range(3):
            wh.cells[(x, y)] = CellType.AISLE

    wh.cells[(1, 0)] = CellType.RACK
    wh.cells[(4, 0)] = CellType.PICKING_STATION
    wh.cells[(0, 2)] = CellType.CHARGING_STATION

    for x in range(5):
        for y in range(3):
            nbs = {}
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = x + dx, y + dy
                if (nx, ny) in wh.cells:
                    nbs[(nx, ny)] = 1.0
            wh.adjacency[(x, y)] = nbs

    stations = {
        "P1": StationState("P1", CellType.PICKING_STATION, (4, 0), capacity=1),
        "C1": StationState("C1", CellType.CHARGING_STATION, (0, 2), capacity=1),
    }
    robots = {
        "R1": RobotState("R1", (0, 0), battery_soc=initial_soc),
        "R2": RobotState("R2", (2, 1), battery_soc=initial_soc),
    }
    orders = {
        "O1": Order(
            order_id="O1",
            arrival_time=0,
            due_time=50,
            priority=1,
            rack_node=(1, 0),
            target_station_id="P1",
            weight=10.0,
        )
    }
    return SimulationState(tick=0, warehouse=wh, robots=robots, orders=orders, stations=stations)


def test_load_dependent_drain_and_cc_cv_curve() -> None:
    model = BatteryModel(BatteryPhysicsConfig())
    empty_robot = RobotState("R1", (0, 0), load_weight=0.0, battery_soc=50.0)
    loaded_robot = RobotState("R2", (0, 0), load_weight=12.0, battery_soc=50.0)

    drain_empty = model.compute_step_drain(empty_robot, moved=True, turned=False, did_action=False)
    drain_loaded = model.compute_step_drain(loaded_robot, moved=True, turned=False, did_action=False)
    assert drain_loaded > drain_empty

    r_cc = RobotState("R_CC", (0, 2), battery_soc=40.0)
    r_cv = RobotState("R_CV", (0, 2), battery_soc=90.0)
    assert model.compute_charge_delta(r_cc) > model.compute_charge_delta(r_cv)


def test_charging_policies_and_engine_integration() -> None:
    with open("simulation/configs/default_sim.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    for policy_name in ("reactive", "proactive", "opportunistic"):
        run_cfg = {**cfg, "energy": {**cfg.get("energy", {}), "charging_policy": policy_name}}
        state = _build_mini_state(initial_soc=18.0)
        energy_mgr = WarehouseEnergyManager(run_cfg)

        engine = SimulationEngine(
            state=state,
            path_planner=MockPathPlanner(),
            task_allocator=MockTaskAllocator(),
            energy_manager=energy_mgr,
            config=EngineConfig.from_yaml("simulation/configs/default_sim.yaml"),
        )
        engine.run(15)
        kpis = engine.build_kpi_summary()
        score = energy_mgr.compute_moo_score(kpis)
        assert score >= 0.0
        assert all(0.0 <= r.battery_soc <= 100.0 for r in state.robots.values())


def test_moo_fairness_and_nsga2_pareto() -> None:
    moo = MOOOptimizer()
    assert np.isclose(moo.compute_jains_fairness([5.0, 5.0, 5.0]), 1.0)
    assert moo.compute_jains_fairness([10.0, 0.0, 0.0]) < 0.5

    def dummy_eval(x: np.ndarray) -> np.ndarray:
        return np.array([x[0] ** 2 + x[1], (x[0] - 2.0) ** 2 + x[1]])

    res = moo.run_nsga2(dummy_eval, n_var=2, n_obj=2, xl=[0.0, 0.0], xu=[2.0, 2.0], pop_size=12, n_gen=8)
    assert res["pareto_F"].shape[1] == 2
    assert len(res["pareto_F"]) >= 2