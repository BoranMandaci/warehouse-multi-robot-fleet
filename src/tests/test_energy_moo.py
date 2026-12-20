from __future__ import annotations

import math
import numpy as np
import yaml

from src.core.engine import EngineConfig, SimulationEngine
from src.core.mocks import MockPathPlanner, MockTaskAllocator
from src.core.models import (
    CellType,
    Order,
    OrderStatus,
    RobotState,
    RobotStatus,
    SimulationState,
    StationState,
    WarehouseGraph,
)
from src.energy_moo import (
    BatteryModel,
    BatteryPhysicsConfig,
    ChargerManager,
    ChargingPolicyConfig,
    MOOOptimizer,
    MOOWeights,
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


def test_moo_weighted_score_penalizes_dead_and_partial_runs() -> None:
    """R4-2: 0-siparis veya eksik tamamlanan kosu, 12/12 tamamlayan kosudan iyi skor alamamali."""
    moo = MOOOptimizer()
    dead_run = {
        "completed_orders": 0,
        "total_orders": 12,
        "makespan": 0.0,
        "total_tardiness": 0.0,
        "uncompleted_tardiness": 0.0,
        "energy_per_order": 0.0,
        "jain_fairness_index": 0.0,
    }
    partial_run = {
        "completed_orders": 5,
        "total_orders": 12,
        "makespan": 53.0,
        "total_tardiness": 0.0,
        "uncompleted_tardiness": 77.0,
        "energy_per_order": 9.826,
        "jain_fairness_index": 0.4808,
    }
    completed_run = {
        "completed_orders": 12,
        "total_orders": 12,
        "makespan": 65.0,
        "total_tardiness": 0.0,
        "uncompleted_tardiness": 0.0,
        "energy_per_order": 6.1,
        "jain_fairness_index": 0.99,
    }

    s_dead = moo.compute_weighted_score(dead_run)
    s_partial = moo.compute_weighted_score(partial_run)
    s_done = moo.compute_weighted_score(completed_run)
    assert s_done < s_partial
    assert s_done < s_dead


def test_moo_energy_unit_consistency_pct_vs_wh_and_epsilon_filter() -> None:
    """R4-4 & R4-5: % SoC ve Wh birimleri ayni skoru uretmeli; epsilon_constraint_filter eksik anahtari reddetmeli."""
    moo = MOOOptimizer(MOOWeights(battery_capacity_wh=500.0))
    pct_metrics = {
        "completed_orders": 12,
        "total_orders": 12,
        "makespan": 64.0,
        "total_tardiness": 0.0,
        "energy_per_order": 6.626,
        "jain_fairness_index": 0.95,
    }
    wh_metrics = {
        "completed_orders": 12,
        "total_orders": 12,
        "makespan": 64.0,
        "total_tardiness": 0.0,
        "energy_per_order_wh": 33.13,  # 6.626% of 500 Wh
        "jain_fairness_index": 0.95,
    }
    assert np.isclose(
        moo.compute_weighted_score(pct_metrics),
        moo.compute_weighted_score(wh_metrics),
        atol=1e-6,
    )

    candidates = [
        {"id": "missing_key", "makespan": 50.0, "jain_fairness_index": 0.95},
        {"id": "low_fairness", "makespan": 52.0, "energy_per_order": 6.0, "jain_fairness_index": 0.60},
        {"id": "good_slow", "makespan": 62.0, "energy_per_order": 6.1, "jain_fairness_index": 0.95},
        {"id": "good_fast", "makespan": 58.0, "energy_per_order": 6.2, "jain_fairness_index": 0.90},
    ]
    filtered = moo.epsilon_constraint_filter(
        candidates,
        primary_key="makespan",
        epsilons={"energy_per_order": 6.25},
        min_bounds={"jain_fairness_index": 0.85},
    )
    assert [c["id"] for c in filtered] == ["good_fast", "good_slow"]


def test_charging_policy_config_keys_and_opportunistic_starvation_guard() -> None:
    """R4-1 & R4-5: Config anahtarlari dogru okunmali; firsatci sarj bekleyen siparisi ac birakmamali."""
    cfg_a = ChargingPolicyConfig.from_dict({
        "energy": {
            "charging_policy": "proactive",
            "critical_soc": 12.0,
            "reactive_low_soc": 18.0,
            "safety_margin_soc": 10.0,
            "opportunistic_trigger_soc": 60.0,
            "opportunistic_target_soc": 78.0,
            "full_target_soc": 95.0,
        }
    })
    cfg_b = ChargingPolicyConfig.from_dict({
        "energy": {
            "charging_policy": "proactive",
            "critical_soc": 22.0,
            "reactive_low_soc": 25.0,
            "safety_margin_soc": 15.0,
            "opportunistic_trigger_soc": 70.0,
            "opportunistic_target_soc": 85.0,
            "full_target_soc": 100.0,
        }
    })
    assert cfg_a != cfg_b
    assert cfg_a.critical_soc == 12.0
    assert cfg_a.full_target_soc == 95.0

    # Tek bosta robot varken ve 1 siparis beklerken firsatci sarj siparisi ac birakmamali
    state = _build_mini_state(initial_soc=50.0)
    state.robots.pop("R2")
    opp_mgr = WarehouseEnergyManager({"energy": {"charging_policy": "opportunistic"}})
    decisions, _ = opp_mgr.decide_charging(state)
    assert decisions == {}

    # C1 blokluysa bos slot 0 olmali ve R1 sarja gonderilmemeli (bekleyen siparis yokken bile)
    state.orders["O1"].arrival_time = 100
    state.blocked_cells.add((0, 2))
    decisions_blocked, _ = opp_mgr.decide_charging(state)
    assert decisions_blocked == {}


def test_nearest_charger_directed_distance_and_blocked_inf() -> None:
    """R4-5: nearest_charger_distance yonlu mesafeyi kullanmali ve tum sarjlar tikaliyken inf donmeli."""
    wh = WarehouseGraph(name="one_way_mini", width=4, height=2)
    for x in range(4):
        for y in range(2):
            wh.cells[(x, y)] = CellType.AISLE
    wh.cells[(3, 0)] = CellType.CHARGING_STATION
    # Ust koridor sola (3->2->1->0), alt koridor saga (0->1->2->3) tek yonlu
    for x in range(3):
        wh.adjacency[(x, 1)] = {(x + 1, 1): 1.0}
        wh.adjacency[(x + 1, 0)] = {(x, 0): 1.0}
    wh.adjacency[(0, 0)] = {(0, 1): 1.0}
    wh.adjacency[(3, 1)] = {(3, 0): 1.0}
    wh.adjacency[(3, 0)] = {(2, 0): 1.0}

    st = {
        "C1": StationState("C1", CellType.CHARGING_STATION, (3, 0), capacity=1),
    }
    state = SimulationState(tick=0, warehouse=wh, robots={}, orders={}, stations=st)
    cm = ChargerManager()

    # (2, 0) noktasindan (3, 0)'a Manhattan=1 iken tek yonlu dolasla 7 adim surer
    assert cm.nearest_charger_distance((2, 0), state) == 7

    state.blocked_cells.add((3, 0))
    assert math.isinf(cm.nearest_charger_distance((2, 0), state))


def test_benchmark_state_syncs_cell_capacities() -> None:
    """R4-3: build_benchmark_state istasyon kapasitelerini cell_capacities ile esitlemeli."""
    from scripts.run_energy_experiments import build_benchmark_state

    state = build_benchmark_state()
    for st in state.stations.values():
        assert state.warehouse.cell_capacities.get(st.position) == st.capacity