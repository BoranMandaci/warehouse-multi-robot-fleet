from pathlib import Path
import pytest

from src.core import (
    BasePathPlanner,
    EngineConfig,
    EventCategory,
    FaultInjector,
    FaultType,
    InvariantViolationError,
    Order,
    OrderGenerator,
    OrderGeneratorConfig,
    OrderStatus,
    RobotState,
    RobotStatus,
    ScheduledFault,
    SimulationEngine,
    SimulationState,
    StaticOrderReplay,
    build_simulation_from_yaml,
    load_orders_from_json,
    load_warehouse_from_yaml,
    spawn_fleet_deterministically,
)
from src.core.mocks import MockEnergyManager, MockPathPlanner, MockTaskAllocator


@pytest.mark.parametrize(
    "map_name,min_completed",
    [
        ("standard_bidirectional", 5),
        ("narrow_aisle_passing_bays", 5),
        ("one_way_aisle", 5),
        ("asymmetric_bottleneck", 2),
    ],
)
def test_multi_robot_throughput_across_all_four_maps(map_name: str, min_completed: int):
    wh, st = load_warehouse_from_yaml(Path("assets/maps") / f"{map_name}.yaml")
    robots = spawn_fleet_deterministically(wh, st, num_robots=6, seed=7)
    state = SimulationState(0, wh, robots, {}, st)
    engine = SimulationEngine(
        state=state,
        path_planner=MockPathPlanner(),
        task_allocator=MockTaskAllocator(),
        energy_manager=MockEnergyManager(),
        config=EngineConfig(pickup_duration_ticks=1, dropoff_duration_ticks=1),
        order_generator=OrderGenerator(wh, st, OrderGeneratorConfig(seed=7, base_rate=0.06)),
    )
    engine.run(220)
    kpi = engine.build_kpi_summary()
    assert kpi["completed_orders"] >= min_completed
    assert kpi["total_distance"] > 0
    assert kpi["total_load_distance"] > 0.0
    assert kpi["jain_fairness_index"] > 0.0
    assert kpi["jain_fairness_load_distance"] > 0.0


def test_windowed_rhcr_cached_path_survives_dynamic_aisle_block():
    wh, st = load_warehouse_from_yaml("assets/maps/mini_warehouse.yaml")
    r1 = RobotState("R1", (1, 1), status=RobotStatus.MOVING_TO_PICKUP, active_order_id="O1")
    o1 = Order("O1", 1, 30, 1, (4, 0), "P1", 2.0, assigned_robot_id="R1", status=OrderStatus.ASSIGNED)
    state = SimulationState(0, wh, {"R1": r1}, {"O1": o1}, st)

    class WindowedRHCRPlanner(BasePathPlanner):
        def plan_paths(self, state, goals, reservations=None):
            if state.tick == 1:
                return {"R1": [(1, 1), (2, 1), (3, 1), (4, 1)]}, []
            return {}, []

    fi = FaultInjector([ScheduledFault(2, FaultType.AISLE_BLOCKED, target_cells=[(3, 1)], duration_ticks=5)])
    engine = SimulationEngine(
        state=state,
        path_planner=WindowedRHCRPlanner(),
        task_allocator=MockTaskAllocator(),
        energy_manager=MockEnergyManager(),
        fault_injector=fi,
    )
    engine.run(3)
    assert r1.position == (2, 1)
    assert r1.wait_ticks >= 1
    assert state.is_cell_traversable((3, 1)) is False
    assert (3, 1) not in state.get_walkable_neighbors((2, 1))


def test_insufficient_battery_blocks_dropoff_and_charger_arrival_does_not_brick_station():
    # 1. Yetersiz batarya (0.05 < 0.15) ile teslim tamamlanmamali
    wh, st = load_warehouse_from_yaml("assets/maps/mini_warehouse.yaml")
    r1 = RobotState(
        "R1",
        st["P1"].position,
        status=RobotStatus.CARRYING,
        active_order_id="O1",
        battery_soc=0.05,
        load_weight=5.0,
    )
    o1 = Order("O1", 1, 30, 1, (2, 0), "P1", 5.0, assigned_robot_id="R1", status=OrderStatus.PICKED_UP)
    state = SimulationState(0, wh, {"R1": r1}, {"O1": o1}, st)
    eng = SimulationEngine(
        state=state,
        path_planner=MockPathPlanner(),
        task_allocator=MockTaskAllocator(),
        energy_manager=MockEnergyManager(),
        config=EngineConfig(dropoff_duration_ticks=1, action_battery_drain=0.15),
    )
    eng.verifier.picked_up_verified.add("O1")
    eng.step()
    assert o1.status == OrderStatus.PICKED_UP
    assert r1.status == RobotStatus.BROKEN
    assert r1.battery_soc == 0.0

    # 2. Sinir pille (0.15 < 0.20) musait sarj istasyonuna ulasan robot C1'i tikamadan sarja gecmeli
    wh2, st2 = load_warehouse_from_yaml("assets/maps/mini_warehouse.yaml")
    r2 = RobotState("R1", (5, 2), battery_soc=0.15)
    state2 = SimulationState(0, wh2, {"R1": r2}, {}, st2)
    eng2 = SimulationEngine(
        state=state2,
        path_planner=MockPathPlanner(),
        task_allocator=MockTaskAllocator(),
        energy_manager=MockEnergyManager(low_battery_threshold=20.0),
        config=EngineConfig(charge_rate_per_tick=10.0),
    )
    eng2.step()
    assert r2.position == st2["C1"].position
    assert r2.status == RobotStatus.CHARGING
    assert st2["C1"].position not in state2.blocked_cells
    eng2.step()
    assert r2.battery_soc >= 10.0


def test_moving_to_charge_reroutes_when_target_charger_becomes_blocked():
    wh, st = load_warehouse_from_yaml("assets/maps/standard_bidirectional.yaml")
    robots = {
        "R1": RobotState("R1", (13, 3), battery_soc=15.0),
        "R_blk": RobotState("R_blk", st["C1"].position),
    }
    state = SimulationState(0, wh, robots, {}, st)
    fi = FaultInjector([ScheduledFault(2, FaultType.BREAKDOWN, target_robot_id="R_blk")])
    eng = SimulationEngine(
        state=state,
        path_planner=MockPathPlanner(),
        task_allocator=MockTaskAllocator(),
        energy_manager=MockEnergyManager(low_battery_threshold=20.0),
        fault_injector=fi,
    )
    eng.step()
    assert robots["R1"].target_charging_station_id == "C1"

    # 2. tick'te C1 arizali robotla tikanir; R1 serbest kalip C2'ye yonlendirilmelidir
    eng.step()
    assert robots["R1"].target_charging_station_id == "C2"
    assert robots["R1"].status == RobotStatus.MOVING_TO_CHARGE


def test_order_map_validation_and_tick0_initial_state_verification():
    # Haritayla uyumsuz veri seti (asymmetric_bottleneck'te P3 yok) aninda ValueError vermeli
    wh_ab, st_ab = load_warehouse_from_yaml("assets/maps/asymmetric_bottleneck.yaml")
    sample_orders = load_orders_from_json("assets/datasets/sample_poisson_orders.json")
    s_bad_ds = SimulationState(0, wh_ab, {"R1": RobotState("R1", (1, 1))}, {}, st_ab)
    eng_bad = SimulationEngine(
        state=s_bad_ds,
        path_planner=MockPathPlanner(),
        task_allocator=MockTaskAllocator(),
        energy_manager=MockEnergyManager(),
        order_generator=StaticOrderReplay(sample_orders),
    )
    with pytest.raises(ValueError, match="Gecersiz siparis"):
        eng_bad.run(10)

    # Baslangic (Tick 0) dugum carpismasi ve duvar ustu dogum yakalanmali
    wh, st = load_warehouse_from_yaml("assets/maps/mini_warehouse.yaml")
    s_overlap = SimulationState(
        0, wh, {"R1": RobotState("R1", (1, 1)), "R2": RobotState("R2", (1, 1))}, {}, st
    )
    with pytest.raises(InvariantViolationError, match="Baslangic dugum carpismasi"):
        SimulationEngine(s_overlap, MockPathPlanner(), MockTaskAllocator(), MockEnergyManager())

    s_wall = SimulationState(0, wh, {"R1": RobotState("R1", (0, 0))}, {}, st)
    with pytest.raises(InvariantViolationError, match="Yasak/duvar"):
        SimulationEngine(s_wall, MockPathPlanner(), MockTaskAllocator(), MockEnergyManager())


def test_manual_fault_events_logged_and_wait_spam_deduplicated():
    wh, st = load_warehouse_from_yaml("assets/maps/mini_warehouse.yaml")
    state = SimulationState(0, wh, {"R1": RobotState("R1", (1, 1))}, {}, st)
    fi = FaultInjector()
    eng = SimulationEngine(
        state=state,
        path_planner=MockPathPlanner(),
        task_allocator=MockTaskAllocator(),
        energy_manager=MockEnergyManager(),
        fault_injector=fi,
    )
    eng.step()
    fi.trigger_breakdown(state, "R1", reason="canli manuel ariza")
    summary = eng.step()
    assert any("canli manuel ariza" in e.reason for e in eng.event_log)
    assert any("canli manuel ariza" in e.reason for e in summary.events)

    # Engine sarmalayici metodu da calismali
    wh2, st2 = load_warehouse_from_yaml("assets/maps/mini_warehouse.yaml")
    s2 = SimulationState(0, wh2, {"R1": RobotState("R1", (1, 1))}, {}, st2)
    eng2 = SimulationEngine(s2, MockPathPlanner(), MockTaskAllocator(), MockEnergyManager())
    ev = eng2.trigger_degraded("R1", speed_divisor=2, duration_ticks=2)
    eng2.step()
    assert ev in eng2.event_log

    # Tekrarli bekleme olaylari durum gecisinde 1 kez uretilmeli (spam onlenmeli)
    wh3, st3 = load_warehouse_from_yaml("assets/maps/asymmetric_bottleneck.yaml")
    r_iso = RobotState("R1", (1, 5), status=RobotStatus.CARRYING, active_order_id="O1")
    o_iso = Order("O1", 1, 50, 1, (2, 2), "P1", 3.0, assigned_robot_id="R1", status=OrderStatus.PICKED_UP)
    s3 = SimulationState(0, wh3, {"R1": r_iso}, {"O1": o_iso}, st3, blocked_cells={(11, 5)})
    eng3 = SimulationEngine(s3, MockPathPlanner(), MockTaskAllocator(), MockEnergyManager())
    eng3.verifier.picked_up_verified.add("O1")
    eng3.run(15)
    yielding_events = [e for e in eng3.event_log if e.category == EventCategory.YIELDING]
    assert len(yielding_events) <= 2


def test_kpi_zero_completion_fairness_heatmap_preemption_count_and_fault_validation():
    wh, st = load_warehouse_from_yaml("assets/maps/mini_warehouse.yaml")
    o_due = Order("O1", 1, 2, 1, (2, 0), "P1", 3.0)
    state = SimulationState(
        0,
        wh,
        {"R1": RobotState("R1", (1, 1)), "R2": RobotState("R2", (5, 3))},
        {"O1": o_due},
        st,
    )
    fi = FaultInjector([ScheduledFault(2, FaultType.BREAKDOWN, target_robot_id="R1")])
    eng = SimulationEngine(
        state=state,
        path_planner=MockPathPlanner(),
        task_allocator=MockTaskAllocator(),
        energy_manager=MockEnergyManager(),
        fault_injector=fi,
    )
    # 0 tamamlanan sipariste jain_fairness_index 0.0 olmali (MOO istismarini onle)
    assert eng.build_kpi_summary()["jain_fairness_index"] == 0.0

    eng.run(4)
    kpi = eng.build_kpi_summary()
    assert kpi["reassigned_orders"] == 1
    assert kpi["overdue_active_orders"] >= 1
    assert kpi["uncompleted_tardiness"] > 0
    heatmap = eng.get_congestion_heatmap()
    assert len(heatmap["visits"]) > 0

    with pytest.raises(ValueError, match="speed_divisor"):
        FaultInjector().trigger_degraded(state, "R2", speed_divisor=1)
    with pytest.raises(ValueError, match="speed_divisor"):
        ScheduledFault(1, FaultType.DEGRADED, target_robot_id="R2", speed_divisor=1)
    with pytest.raises(ValueError, match="trigger_tick"):
        ScheduledFault(0, FaultType.BREAKDOWN, target_robot_id="R2")


def test_build_simulation_from_yaml_is_deterministic_and_completes_orders(
    monkeypatch: pytest.MonkeyPatch,
):
    def run_cfg() -> dict:
        eng, cfg = build_simulation_from_yaml("simulation/configs/default_sim.yaml")
        eng.run(cfg.horizon_ticks)
        kpi = eng.build_kpi_summary()
        kpi.pop("latency_ms")
        return kpi

    run_a = run_cfg()
    run_b = run_cfg()
    assert run_a == run_b
    assert run_a["completed_orders"] > 0

    # Alt dizinden (simulation/) calistirildiginda da goreli map_path sorunsuz cozulmeli
    cfg_abs = Path("simulation/configs/default_sim.yaml").resolve()
    monkeypatch.chdir("simulation")
    eng_sub, _ = build_simulation_from_yaml(cfg_abs)
    eng_sub.step()
    eng_sub.trigger_breakdown("R01", reason="duraklatilmis-ariza")
    snap_paused = eng_sub.to_snapshot(include_static_map=False)
    assert any("duraklatilmis-ariza" in e["reason"] for e in snap_paused["events"])
    eng_sub.step()
    assert sum(1 for e in eng_sub.event_log if "duraklatilmis-ariza" in e.reason) == 1
