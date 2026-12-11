from pathlib import Path
import pytest

from src.core import (
    ArrivalProfile,
    BaseEnergyManager,
    BasePathPlanner,
    BaseTaskAllocator,
    DecisionEvent,
    EngineConfig,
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
    StateVerifier,
    StaticOrderReplay,
    load_warehouse_from_dict,
    load_warehouse_from_yaml,
)
from src.core.mocks import MockEnergyManager, MockPathPlanner, MockTaskAllocator
from src.core.warehouse import build_standard_bidirectional_spec


def test_stage4_allocation_guards_prevent_charger_leak_and_double_assign():
    wh, st = load_warehouse_from_yaml("assets/maps/mini_warehouse.yaml")
    r1 = RobotState(
        "R1",
        st["C1"].position,
        status=RobotStatus.CHARGING,
        target_charging_station_id="C1",
        battery_soc=50.0,
    )
    r2 = RobotState("R2", (1, 1), status=RobotStatus.IDLE, battery_soc=80.0)
    st["C1"].active_robots.append("R1")
    orders = {
        "O1": Order("O1", 1, 30, 1, (2, 0), "P1", 3.0),
        "O2": Order("O2", 1, 30, 1, (4, 4), "P1", 4.0),
        "O3": Order("O3", 1, 30, 1, (2, 4), "P1", 2.0),
    }
    state = SimulationState(0, wh, {"R1": r1, "R2": r2}, orders, st)

    class AggressiveAllocator(BaseTaskAllocator):
        def allocate(self, state, orders, cost_fn=None):
            # R1 sarjda (reddedilmeli), R2'ye iki siparis birden (yalniz ilki kabul edilmeli)
            return {"O1": "R1", "O2": "R2", "O3": "R2"}, []

    engine = SimulationEngine(state, MockPathPlanner(), AggressiveAllocator(), MockEnergyManager())
    engine.run(2)

    assert r1.status == RobotStatus.CHARGING
    assert "R1" in st["C1"].active_robots
    assert orders["O1"].status == OrderStatus.PENDING
    assert orders["O2"].assigned_robot_id == "R2"
    assert orders["O3"].status == OrderStatus.PENDING


def test_station_queue_proximity_and_charger_redirect_cleanup():
    wh, st = load_warehouse_from_yaml("assets/maps/standard_bidirectional.yaml")
    st["P1"].active_robots.append("R_occ")
    robots = {
        "R_occ": RobotState("R_occ", st["P1"].position, status=RobotStatus.IDLE),
        "R_far": RobotState("R_far", (14, 9), status=RobotStatus.CARRYING, active_order_id="O1", load_weight=5.0),
        "R_near": RobotState("R_near", (1, 2), status=RobotStatus.CARRYING, active_order_id="O2", load_weight=5.0),
    }
    orders = {
        "O1": Order("O1", 1, 50, 1, (3, 2), "P1", 5.0, assigned_robot_id="R_far", status=OrderStatus.PICKED_UP),
        "O2": Order("O2", 1, 50, 1, (3, 2), "P1", 5.0, assigned_robot_id="R_near", status=OrderStatus.PICKED_UP),
    }
    state = SimulationState(0, wh, robots, orders, st)

    class WaitPlanner(BasePathPlanner):
        def plan_paths(self, state, goals, reservations=None):
            return {rid: [r.position, r.position] for rid, r in state.robots.items()}, []

    eng = SimulationEngine(state, WaitPlanner(), MockTaskAllocator(), MockEnergyManager())
    eng.verifier.picked_up_verified.update({"O1", "O2"})
    eng.step()
    assert "R_far" not in st["P1"].queue
    assert "R_near" in st["P1"].queue

    # Sarj istasyonu degistirildiginde eski istasyon active/queue temizlenmeli
    wh2, st2 = load_warehouse_from_yaml("assets/maps/standard_bidirectional.yaml")
    st2["C1"].active_robots.append("R1")
    r1 = RobotState("R1", st2["C1"].position, status=RobotStatus.CHARGING, target_charging_station_id="C1", battery_soc=50.0)
    state2 = SimulationState(0, wh2, {"R1": r1}, {}, st2)

    class RedirectEnergy(MockEnergyManager):
        def decide_charging(self, state):
            return {"R1": "C2"}, []

    eng2 = SimulationEngine(state2, MockPathPlanner(), MockTaskAllocator(), RedirectEnergy())
    eng2.run(2)
    assert "R1" not in st2["C1"].active_robots
    assert "R1" not in st2["C1"].queue
    assert r1.target_charging_station_id == "C2"


def test_zero_battery_initial_idle_robot_does_not_move_or_crash():
    wh, st = load_warehouse_from_yaml("assets/maps/mini_warehouse.yaml")
    r1 = RobotState("R1", (1, 1), battery_soc=0.0, status=RobotStatus.IDLE)
    o1 = Order("O1", 1, 30, 1, (2, 0), "P1", 2.0)
    state = SimulationState(0, wh, {"R1": r1}, {"O1": o1}, st)
    engine = SimulationEngine(state, MockPathPlanner(), MockTaskAllocator(), MockEnergyManager())

    engine.step()
    assert r1.status == RobotStatus.BROKEN
    assert r1.position == (1, 1)
    assert (1, 1) in state.blocked_cells
    assert engine.build_kpi_summary()["battery_depletion_count"] == 1


def test_yaml_null_sections_and_fault_yaml_parsing(tmp_path: Path):
    null_yaml = tmp_path / "null_sections.yaml"
    null_yaml.write_text("engine:\norder_generator:\nfaults:\n", encoding="utf-8")
    assert EngineConfig.from_yaml(null_yaml).pickup_duration_ticks == 1
    assert OrderGeneratorConfig.from_yaml(null_yaml).seed == 42
    assert FaultInjector.from_yaml(null_yaml)._scheduled == []

    full_faults_yaml = tmp_path / "faults.yaml"
    full_faults_yaml.write_text(
        "faults:\n"
        "  - trigger_tick: 2\n"
        "    fault_type: breakdown\n"
        "    target_robot_id: R1\n"
        "    duration_ticks: 3\n"
        "  - trigger_tick: 4\n"
        "    fault_type: aisle_blocked\n"
        "    target_cells: [[3, 1]]\n"
        "    duration_ticks: 2\n",
        encoding="utf-8",
    )
    inj = FaultInjector.from_yaml(full_faults_yaml)
    assert len(inj._scheduled) == 2
    assert inj._scheduled[0].fault_type == FaultType.BREAKDOWN
    assert inj._scheduled[1].target_cells == [(3, 1)]


def test_mock_energy_avoids_blocked_charger_and_unreachable_path_message():
    wh, st = load_warehouse_from_yaml("assets/maps/standard_bidirectional.yaml")
    r_brk = RobotState("R_brk", st["C1"].position, status=RobotStatus.BROKEN)
    r_low = RobotState("R_low", (14, 3), status=RobotStatus.IDLE, battery_soc=15.0)
    state = SimulationState(
        1, wh, {"R_brk": r_brk, "R_low": r_low}, {}, st, blocked_cells={st["C1"].position}
    )
    decs, _ = MockEnergyManager().decide_charging(state)
    assert decs == {"R_low": "C2"}

    wh_ab, st_ab = load_warehouse_from_yaml("assets/maps/asymmetric_bottleneck.yaml")
    r_iso = RobotState("R1", (1, 5), status=RobotStatus.CARRYING, active_order_id="O1")
    s_ab = SimulationState(1, wh_ab, {"R1": r_iso}, {}, st_ab, blocked_cells={(11, 5)})
    _, evs = MockPathPlanner().plan_paths(s_ab, {"R1": st_ab["P1"].position})
    assert any("ulasilabilir yol bulunamadigi" in e.reason for e in evs)


def test_verifier_cap2_edge_swap_forged_pickup_ghost_station_and_downgrade():
    # 1. cell_capacity=2 altinda kenar takasi yakalanmali
    wh_c2, st_c2 = load_warehouse_from_dict(
        {"name": "c2", "default_cell_capacity": 2, "layout": ["####", "#..#", "####"]}
    )
    v = StateVerifier()
    prev = {"R1": (1, 1), "R2": (1, 1), "R3": (2, 1), "R4": (2, 1)}
    st_swap = SimulationState(
        1,
        wh_c2,
        {
            "R1": RobotState("R1", (2, 1)),
            "R2": RobotState("R2", (1, 1)),
            "R3": RobotState("R3", (1, 1)),
            "R4": RobotState("R4", (2, 1)),
        },
        {},
        st_c2,
    )
    with pytest.raises(InvariantViolationError, match="Kenar takas"):
        v.verify_tick(st_swap, prev)

    # 2. Sahte PICKED_UP ve hayalet istasyon kaydi yakalanmali
    wh, st = load_warehouse_from_yaml("assets/maps/mini_warehouse.yaml")
    v2 = StateVerifier()
    s_pick = SimulationState(
        1,
        wh,
        {"R1": RobotState("R1", (5, 3), status=RobotStatus.CARRYING, active_order_id="O1")},
        {"O1": Order("O1", 1, 30, 1, (2, 0), "P1", 2.0, assigned_robot_id="R1", status=OrderStatus.PICKED_UP)},
        st,
    )
    with pytest.raises(InvariantViolationError, match="Sahte PICKED_UP"):
        v2.verify_tick(s_pick, {"R1": (5, 3)})

    st["C1"].active_robots.append("R1")
    s_ghost = SimulationState(1, wh, {"R1": RobotState("R1", (5, 3))}, {}, st)
    with pytest.raises(InvariantViolationError, match="Hayalet istasyon"):
        v2.verify_tick(s_ghost, {"R1": (5, 3)})

    # 3. COMPLETED siparisin geriye alinmasi ve gecersiz batarya yakalanmali
    v3 = StateVerifier()
    v3.completed_verified.add("O1")
    s_down = SimulationState(
        2,
        wh,
        {"R1": RobotState("R1", (1, 1))},
        {"O1": Order("O1", 1, 30, 1, (2, 0), "P1", 2.0, status=OrderStatus.PENDING)},
        {},
    )
    with pytest.raises(InvariantViolationError, match="geriye alindi"):
        v3.verify_tick(s_down, {"R1": (1, 1)})

    s_over = SimulationState(1, wh, {"R1": RobotState("R1", (1, 1), battery_soc=105.0)}, {}, {})
    with pytest.raises(InvariantViolationError, match="Gecersiz batarya"):
        StateVerifier().verify_tick(s_over, {"R1": (1, 1)})


def test_fault_injector_recovery_deferred_for_zero_battery_and_overlapping_degraded():
    wh, st = load_warehouse_from_yaml("assets/maps/mini_warehouse.yaml")
    r1 = RobotState("R1", (1, 1), battery_soc=0.0, status=RobotStatus.BROKEN)
    state = SimulationState(1, wh, {"R1": r1}, {}, st)
    fi = FaultInjector()
    ev_b = fi.trigger_breakdown(state, "R1", duration_ticks=1)
    state.tick = 2
    ev_r = fi.recover_fault(state, ev_b.metadata["fault_id"])
    assert ev_r is not None
    assert ev_r.metadata["recovered"] is False
    assert "RECOVERY_DEFERRED" in ev_r.reason

    r2 = RobotState("R2", (2, 1), battery_soc=80.0)
    state2 = SimulationState(1, wh, {"R2": r2}, {}, st)
    fi2 = FaultInjector()
    ev_d1 = fi2.trigger_degraded(state2, "R2", speed_divisor=2, duration_ticks=2)
    fi2.trigger_degraded(state2, "R2", speed_divisor=3, duration_ticks=5)
    state2.tick = 3
    ev_rec = fi2.recover_fault(state2, ev_d1.metadata["fault_id"])
    assert ev_rec is not None
    assert ev_rec.metadata["recovered"] is False
    assert state2.robots["R2"].is_degraded is True
    assert state2.robots["R2"].speed_divisor == 3


def test_role_hooks_load_energy_cccv_cost_fn_reservations_and_delta_snapshot():
    wh, st = load_warehouse_from_yaml("assets/maps/mini_warehouse.yaml")
    hook_calls = {"cost_fn": 0, "reservations": 0, "contingency": 0, "drain": 0, "charge": 0}

    class HookEnergy(BaseEnergyManager):
        def evaluate_energy(self, robot, task, state):
            return 1.0

        def decide_charging(self, state):
            return {}, []

        def compute_moo_score(self, metrics):
            return 1.0

        def compute_step_drain(self, robot, moved, turned, did_action, default_drain):
            hook_calls["drain"] += 1
            return default_drain * 2.0

        def compute_charge_delta(self, robot, default_rate):
            hook_calls["charge"] += 1
            return default_rate * 0.5  # CC-CV benzeri azaltma

    class HookAllocator(MockTaskAllocator):
        def allocate(self, state, orders, cost_fn=None):
            if cost_fn is not None and orders:
                hook_calls["cost_fn"] += 1
                _ = cost_fn(next(iter(state.robots.values())), orders[0], state)
            return super().allocate(state, orders, cost_fn)

    class HookPlanner(MockPathPlanner):
        def plan_paths(self, state, goals, reservations=None):
            if reservations is not None:
                hook_calls["reservations"] += 1
            return super().plan_paths(state, goals, reservations)

    def custom_contingency(state: SimulationState) -> list[DecisionEvent]:
        hook_calls["contingency"] += 1
        return []

    # Agir yuk tasiyan R_heavy vs bos R_light enerji farki + R_ch CC-CV sarji
    robots = {
        "R_heavy": RobotState("R_heavy", (1, 1), status=RobotStatus.CARRYING, load_weight=10.0, active_order_id="O_done"),
        "R_light": RobotState("R_light", (1, 3), status=RobotStatus.IDLE),
        "R_ch": RobotState("R_ch", st["C1"].position, status=RobotStatus.CHARGING, target_charging_station_id="C1", battery_soc=80.0),
    }
    st["C1"].active_robots.append("R_ch")
    orders = {
        "O_done": Order("O_done", 1, 50, 1, (2, 0), "P1", 10.0, assigned_robot_id="R_heavy", status=OrderStatus.PICKED_UP),
        "O_new": Order("O_new", 1, 50, 1, (4, 4), "P1", 1.0),
    }
    state = SimulationState(0, wh, robots, orders, st)
    eng = SimulationEngine(
        state=state,
        path_planner=HookPlanner(),
        task_allocator=HookAllocator(),
        energy_manager=HookEnergy(),
        config=EngineConfig(step_battery_drain=0.2, load_energy_coeff=0.05, charge_rate_per_tick=10.0),
        allocation_cost_fn=lambda r, o, s: 1.0,
        path_reservations={"test": True},
        contingency_handler=custom_contingency,
    )
    eng.verifier.picked_up_verified.add("O_done")
    eng.step()

    assert hook_calls["cost_fn"] == 1
    assert hook_calls["reservations"] == 1
    assert hook_calls["contingency"] == 1
    assert hook_calls["drain"] >= 2
    assert hook_calls["charge"] == 1
    assert robots["R_ch"].battery_soc == pytest.approx(85.0)
    assert robots["R_heavy"].total_energy_consumed > robots["R_light"].total_energy_consumed

    delta_snap = eng.to_snapshot(include_static_map=False)
    assert "cells" not in delta_snap["warehouse"]
    static_map = eng.get_static_map_payload()
    assert "cells" in static_map


def test_validations_in_warehouse_order_generator_and_replay_immutability():
    with pytest.raises(ValueError):
        build_standard_bidirectional_spec(num_rack_blocks=0, shelf_height=3)
    with pytest.raises(ValueError):
        load_warehouse_from_dict({"name": "bad", "layout": ["###", "#.#", "###"], "one_way_rows": {1: "right"}})
    with pytest.raises(ValueError):
        OrderGeneratorConfig(profile=ArrivalProfile.BURST, burst_period=0)
    with pytest.raises(ValueError):
        OrderGeneratorConfig(profile=ArrivalProfile.BURST, burst_period=10, burst_duration=20)
    with pytest.raises(ValueError):
        ScheduledFault(1, FaultType.BREAKDOWN, target_robot_id="R1", duration_ticks=0)

    # BURST profilinin yogun saatte daha fazla siparis urettigini dogrula
    wh, st = load_warehouse_from_yaml("assets/maps/standard_bidirectional.yaml")
    og = OrderGenerator(
        wh,
        st,
        OrderGeneratorConfig(seed=7, profile=ArrivalProfile.BURST, base_rate=0.5, burst_multiplier=4.0, burst_period=50, burst_duration=25),
    )
    orders = og.generate_horizon(200)
    burst_orders = sum(1 for o in orders if (o.arrival_time - 1) % 50 < 25)
    quiet_orders = len(orders) - burst_orders
    assert burst_orders > quiet_orders * 2

    # StaticOrderReplay dis mutasyondan etkilenmemeli
    raw_order = Order("O1", 1, 20, 1, (3, 2), "P1", 2.0, status=OrderStatus.COMPLETED)
    replay = StaticOrderReplay([raw_order])
    assert replay(1)[0].status == OrderStatus.PENDING
