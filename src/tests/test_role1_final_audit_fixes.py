from __future__ import annotations

from pathlib import Path
import pytest

import src.core as core_pkg
from src.core import (
    ArrivalProfile,
    AssignmentTravelEstimate,
    BaseEnergyManager,
    BasePathPlanner,
    BaseTaskAllocator,
    CellType,
    Direction,
    EngineConfig,
    EventCategory,
    FaultInjector,
    FaultType,
    InvariantViolationError,
    Order,
    OrderGeneratorConfig,
    OrderStatus,
    RobotState,
    RobotStatus,
    ScenarioConfig,
    ScheduledFault,
    SimulationEngine,
    SimulationState,
    StateVerifier,
    StationState,
    build_simulation_from_yaml,
    load_warehouse_from_dict,
    load_warehouse_from_yaml,
)
from src.core.mocks import MockEnergyManager, MockPathPlanner, MockTaskAllocator
from src.scheduling.contingency_handler import ContingencyHandler


class _NoopAllocator(BaseTaskAllocator):
    def allocate(self, state, orders, cost_fn=None):
        return {}, []


class _NoopEnergy(BaseEnergyManager):
    def evaluate_energy(self, robot, task, state):
        return 0.0

    def decide_charging(self, state):
        return {}, []

    def compute_moo_score(self, metrics):
        return 0.0


def test_assignment_travel_estimate_exported_and_from_dict_loaders() -> None:
    assert "AssignmentTravelEstimate" in core_pkg.__all__
    est = AssignmentTravelEstimate(routing_cost=5.0, elapsed_ticks=3.0)
    assert est.routing_cost == 5.0 and est.elapsed_ticks == 3.0

    sc = ScenarioConfig.from_dict({"scenario": {"num_robots": 4, "seed": 77}})
    assert sc.num_robots == 4 and sc.seed == 77
    assert ScenarioConfig.from_dict(None).num_robots == 6

    ec = EngineConfig.from_dict({"engine": {"pickup_duration_ticks": 2}})
    assert ec.pickup_duration_ticks == 2
    assert EngineConfig.from_dict(None).pickup_duration_ticks == 1

    og = OrderGeneratorConfig.from_dict({"order_generator": {"profile": "POISSON"}}, default_seed=99)
    assert og.seed == 99 and og.profile == ArrivalProfile.POISSON

    fi = FaultInjector.from_dict(
        {
            "faults": [
                {"tick": 3, "fault_type": "breakdown", "robot_id": "R1"},
                {"tick": 5, "fault_type": "aisle_blocked", "cells": [[1, 1]]},
            ]
        }
    )
    sched = fi.get_scheduled_faults()
    assert len(sched) == 2
    assert sched[0].target_robot_id == "R1" and sched[0].trigger_tick == 3
    assert sched[1].target_cells == [(1, 1)] and sched[1].trigger_tick == 5


def test_order_generator_config_profile_normalization_and_validation() -> None:
    cfg_p = OrderGeneratorConfig(profile="POISSON")
    assert cfg_p.profile is ArrivalProfile.POISSON

    cfg_b = OrderGeneratorConfig(profile="  Burst ")
    assert cfg_b.profile is ArrivalProfile.BURST

    with pytest.raises(ValueError, match="Gecersiz siparis varis profili"):
        OrderGeneratorConfig(profile="poissnn")


def test_warehouse_station_capacities_validation() -> None:
    with pytest.raises(ValueError, match="station_capacities"):
        load_warehouse_from_dict(
            {
                "name": "bad_pick_cap",
                "layout": ["####", "#PC#", "####"],
                "station_capacities": {"picking": 0, "charging": 1},
            }
        )

    with pytest.raises(ValueError, match="station_capacities"):
        load_warehouse_from_dict(
            {
                "name": "bad_chg_cap",
                "layout": ["####", "#PC#", "####"],
                "station_capacities": {"picking": 1, "charging": -2},
            }
        )


def test_fault_injector_preserves_external_blocked_cells_and_validates_empty_aisle_block() -> None:
    wh, st = load_warehouse_from_yaml("assets/maps/mini_warehouse.yaml")
    state = SimulationState(
        tick=0,
        warehouse=wh,
        robots={"R1": RobotState("R1", (1, 1))},
        stations=st,
        blocked_cells={(2, 2)},
    )
    fi = FaultInjector()

    ev_brk = fi.trigger_breakdown(state, "R1", duration_ticks=3)
    assert (2, 2) in state.blocked_cells and (1, 1) in state.blocked_cells
    assert len(fi.get_active_faults()) == 1
    assert len(fi.get_pending_manual_events()) == 1

    # Harici hucreyle cakisan aisle_block bile kurtarilinca harici hucreyi korumali
    ev_blk = fi.trigger_aisle_block(state, [(2, 2)], duration_ticks=2)
    fi.recover_fault(state, ev_blk.metadata["fault_id"])
    assert (2, 2) in state.blocked_cells

    fi.recover_fault(state, ev_brk.metadata["fault_id"])
    assert state.blocked_cells == {(2, 2)}

    # Harita disi / bos hucre listesi reddedilmeli
    with pytest.raises(ValueError, match="gecerli hucre"):
        fi.trigger_aisle_block(state, [(999, 999)])

    fi.add_scheduled_fault(ScheduledFault(trigger_tick=2, fault_type=FaultType.BREAKDOWN, target_robot_id="R1"))
    assert len(fi.get_scheduled_faults()) == 1


def test_fault_injector_recover_restores_charger_reservation_or_clears_blocked_charger() -> None:
    wh, st = load_warehouse_from_yaml("assets/maps/mini_warehouse.yaml")
    c_pos = st["C1"].position
    r1 = RobotState("R1", (1, 1), status=RobotStatus.MOVING_TO_CHARGE, target_charging_station_id="C1", charging_target_soc=80.0)
    state = SimulationState(tick=5, warehouse=wh, robots={"R1": r1}, stations=st)
    fi = FaultInjector()

    ev = fi.trigger_breakdown(state, "R1")
    assert "R1" not in st["C1"].reservations
    fi.recover_fault(state, ev.metadata["fault_id"])
    assert r1.status == RobotStatus.MOVING_TO_CHARGE
    assert "R1" in st["C1"].reservations

    # Hedef sarj istasyonu tikaliysa kurtarmada hedef temizlenip IDLE olmali
    ev2 = fi.trigger_breakdown(state, "R1")
    fi.trigger_aisle_block(state, [c_pos])
    fi.recover_fault(state, ev2.metadata["fault_id"])
    assert r1.status == RobotStatus.IDLE
    assert r1.target_charging_station_id is None
    assert r1.charging_target_soc == pytest.approx(100.0)


def test_paused_breakdown_and_recover_clears_stale_active_actions() -> None:
    wh, st = load_warehouse_from_yaml("assets/maps/mini_warehouse.yaml")
    rack = next(p for p, c in wh.cells.items() if c == CellType.RACK)
    ps = next(sid for sid, x in st.items() if x.station_type == CellType.PICKING_STATION)
    o1 = Order("O1", 0, 100, 1, rack, ps, 5.0, status=OrderStatus.ASSIGNED, assigned_robot_id="R1")
    r1 = RobotState("R1", rack, status=RobotStatus.MOVING_TO_PICKUP, active_order_id="O1")
    state = SimulationState(0, wh, {"R1": r1}, {"O1": o1}, st)
    engine = SimulationEngine(
        state,
        MockPathPlanner(),
        _NoopAllocator(),
        _NoopEnergy(),
        config=EngineConfig(pickup_duration_ticks=3, enable_fault_preemption=False),
    )

    engine.step()
    assert "R1" in engine._active_actions

    ev = engine.trigger_breakdown("R1")
    assert "R1" not in engine._active_actions
    engine.recover_fault(ev.metadata["fault_id"])
    assert "R1" not in engine._active_actions


def test_degraded_handover_no_livelock_and_replacement_path_cleanup() -> None:
    wh, st = load_warehouse_from_yaml("assets/maps/mini_warehouse.yaml")
    rack = next(p for p, c in wh.cells.items() if c == CellType.RACK)
    ps = next(sid for sid, x in st.items() if x.station_type == CellType.PICKING_STATION)

    # 1. Tek DEGRADED robot ve yedek aday yokken sonsuz reclaim-reassign olmamali
    o1 = Order("O1", 0, 100, 1, rack, ps, 5.0)
    r1 = RobotState("R1", (1, 1), is_degraded=True, speed_divisor=2)
    state = SimulationState(0, wh, {"R1": r1}, {"O1": o1}, st)
    engine = SimulationEngine(
        state,
        MockPathPlanner(),
        MockTaskAllocator(),
        _NoopEnergy(),
        handover_policy=ContingencyHandler(degraded_after_ticks=1),
    )
    engine.run(6)
    assert o1.reassignment_count == 0
    assert o1.assigned_robot_id == "R1"

    # 2. Saglikli yedek aday varsa devir yapilmali ve yedegin eski yolu/sarj hedefi temizlenmeli
    wh2, st2 = load_warehouse_from_yaml("assets/maps/mini_warehouse.yaml")
    o2 = Order("O2", 0, 100, 1, rack, ps, 5.0, status=OrderStatus.ASSIGNED, assigned_robot_id="R1")
    r_src = RobotState("R1", (1, 1), status=RobotStatus.MOVING_TO_PICKUP, active_order_id="O2", is_degraded=True, speed_divisor=2)
    r_rep = RobotState("R2", (2, 1), status=RobotStatus.IDLE, path=[(2, 1), (3, 1), (4, 1)], charging_target_soc=80.0)
    state2 = SimulationState(0, wh2, {"R1": r_src, "R2": r_rep}, {"O2": o2}, st2)
    engine2 = SimulationEngine(
        state2,
        MockPathPlanner(),
        _NoopAllocator(),
        _NoopEnergy(),
        handover_policy=ContingencyHandler(degraded_after_ticks=1),
    )
    engine2.step()
    assert o2.assigned_robot_id == "R2"
    assert o2.reassignment_count == 1
    assert r_rep.charging_target_soc == pytest.approx(100.0)


def test_verifier_catches_custom_contingency_forged_dropoff_charging_and_order_links() -> None:
    wh, st = load_warehouse_from_yaml("assets/maps/mini_warehouse.yaml")
    rack = (2, 0)
    p_pos = st["P1"].position

    # 1. Ozel contingency_handler PICKED_UP -> ASSIGNED donusumunde picked_up_verified temizlenmeli
    v = StateVerifier()
    o1 = Order("O1", 1, 50, 1, rack, "P1", 2.0, status=OrderStatus.PICKED_UP, assigned_robot_id="R1")
    r1 = RobotState("R1", rack, status=RobotStatus.CARRYING, active_order_id="O1")
    r2 = RobotState("R2", p_pos, status=RobotStatus.IDLE)
    s = SimulationState(1, wh, {"R1": r1, "R2": r2}, {"O1": o1}, st)
    v.verify_tick(s, {"R1": rack, "R2": p_pos})
    assert "O1" in v.picked_up_verified

    # Ozel handler siparisi R2'ye ASSIGNED olarak devretti (verifier'a dokunmadan)
    s.tick = 2
    r1.active_order_id = None
    r1.status = RobotStatus.BROKEN
    o1.status = OrderStatus.ASSIGNED
    o1.assigned_robot_id = "R2"
    r2.active_order_id = "O1"
    r2.status = RobotStatus.MOVING_TO_PICKUP
    v.verify_tick(s, {"R1": rack, "R2": p_pos})
    assert "O1" not in v.picked_up_verified

    # R2 rafa gitmeden COMPLETED yaparsa yakalanmali
    s.tick = 3
    o1.status = OrderStatus.COMPLETED
    o1.completion_time = 3
    r2.active_order_id = None
    r2.status = RobotStatus.IDLE
    with pytest.raises(InvariantViolationError, match="raftan alinmadan"):
        v.verify_tick(s, {"R1": rack, "R2": p_pos})

    # 2. CHARGING robotu istasyon active_robots icinde degilse yakalanmali
    s_chg = SimulationState(
        0,
        wh,
        {"R1": RobotState("R1", st["C1"].position, status=RobotStatus.CHARGING, target_charging_station_id="C1")},
        {},
        st,
    )
    with pytest.raises(InvariantViolationError, match="CHARGING"):
        StateVerifier().verify_initial_state(s_chg)

    # 3. Ayni active_order_id iki robotta birden yakalanmali
    o_dup = Order("O_DUP", 1, 50, 1, rack, "P1", 2.0, status=OrderStatus.ASSIGNED, assigned_robot_id="R1")
    s_dup = SimulationState(
        0,
        wh,
        {
            "R1": RobotState("R1", (1, 1), status=RobotStatus.MOVING_TO_PICKUP, active_order_id="O_DUP"),
            "R2": RobotState("R2", (2, 1), status=RobotStatus.MOVING_TO_PICKUP, active_order_id="O_DUP"),
        },
        {"O_DUP": o_dup},
        st,
    )
    with pytest.raises(InvariantViolationError, match="birden fazla robotta aktif"):
        StateVerifier().verify_initial_state(s_dup)


def test_converging_and_swapping_cached_paths_are_held_while_fresh_buggy_paths_raise() -> None:
    wh, st = load_warehouse_from_dict({"name": "conv", "layout": ["....."]})

    # 1. Onbellekli iki robot ayni hucreye (2,0) yakinsayinca motor carpisma yerine tutmali
    class ConvergingWindowPlanner(BasePathPlanner):
        def plan_paths(self, state, goals, reservations=None):
            if state.tick == 1:
                return {
                    "R1": [(0, 0), (1, 0), (2, 0)],
                    "R2": [(4, 0), (3, 0), (2, 0)],
                }, []
            return {}, []

    s1 = SimulationState(
        0,
        wh,
        {"R1": RobotState("R1", (0, 0)), "R2": RobotState("R2", (4, 0))},
        {},
        st,
    )
    eng1 = SimulationEngine(s1, ConvergingWindowPlanner(), _NoopAllocator(), _NoopEnergy())
    eng1.run(2)
    assert s1.robots["R1"].position != s1.robots["R2"].position

    # 2. Taze planlanmis hatali path[0] != position hala InvariantViolationError vermeli
    class BadStartFreshPlanner(BasePathPlanner):
        def plan_paths(self, state, goals, reservations=None):
            return {"R1": [(2, 0), (3, 0)]}, []

    s2 = SimulationState(0, wh, {"R1": RobotState("R1", (0, 0))}, {}, st)
    eng2 = SimulationEngine(s2, BadStartFreshPlanner(), _NoopAllocator(), _NoopEnergy())
    with pytest.raises(InvariantViolationError, match="Gecersiz rota baslangici"):
        eng2.step()


def test_depletion_energy_clamped_charging_target_reset_and_stale_reservation_cleanup() -> None:
    wh, st = load_warehouse_from_dict(
        {
            "name": "energy_edge",
            "layout": ["..C"],
            "stations": [{"id": "C1", "type": "charging", "position": [2, 0], "capacity": 1}],
        }
    )
    r1 = RobotState("R1", (0, 0), battery_soc=0.05)
    st["C1"].reservations["R_GHOST"] = 10
    s = SimulationState(0, wh, {"R1": r1}, {}, st)
    eng = SimulationEngine(
        s,
        MockPathPlanner(),
        _NoopAllocator(),
        _NoopEnergy(),
        config=EngineConfig(idle_battery_drain=0.50),
    )
    eng.step()
    assert r1.battery_soc == pytest.approx(0.0)
    assert r1.total_energy_consumed == pytest.approx(0.05)
    assert "R_GHOST" not in st["C1"].reservations


def test_build_simulation_from_yaml_handles_empty_and_partial_scheduling_yaml(tmp_path: Path) -> None:
    empty_yaml = tmp_path / "empty.yaml"
    empty_yaml.write_text("# sadece yorum\n", encoding="utf-8")
    eng, cfg = build_simulation_from_yaml(empty_yaml)
    assert cfg.num_robots == 6
    assert isinstance(eng.task_allocator, MockTaskAllocator)

    partial_yaml = tmp_path / "partial.yaml"
    partial_yaml.write_text(
        "scenario:\n  map_path: assets/maps/mini_warehouse.yaml\n  num_robots: 2\n  seed: 17\n"
        "scheduling:\n  allocator: greedy\n  handover:\n",
        encoding="utf-8",
    )
    eng2, cfg2 = build_simulation_from_yaml(partial_yaml)
    assert cfg2.seed == 17
    assert eng2.order_generator.config.seed == 17
    assert eng2.handover_policy is None
