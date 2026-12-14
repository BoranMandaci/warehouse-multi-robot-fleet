from __future__ import annotations

import pytest

from src.core import (
    BaseEnergyManager,
    BasePathPlanner,
    BaseTaskAllocator,
    CellType,
    EngineConfig,
    EventCategory,
    FaultInjector,
    FaultType,
    InvariantViolationError,
    Order,
    OrderStatus,
    RobotState,
    RobotStatus,
    ScheduledFault,
    SimulationEngine,
    SimulationState,
    StateVerifier,
    StaticOrderReplay,
    StationState,
    load_warehouse_from_dict,
)
from src.core.mocks import MockPathPlanner
from src.core.models import Direction
from src.core.warehouse import (
    build_narrow_aisle_passing_bays_spec,
    build_one_way_aisle_spec,
    build_standard_bidirectional_spec,
)
from src.energy_moo import BatteryModel, ChargerManager, WarehouseEnergyManager


class _EmptyPlanner(BasePathPlanner):
    def plan_paths(self, state, goals, reservations=None):
        return {}, []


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


def test_high1_rhcr_mid_window_aisle_block_adjacent_convoy_no_collision() -> None:
    """HIGH-1: RHCR pencere ortasinda AISLE_BLOCKED sonrasi bitisik konvoyda carpismayi onler."""
    wh, stations = load_warehouse_from_dict({"name": "convoy_adj", "layout": ["......"]})
    robots = {
        "R1": RobotState(robot_id="R1", position=(1, 0), battery_soc=90.0),
        "R2": RobotState(robot_id="R2", position=(0, 0), battery_soc=90.0),
    }

    class MidWindowPlanner(BasePathPlanner):
        def plan_paths(self, state, goals, reservations=None):
            if state.tick == 1:
                return {
                    "R1": [(1, 0), (2, 0), (3, 0), (4, 0)],
                    "R2": [(0, 0), (1, 0), (2, 0), (3, 0)],
                }, []
            return {}, []

    state = SimulationState(tick=0, warehouse=wh, robots=robots, stations=stations)
    engine = SimulationEngine(
        state=state,
        path_planner=MidWindowPlanner(),
        task_allocator=_NoopAllocator(),
        energy_manager=_NoopEnergy(),
        config=EngineConfig(enable_turn_penalty=False),
    )

    engine.step()  # T1: R1->(2,0), R2->(1,0)
    assert state.robots["R1"].position == (2, 0)
    assert state.robots["R2"].position == (1, 0)

    engine.trigger_aisle_block([(3, 0)], duration_ticks=5)
    summary_t2 = engine.step()  # T2: R1 engelle durur, R2 kademeli tutulur ve rotasi kesilir
    assert state.robots["R1"].position == (2, 0)
    assert state.robots["R2"].position == (1, 0)
    assert state.robots["R1"].path == [(2, 0)]
    assert state.robots["R2"].path == [(1, 0)]
    assert any(ev.category == EventCategory.YIELDING and "R2" in ev.actors for ev in summary_t2.events)

    # T3: Pencere ortasinda {} donerken carpismamali
    engine.step()
    assert state.robots["R1"].position == (2, 0)
    assert state.robots["R2"].position == (1, 0)


def test_high1_rhcr_mid_window_aisle_block_gapped_convoy_no_collision() -> None:
    """HIGH-1 (bosluklu konvoy): Arada 1 bos hucre varken de pencere ortasinda carpismayi onler."""
    wh, stations = load_warehouse_from_dict({"name": "convoy_gap", "layout": ["......."]})
    robots = {
        "R1": RobotState(robot_id="R1", position=(2, 0), battery_soc=90.0),
        "R2": RobotState(robot_id="R2", position=(0, 0), battery_soc=90.0),
    }

    class GappedMidWindowPlanner(BasePathPlanner):
        def plan_paths(self, state, goals, reservations=None):
            if state.tick == 1:
                return {
                    "R1": [(2, 0), (3, 0), (4, 0), (5, 0)],
                    "R2": [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)],
                }, []
            return {}, []

    state = SimulationState(tick=0, warehouse=wh, robots=robots, stations=stations)
    engine = SimulationEngine(
        state=state,
        path_planner=GappedMidWindowPlanner(),
        task_allocator=_NoopAllocator(),
        energy_manager=_NoopEnergy(),
        config=EngineConfig(enable_turn_penalty=False),
    )

    engine.step()  # T1: R1->(3,0), R2->(1,0)
    engine.trigger_aisle_block([(4, 0)], duration_ticks=5)
    engine.step()  # T2: R1 durur (3,0), R2->(2,0)
    assert state.robots["R1"].position == (3, 0)
    assert state.robots["R2"].position == (2, 0)

    # T3 & T4: R2 onbellekli rotayla R1'in uzerine girmemeli
    engine.step()
    engine.step()
    assert state.robots["R1"].position == (3, 0)
    assert state.robots["R2"].position == (2, 0)
    assert state.robots["R2"].path == [(2, 0)]


def test_high1_turn_cascade_resumes_and_fresh_buggy_collision_still_raises() -> None:
    """Donus kademeli tutmasi rotayi kesmemeli; taze hatali planlayici carpismasi yine yakalanmali."""
    wh, stations = load_warehouse_from_dict({"name": "turn_and_bug", "layout": ["....."]})
    robots = {
        "R1": RobotState(robot_id="R1", position=(2, 0), orientation=Direction.NORTH, battery_soc=90.0),
        "R2": RobotState(robot_id="R2", position=(1, 0), orientation=Direction.EAST, battery_soc=90.0),
    }

    class TurnConvoyPlanner(BasePathPlanner):
        def plan_paths(self, state, goals, reservations=None):
            if state.tick == 1:
                return {
                    "R1": [(2, 0), (3, 0), (4, 0)],
                    "R2": [(1, 0), (2, 0), (3, 0)],
                }, []
            return {}, []

    state = SimulationState(tick=0, warehouse=wh, robots=robots, stations=stations)
    engine = SimulationEngine(
        state=state,
        path_planner=TurnConvoyPlanner(),
        task_allocator=_NoopAllocator(),
        energy_manager=_NoopEnergy(),
        config=EngineConfig(enable_turn_penalty=True),
    )

    engine.step()  # T1: R1 EAST'e doner, R2 tutulur ama rotasi korunur
    assert state.robots["R1"].position == (2, 0)
    assert state.robots["R2"].position == (1, 0)
    assert len(state.robots["R2"].path) == 3

    engine.step()  # T2: R1->(3,0), R2->(2,0) otomatik devam eder
    assert state.robots["R1"].position == (3, 0)
    assert state.robots["R2"].position == (2, 0)

    # Taze (bu tick planlanmis) hatali rota duran robota carpinca StateVerifier yakalamali
    class BuggyFreshPlanner(BasePathPlanner):
        def plan_paths(self, state, goals, reservations=None):
            return {"R2": [(1, 0), (2, 0)]}, []

    state2 = SimulationState(
        tick=0,
        warehouse=wh,
        robots={
            "R1": RobotState(robot_id="R1", position=(2, 0), battery_soc=90.0),
            "R2": RobotState(robot_id="R2", position=(1, 0), battery_soc=90.0),
        },
        stations={},
    )
    engine2 = SimulationEngine(
        state=state2,
        path_planner=BuggyFreshPlanner(),
        task_allocator=_NoopAllocator(),
        energy_manager=_NoopEnergy(),
        config=EngineConfig(enable_turn_penalty=False),
    )
    with pytest.raises(InvariantViolationError, match="Dugum carpismasi"):
        engine2.step()


def test_medium1_blocked_charging_station_decision_is_filtered() -> None:
    """MEDIUM-1: decide_charging tikali istasyon dondurse bile motor atama/salinim yapmamali."""
    wh, stations = load_warehouse_from_dict(
        {
            "name": "chg_blocked",
            "layout": ["..C"],
            "stations": [{"id": "C1", "type": "charging", "position": [2, 0], "capacity": 1}],
        }
    )
    robots = {"R1": RobotState(robot_id="R1", position=(0, 0), battery_soc=15.0)}

    class AlwaysC1Energy(_NoopEnergy):
        def decide_charging(self, state):
            return {"R1": "C1"}, []

    state = SimulationState(tick=0, warehouse=wh, robots=robots, stations=stations)
    state.blocked_cells.add((2, 0))
    engine = SimulationEngine(
        state=state,
        path_planner=_EmptyPlanner(),
        task_allocator=_NoopAllocator(),
        energy_manager=AlwaysC1Energy(),
    )

    engine.step()
    engine.step()

    assert state.robots["R1"].status == RobotStatus.IDLE
    assert state.robots["R1"].target_charging_station_id is None
    assert stations["C1"].reservations == {}
    assert not any("tikandigi" in ev.reason for ev in engine.event_log)


def test_medium2_manual_paused_fault_duration_has_exact_active_ticks() -> None:
    """MEDIUM-2: Duraklatilmis durumda manuel tetiklenen sureli arizalar tam duration_ticks aktif kalmali."""
    wh, stations = load_warehouse_from_dict({"name": "flt_dur", "layout": ["...."]})
    robots = {
        "R1": RobotState(robot_id="R1", position=(0, 0), battery_soc=90.0),
        "R2": RobotState(robot_id="R2", position=(1, 0), battery_soc=90.0),
    }
    state = SimulationState(tick=0, warehouse=wh, robots=robots, stations=stations)
    engine = SimulationEngine(
        state=state,
        path_planner=_EmptyPlanner(),
        task_allocator=_NoopAllocator(),
        energy_manager=_NoopEnergy(),
    )

    engine.step()  # tick=1
    engine.trigger_breakdown("R1", duration_ticks=1)
    engine.trigger_degraded("R2", speed_divisor=2, duration_ticks=2)
    engine.trigger_aisle_block([(3, 0)], duration_ticks=1)

    assert state.robots["R1"].status == RobotStatus.BROKEN
    assert state.robots["R2"].is_degraded is True
    assert (3, 0) in state.blocked_cells

    # Tick 2: 1. aktif tick (duration_ticks=1 olanlar bu adimda hala aktif olmali)
    engine.step()
    assert state.robots["R1"].status == RobotStatus.BROKEN
    assert state.robots["R2"].is_degraded is True
    assert (3, 0) in state.blocked_cells

    # Tick 3: duration=1 olanlar giderilir, duration=2 olan R2 hala DEGRADED
    engine.step()
    assert state.robots["R1"].status == RobotStatus.IDLE
    assert (3, 0) not in state.blocked_cells
    assert state.robots["R2"].is_degraded is True

    # Tick 4: duration=2 olan R2 normale doner
    engine.step()
    assert state.robots["R2"].is_degraded is False

    # Zamanlanmis ariza (step icinde) hala tam duration_ticks aktif kalmali
    state_sched = SimulationState(
        tick=0,
        warehouse=wh,
        robots={"R1": RobotState(robot_id="R1", position=(0, 0), battery_soc=90.0)},
        stations={},
    )
    fi = FaultInjector([ScheduledFault(trigger_tick=2, fault_type=FaultType.BREAKDOWN, target_robot_id="R1", duration_ticks=1)])
    eng_sched = SimulationEngine(
        state=state_sched,
        path_planner=_EmptyPlanner(),
        task_allocator=_NoopAllocator(),
        energy_manager=_NoopEnergy(),
        fault_injector=fi,
    )
    eng_sched.step()  # T1: normal
    assert state_sched.robots["R1"].status == RobotStatus.IDLE
    eng_sched.step()  # T2: tetiklenir (1. aktif tick)
    assert state_sched.robots["R1"].status == RobotStatus.BROKEN
    eng_sched.step()  # T3: giderilir
    assert state_sched.robots["R1"].status == RobotStatus.IDLE


def test_high2_role4_active_order_critical_soc_no_ghost_reservation() -> None:
    """HIGH-2: Rol 4 aktif siparisteki kritik pilli robota hayalet sarj rezervasyonu/olay spamı yapmamali."""
    wh, stations = load_warehouse_from_dict(
        {
            "name": "r4_ghost",
            "layout": [".R.CP"],
            "stations": [
                {"id": "C1", "type": "charging", "position": [3, 0], "capacity": 1},
                {"id": "P1", "type": "picking", "position": [4, 0], "capacity": 1},
            ],
        }
    )
    orders = {
        "O1": Order(
            order_id="O1",
            arrival_time=0,
            due_time=50,
            priority=1,
            rack_node=(1, 0),
            target_station_id="P1",
            weight=5.0,
            status=OrderStatus.ASSIGNED,
            assigned_robot_id="R1",
        )
    }
    robots = {
        "R1": RobotState(
            robot_id="R1",
            position=(0, 0),
            status=RobotStatus.MOVING_TO_PICKUP,
            active_order_id="O1",
            battery_soc=14.0,
        )
    }
    state = SimulationState(tick=0, warehouse=wh, robots=robots, orders=orders, stations=stations)
    energy_mgr = WarehouseEnergyManager()
    engine = SimulationEngine(
        state=state,
        path_planner=_EmptyPlanner(),
        task_allocator=_NoopAllocator(),
        energy_manager=energy_mgr,
    )

    for _ in range(3):
        engine.step()

    assert state.robots["R1"].status == RobotStatus.MOVING_TO_PICKUP
    assert state.robots["R1"].target_charging_station_id is None
    assert stations["C1"].reservations == {}
    assert not any(ev.category == EventCategory.CHARGING for ev in engine.event_log)

    # Gorev bitip robot IDLE oldugunda acil sarj karari aninda devreye girmeli
    state.robots["R1"].active_order_id = None
    state.robots["R1"].status = RobotStatus.IDLE
    engine.step()
    assert state.robots["R1"].status == RobotStatus.MOVING_TO_CHARGE
    assert state.robots["R1"].target_charging_station_id == "C1"
    assert "R1" in stations["C1"].reservations


def test_medium3_charger_manager_wait_ticks_no_double_counting() -> None:
    """MEDIUM-3: Dolu istasyonda hem reservations hem queue icindeki robot cift sayilmamali."""
    wh, _ = load_warehouse_from_dict({"name": "cm_wait", "layout": ["...C"]})
    c1 = StationState(
        station_id="C1",
        station_type=CellType.CHARGING_STATION,
        position=(3, 0),
        capacity=1,
        active_robots=["R_ACT"],
    )
    state = SimulationState(
        tick=1,
        warehouse=wh,
        robots={
            "R_ACT": RobotState("R_ACT", (3, 0), status=RobotStatus.CHARGING, battery_soc=50.0),
            "R2": RobotState("R2", (0, 0), battery_soc=20.0),
        },
        stations={"C1": c1},
    )
    cm = ChargerManager()
    cm.reserve_station(state.robots["R2"], "C1", state, eta_ticks=3)

    assert "R2" in c1.reservations
    assert "R2" in c1.queue
    # 2 benzersiz robot (R_ACT + R2), kapasite=1 -> overflow=2 -> 24.0 tick (36.0 degil)
    assert cm.estimate_station_wait_ticks(c1, state, avg_charge_ticks=12.0) == pytest.approx(24.0)


def test_medium4_battery_model_estimate_matches_step_drain_with_turns() -> None:
    """MEDIUM-4: estimate_travel_drain() donus adiminda da baz yuku (hotel load) icermeli."""
    bm = BatteryModel()
    r0 = RobotState("R0", (0, 0), load_weight=0.0, battery_soc=80.0)

    actual = (
        bm.compute_step_drain(r0, moved=True, turned=False, did_action=False)
        + bm.compute_step_drain(r0, moved=False, turned=True, did_action=False)
        + bm.compute_step_drain(r0, moved=False, turned=False, did_action=True)
    )
    estimated = bm.estimate_travel_drain(
        distance_steps=1,
        load_weight=0.0,
        estimated_turns=1,
        actions=1,
    )
    assert estimated == pytest.approx(actual)


def test_low1_state_verifier_rejects_nan_and_inf_battery() -> None:
    """LOW-1: StateVerifier hem tick-0 hem tick-N'de NaN ve Inf bataryayi yakalamali."""
    wh, _ = load_warehouse_from_dict({"name": "nan_chk", "layout": ["..."]})
    for bad_soc in (float("nan"), float("inf"), float("-inf")):
        st0 = SimulationState(
            tick=0,
            warehouse=wh,
            robots={"R1": RobotState("R1", (0, 0), battery_soc=bad_soc)},
            stations={},
        )
        with pytest.raises(InvariantViolationError, match="Gecersiz baslangic batarya"):
            StateVerifier().verify_initial_state(st0)

        st1 = SimulationState(
            tick=1,
            warehouse=wh,
            robots={"R1": RobotState("R1", (0, 0), battery_soc=bad_soc)},
            stations={},
        )
        with pytest.raises(InvariantViolationError, match="Gecersiz batarya"):
            StateVerifier().verify_tick(st1, prev_positions={"R1": (0, 0)})


def test_low2_static_order_replay_resets_reassignment_count() -> None:
    """LOW-2: StaticOrderReplay kirli siparislerin reassignment_count degerini 0'lamali."""
    dirty = Order(
        order_id="O1",
        arrival_time=1,
        due_time=30,
        priority=1,
        rack_node=(1, 0),
        target_station_id="P1",
        weight=5.0,
        status=OrderStatus.COMPLETED,
        assigned_robot_id="R1",
        completion_time=10,
        reassignment_count=4,
    )
    replay = StaticOrderReplay([dirty])
    emitted = replay(1)
    assert len(emitted) == 1
    assert emitted[0].status == OrderStatus.PENDING
    assert emitted[0].assigned_robot_id is None
    assert emitted[0].completion_time is None
    assert emitted[0].reassignment_count == 0


def test_low3_and_low4_parametric_maps_shelf_height_bounds_and_chargers() -> None:
    """LOW-3 & LOW-4: Dar koridor min_shelf_height=4 ve shelf_height=3'te 2 farkli sarj istasyonu."""
    with pytest.raises(ValueError, match="en az 4"):
        build_narrow_aisle_passing_bays_spec(shelf_height=3)

    bay_wh, bay_st = load_warehouse_from_dict(build_narrow_aisle_passing_bays_spec(shelf_height=4))
    bay_degrees = [
        len(bay_wh.get_neighbors(pos))
        for pos, ctype in bay_wh.cells.items()
        if ctype == CellType.PASSING_BAY
    ]
    assert bay_degrees and all(deg == 1 for deg in bay_degrees)
    assert sum(1 for s in bay_st.values() if s.station_type == CellType.CHARGING_STATION) == 2

    for builder in (build_standard_bidirectional_spec, build_one_way_aisle_spec):
        _, st = load_warehouse_from_dict(builder(shelf_height=3))
        chargers = [sid for sid, s in st.items() if s.station_type == CellType.CHARGING_STATION]
        assert len(chargers) == 2


def test_low5_scheduled_fault_post_init_validates_targets() -> None:
    """LOW-5: ScheduledFault dogrudan olusturulurken hedef robot/hucre zorunlulugunu denetlemeli."""
    with pytest.raises(ValueError, match="target_robot_id"):
        ScheduledFault(trigger_tick=2, fault_type=FaultType.BREAKDOWN)
    with pytest.raises(ValueError, match="target_robot_id"):
        ScheduledFault(trigger_tick=2, fault_type=FaultType.DEGRADED, speed_divisor=2)
    with pytest.raises(ValueError, match="target_cells"):
        ScheduledFault(trigger_tick=2, fault_type=FaultType.AISLE_BLOCKED)


def test_low6_mock_planner_no_oscillation_on_adjacent_station_throats() -> None:
    """LOW-6: Bitisik istasyon bogazli ozel haritada IDLE robot salinim yapmamali."""
    wh, stations = load_warehouse_from_dict(
        {
            "name": "adj_throats",
            "layout": [
                "######",
                "#P..C#",
                "######",
            ],
        }
    )
    state = SimulationState(
        tick=0,
        warehouse=wh,
        robots={"R1": RobotState("R1", (2, 1), status=RobotStatus.IDLE, battery_soc=90.0)},
        stations=stations,
    )
    engine = SimulationEngine(
        state=state,
        path_planner=MockPathPlanner(),
        task_allocator=_NoopAllocator(),
        energy_manager=_NoopEnergy(),
    )
    positions = []
    for _ in range(6):
        engine.step()
        positions.append(state.robots["R1"].position)
    assert len(set(positions)) == 1


def test_low7_role4_pending_filter_and_from_yaml() -> None:
    """LOW-7: Rol 4 ileri tarihli siparisleri bekleyen saymamali ve from_yaml calismali."""
    mgr_yaml = WarehouseEnergyManager.from_yaml("simulation/configs/default_sim.yaml")
    assert mgr_yaml.physics_cfg.battery_capacity_wh > 0

    wh, stations = load_warehouse_from_dict(
        {
            "name": "opp_future",
            "layout": [".R.CP"],
            "stations": [
                {"id": "C1", "type": "charging", "position": [3, 0], "capacity": 1},
                {"id": "P1", "type": "picking", "position": [4, 0], "capacity": 1},
            ],
        }
    )
    # 5 adet ileri tarihli (arrival_time=100) siparis + 1 adet COMPLETED siparis (assigned_robot_id=None)
    orders = {
        f"O{i}": Order(
            order_id=f"O{i}",
            arrival_time=100,
            due_time=150,
            priority=1,
            rack_node=(1, 0),
            target_station_id="P1",
            weight=5.0,
            status=OrderStatus.PENDING,
        )
        for i in range(1, 6)
    }
    state = SimulationState(
        tick=1,
        warehouse=wh,
        robots={"R1": RobotState("R1", (0, 0), status=RobotStatus.IDLE, battery_soc=50.0)},
        orders=orders,
        stations=stations,
    )
    opp_mgr = WarehouseEnergyManager({"energy": {"charging_policy": "opportunistic"}})
    decisions, _ = opp_mgr.decide_charging(state)
    # Ileri tarihli siparisler su an bekleyen sayilmadigi icin firsatci sarj tetiklenmeli
    assert decisions == {"R1": "C1"}
