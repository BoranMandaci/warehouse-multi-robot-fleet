from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional
import yaml

from src.core.models import (
    DecisionEvent,
    EventCategory,
    OrderStatus,
    Position,
    RobotStatus,
    SimulationState,
)


class FaultType(str, Enum):
    BREAKDOWN = "breakdown"
    DEGRADED = "degraded"
    AISLE_BLOCKED = "aisle_blocked"


@dataclass
class ScheduledFault:
    trigger_tick: int
    fault_type: FaultType
    target_robot_id: Optional[str] = None
    target_cells: list[Position] = field(default_factory=list)
    duration_ticks: Optional[int] = None
    speed_divisor: int = 2
    reason: str = ""

    def __post_init__(self) -> None:
        if self.trigger_tick < 1:
            raise ValueError(f"trigger_tick en az 1 olmalidir: {self.trigger_tick}")
        if self.duration_ticks is not None and self.duration_ticks < 1:
            raise ValueError(f"duration_ticks en az 1 veya None olmalidir: {self.duration_ticks}")
        if self.fault_type == FaultType.DEGRADED and int(self.speed_divisor) < 2:
            raise ValueError(
                f"DEGRADED icin speed_divisor en az 2 olmalidir: {self.speed_divisor}"
            )
        if self.fault_type in (FaultType.BREAKDOWN, FaultType.DEGRADED) and not self.target_robot_id:
            raise ValueError(f"{self.fault_type.value} arizasi icin target_robot_id zorunludur.")
        if self.fault_type == FaultType.AISLE_BLOCKED and not self.target_cells:
            raise ValueError(
                "aisle_blocked arizasi icin en az bir target_cells koordinati zorunludur."
            )


@dataclass
class _ActiveFault:
    fault_id: str
    fault_type: FaultType
    end_tick: Optional[int]
    robot_id: Optional[str] = None
    blocked_cells: set[Position] = field(default_factory=set)
    speed_divisor: int = 1


class FaultInjector:
    """Zamanlanmis ve canli manuel ariza/engel enjektoru."""

    def __init__(self, scheduled_faults: Optional[list[ScheduledFault]] = None) -> None:
        self._scheduled: list[ScheduledFault] = list(scheduled_faults or [])
        self._active: dict[str, _ActiveFault] = {}
        self._counter = 0
        self._in_step_call: bool = False
        self._pending_manual_events: list[DecisionEvent] = []

    def _emit(self, event: DecisionEvent) -> DecisionEvent:
        if not self._in_step_call:
            self._pending_manual_events.append(event)
        return event

    @classmethod
    def from_yaml(cls, file_path: str | Path) -> FaultInjector:
        path = Path(file_path)
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        if not isinstance(raw, dict):
            raw = {}
        entries = raw.get("faults") if "faults" in raw else raw.get("scheduled_faults")
        entries = entries or []
        scheduled: list[ScheduledFault] = []
        for item in entries:
            ftype = FaultType(str(item["fault_type"]).lower())
            target_robot_id = item.get("target_robot_id")
            cells = [(int(c[0]), int(c[1])) for c in (item.get("target_cells") or [])]
            if ftype in (FaultType.BREAKDOWN, FaultType.DEGRADED) and not target_robot_id:
                raise ValueError(f"{ftype.value} arizasi icin target_robot_id zorunludur.")
            if ftype == FaultType.AISLE_BLOCKED and not cells:
                raise ValueError("aisle_blocked arizasi icin en az bir target_cells koordinati zorunludur.")
            dur = item.get("duration_ticks")
            scheduled.append(
                ScheduledFault(
                    trigger_tick=int(item["trigger_tick"]),
                    fault_type=ftype,
                    target_robot_id=target_robot_id,
                    target_cells=cells,
                    duration_ticks=int(dur) if dur is not None else None,
                    speed_divisor=int(item.get("speed_divisor", 2)),
                    reason=str(item.get("reason", "")),
                )
            )
        return cls(scheduled_faults=scheduled)

    def _next_id(self) -> str:
        self._counter += 1
        return f"FLT-{self._counter:04d}"

    @staticmethod
    def _validate_duration(duration_ticks: Optional[int]) -> None:
        if duration_ticks is not None and duration_ticks < 1:
            raise ValueError(f"duration_ticks en az 1 veya None olmalidir: {duration_ticks}")

    def _compute_end_tick(
        self, state: SimulationState, duration_ticks: Optional[int]
    ) -> Optional[int]:
        if duration_ticks is None:
            return None
        # Adim disinda (duraklatilmis durumda) tetiklenen ariza sonraki tick'te aktif olacagi icin +1 ofset eklenir
        offset = 0 if self._in_step_call else 1
        return state.tick + duration_ticks + offset

    def _recompute_blocked_cells(self, state: SimulationState) -> None:
        blocked: set[Position] = set()
        for active in self._active.values():
            blocked.update(active.blocked_cells)
        for robot in state.robots.values():
            if robot.status == RobotStatus.BROKEN:
                blocked.add(robot.position)
        state.blocked_cells = blocked

    def _recompute_degraded_states(self, state: SimulationState) -> None:
        max_divisors: dict[str, int] = {}
        for active in self._active.values():
            if active.fault_type == FaultType.DEGRADED and active.robot_id is not None:
                prev = max_divisors.get(active.robot_id, 1)
                max_divisors[active.robot_id] = max(prev, active.speed_divisor)

        for rid, robot in state.robots.items():
            if rid in max_divisors:
                robot.is_degraded = True
                robot.speed_divisor = max_divisors[rid]
            else:
                robot.is_degraded = False
                robot.speed_divisor = 1

    def trigger_breakdown(
        self,
        state: SimulationState,
        robot_id: str,
        duration_ticks: Optional[int] = None,
        reason: str = "",
    ) -> DecisionEvent:
        if robot_id not in state.robots:
            raise KeyError(f"Bilinmeyen robot: {robot_id}")
        self._validate_duration(duration_ticks)

        robot = state.robots[robot_id]
        robot.status = RobotStatus.BROKEN
        robot.path = [robot.position]
        robot.remaining_action_ticks = 0
        state.release_robot_from_stations(robot_id)

        fid = self._next_id()
        end_tick = self._compute_end_tick(state, duration_ticks)
        self._active[fid] = _ActiveFault(
            fault_id=fid,
            fault_type=FaultType.BREAKDOWN,
            end_tick=end_tick,
            robot_id=robot_id,
            blocked_cells={robot.position},
        )
        self._recompute_blocked_cells(state)

        msg = reason or f"BREAKDOWN: {robot_id} konum {robot.position} noktasinda arizalandi ve koridoru tikadi."
        return self._emit(
            DecisionEvent(
                tick=state.tick,
                category=EventCategory.FAULT_HANDOVER,
                actors=[robot_id],
                reason=msg,
                metadata={"fault_id": fid, "fault_type": FaultType.BREAKDOWN.value, "position": robot.position},
            )
        )

    def trigger_degraded(
        self,
        state: SimulationState,
        robot_id: str,
        speed_divisor: int = 2,
        duration_ticks: Optional[int] = None,
        reason: str = "",
    ) -> DecisionEvent:
        if robot_id not in state.robots:
            raise KeyError(f"Bilinmeyen robot: {robot_id}")
        self._validate_duration(duration_ticks)

        divisor = int(speed_divisor)
        if divisor < 2:
            raise ValueError(f"DEGRADED icin speed_divisor en az 2 olmalidir: {speed_divisor}")
        fid = self._next_id()
        end_tick = self._compute_end_tick(state, duration_ticks)
        self._active[fid] = _ActiveFault(
            fault_id=fid,
            fault_type=FaultType.DEGRADED,
            end_tick=end_tick,
            robot_id=robot_id,
            speed_divisor=divisor,
        )
        self._recompute_degraded_states(state)

        msg = reason or f"DEGRADED: {robot_id} yavasladi (her {divisor} adimda 1 hareket)."
        return self._emit(
            DecisionEvent(
                tick=state.tick,
                category=EventCategory.FAULT_HANDOVER,
                actors=[robot_id],
                reason=msg,
                metadata={"fault_id": fid, "fault_type": FaultType.DEGRADED.value, "speed_divisor": divisor},
            )
        )

    def trigger_aisle_block(
        self,
        state: SimulationState,
        cells: list[Position],
        duration_ticks: Optional[int] = None,
        reason: str = "",
    ) -> DecisionEvent:
        self._validate_duration(duration_ticks)
        valid_cells = {c for c in cells if c in state.warehouse.cells}
        fid = self._next_id()
        end_tick = self._compute_end_tick(state, duration_ticks)
        self._active[fid] = _ActiveFault(
            fault_id=fid,
            fault_type=FaultType.AISLE_BLOCKED,
            end_tick=end_tick,
            blocked_cells=valid_cells,
        )
        self._recompute_blocked_cells(state)

        msg = reason or f"AISLE_BLOCKED: {sorted(valid_cells)} hucreleri trafige kapatildi."
        return self._emit(
            DecisionEvent(
                tick=state.tick,
                category=EventCategory.SYSTEM,
                actors=[f"{c[0]},{c[1]}" for c in sorted(valid_cells)],
                reason=msg,
                metadata={"fault_id": fid, "fault_type": FaultType.AISLE_BLOCKED.value, "cells": sorted(valid_cells)},
            )
        )

    def recover_fault(self, state: SimulationState, fault_id: str) -> Optional[DecisionEvent]:
        active = self._active.pop(fault_id, None)
        if active is None:
            return None

        recovered = True
        if active.fault_type == FaultType.BREAKDOWN and active.robot_id in state.robots:
            robot = state.robots[active.robot_id]
            still_broken = any(
                af.fault_type == FaultType.BREAKDOWN and af.robot_id == active.robot_id
                for af in self._active.values()
            )
            if still_broken or robot.battery_soc <= 0.0:
                recovered = False
                why = "batarya tukenmis" if robot.battery_soc <= 0.0 else "baska aktif ariza var"
                msg = f"RECOVERY_DEFERRED: {active.robot_id} BROKEN kalmaya devam ediyor ({why})."
            else:
                if robot.active_order_id and robot.active_order_id in state.orders:
                    order = state.orders[robot.active_order_id]
                    if order.status == OrderStatus.ASSIGNED and order.assigned_robot_id == robot.robot_id:
                        robot.status = RobotStatus.MOVING_TO_PICKUP
                    elif order.status == OrderStatus.PICKED_UP and order.assigned_robot_id == robot.robot_id:
                        robot.status = RobotStatus.CARRYING
                    else:
                        robot.active_order_id = None
                        robot.load_weight = 0.0
                        robot.status = RobotStatus.IDLE
                elif robot.target_charging_station_id:
                    robot.status = RobotStatus.MOVING_TO_CHARGE
                else:
                    robot.load_weight = 0.0
                    robot.status = RobotStatus.IDLE
                msg = f"RECOVERY: {active.robot_id} arizasi giderildi."
            actors = [active.robot_id]
        elif active.fault_type == FaultType.DEGRADED and active.robot_id in state.robots:
            self._recompute_degraded_states(state)
            still_degraded = state.robots[active.robot_id].is_degraded
            recovered = not still_degraded
            if still_degraded:
                msg = (
                    f"RECOVERY_DEFERRED: {active.robot_id} baska aktif yavaslama nedeniyle "
                    f"DEGRADED kalmaya devam ediyor (speed_divisor={state.robots[active.robot_id].speed_divisor})."
                )
            else:
                msg = f"RECOVERY: {active.robot_id} normal hizina dondu."
            actors = [active.robot_id]
        else:
            msg = f"RECOVERY: {sorted(active.blocked_cells)} hucreleri yeniden trafige acildi."
            actors = [f"{c[0]},{c[1]}" for c in sorted(active.blocked_cells)]

        self._recompute_blocked_cells(state)
        return self._emit(
            DecisionEvent(
                tick=state.tick,
                category=EventCategory.SYSTEM,
                actors=actors,
                reason=msg,
                metadata={"fault_id": fault_id, "recovered": recovered},
            )
        )

    def __call__(self, state: SimulationState) -> list[DecisionEvent]:
        events: list[DecisionEvent] = list(self._pending_manual_events)
        self._pending_manual_events.clear()

        self._in_step_call = True
        try:
            expired_ids = [
                fid
                for fid, af in self._active.items()
                if af.end_tick is not None and state.tick >= af.end_tick
            ]
            for fid in expired_ids:
                ev = self.recover_fault(state, fid)
                if ev is not None:
                    events.append(ev)

            for sf in self._scheduled:
                if sf.trigger_tick != state.tick:
                    continue
                if sf.fault_type == FaultType.BREAKDOWN and sf.target_robot_id:
                    events.append(
                        self.trigger_breakdown(
                            state, sf.target_robot_id, sf.duration_ticks, sf.reason
                        )
                    )
                elif sf.fault_type == FaultType.DEGRADED and sf.target_robot_id:
                    events.append(
                        self.trigger_degraded(
                            state, sf.target_robot_id, sf.speed_divisor, sf.duration_ticks, sf.reason
                        )
                    )
                elif sf.fault_type == FaultType.AISLE_BLOCKED and sf.target_cells:
                    events.append(
                        self.trigger_aisle_block(
                            state, sf.target_cells, sf.duration_ticks, sf.reason
                        )
                    )
        finally:
            self._in_step_call = False

        return events