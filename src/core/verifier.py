from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Optional
import numpy as np

from src.core.models import (
    CellType,
    OrderStatus,
    Position,
    RobotStatus,
    SimulationState,
)


class InvariantViolationError(RuntimeError):
    """Carpisma, kapasite, enerji veya siparis butunlugu ihlali."""


@dataclass
class LatencyTracker:
    """Planlama CPU gecikmelerini (ns -> ms) takip eder."""
    samples_ns: list[int] = field(default_factory=list)
    _cached_count: int = field(default=-1, init=False, repr=False)
    _cached_summary: dict[str, float] = field(default_factory=dict, init=False, repr=False)

    def record(self, elapsed_ns: int) -> None:
        self.samples_ns.append(int(elapsed_ns))

    def summary_ms(self) -> dict[str, float]:
        n = len(self.samples_ns)
        if n == 0:
            return {"p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0, "mean_ms": 0.0}
        if n == self._cached_count:
            return dict(self._cached_summary)
        arr_ms = np.asarray(self.samples_ns, dtype=np.float64) / 1_000_000.0
        self._cached_summary = {
            "p50_ms": float(np.percentile(arr_ms, 50)),
            "p95_ms": float(np.percentile(arr_ms, 95)),
            "max_ms": float(np.max(arr_ms)),
            "mean_ms": float(np.mean(arr_ms)),
        }
        self._cached_count = n
        return dict(self._cached_summary)


class StateVerifier:
    """Her simulasyon adiminda fiziksel, enerji ve siparis degismezlerini denetler."""

    def __init__(self) -> None:
        self.picked_up_verified: set[str] = set()
        self.completed_verified: set[str] = set()
        self._picked_up_by: dict[str, str] = {}

    def verify_initial_state(self, state: SimulationState) -> None:
        """Baslangic (Tick 0) durumunda konum, kapasite, batarya siniri ve istasyon tutarliligini denetler."""
        occupants_by_cell: dict[Position, list[str]] = {}
        for rid, robot in state.robots.items():
            if (
                not math.isfinite(robot.battery_soc)
                or robot.battery_soc < -1e-9
                or robot.battery_soc > 100.0 + 1e-9
            ):
                raise InvariantViolationError(
                    f"Tick {state.tick}: Gecersiz baslangic batarya seviyesi -> {rid} ({robot.battery_soc})"
                )

            pos = robot.position
            cell_type = state.warehouse.cells.get(pos)
            if cell_type is None or cell_type == CellType.OBSTACLE:
                raise InvariantViolationError(
                    f"Tick {state.tick}: Yasak/duvar hucresinde baslangic -> {rid} konum {pos}"
                )

            cell_cap = state.warehouse.cell_capacities.get(pos, 1)
            occ = occupants_by_cell.setdefault(pos, [])
            occ.append(rid)
            if len(occ) > cell_cap:
                raise InvariantViolationError(
                    f"Tick {state.tick}: Baslangic dugum carpismasi ({pos}) -> {', '.join(occ)} (kapasite={cell_cap})"
                )

        self._verify_stations(state)
        self._verify_robot_status_and_order_links(state)

    def verify_tick(
        self,
        state: SimulationState,
        prev_positions: dict[str, Position],
        prev_statuses: Optional[dict[str, RobotStatus]] = None,
        prev_blocked_cells: Optional[set[Position]] = None,
        prev_batteries: Optional[dict[str, float]] = None,
    ) -> None:
        curr_positions = self._verify_robots_and_vertices(
            state, prev_positions, prev_statuses, prev_blocked_cells, prev_batteries
        )
        self._verify_edge_swaps(state.tick, prev_positions, curr_positions)
        self._verify_stations(state)
        self._verify_robot_status_and_order_links(state)
        self._verify_orders(state)

    def _verify_robots_and_vertices(
        self,
        state: SimulationState,
        prev_positions: dict[str, Position],
        prev_statuses: Optional[dict[str, RobotStatus]],
        prev_blocked_cells: Optional[set[Position]],
        prev_batteries: Optional[dict[str, float]],
    ) -> dict[str, Position]:
        curr_positions: dict[str, Position] = {}
        occupants_by_cell: dict[Position, list[str]] = {}
        effective_blocked = (
            prev_blocked_cells if prev_blocked_cells is not None else state.blocked_cells
        )

        for rid, robot in state.robots.items():
            pos = robot.position
            prev_pos = prev_positions.get(rid)
            moved_into_cell = prev_pos is not None and prev_pos != pos

            if (
                not math.isfinite(robot.battery_soc)
                or robot.battery_soc < -1e-9
                or robot.battery_soc > 100.0 + 1e-9
            ):
                raise InvariantViolationError(
                    f"Tick {state.tick}: Gecersiz batarya seviyesi -> {rid} ({robot.battery_soc})"
                )

            if robot.battery_soc <= 0.0 and robot.status != RobotStatus.BROKEN:
                raise InvariantViolationError(
                    f"Tick {state.tick}: Sifir bataryali robot BROKEN olmali -> {rid} ({robot.status.value})"
                )

            if (
                prev_batteries is not None
                and prev_batteries.get(rid, 1.0) <= 0.0
                and moved_into_cell
            ):
                raise InvariantViolationError(
                    f"Tick {state.tick}: Bataryasi tukenmis robot hareket etti -> {rid} {prev_pos} -> {pos}"
                )

            if (
                prev_statuses is not None
                and prev_statuses.get(rid) == RobotStatus.BROKEN
                and moved_into_cell
            ):
                raise InvariantViolationError(
                    f"Tick {state.tick}: Arizali robot hareket etti -> {rid} {prev_pos} -> {pos}"
                )

            if prev_pos is not None and not state.warehouse.is_valid_move(prev_pos, pos):
                raise InvariantViolationError(
                    f"Tick {state.tick}: Gecersiz kenar gecisi / isinlanma -> {rid} {prev_pos} -> {pos}"
                )

            cell_type = state.warehouse.cells.get(pos)
            if cell_type is None or cell_type == CellType.OBSTACLE:
                raise InvariantViolationError(
                    f"Tick {state.tick}: Yasak/duvar hucresine giris -> {rid} konum {pos}"
                )

            if pos in effective_blocked and moved_into_cell:
                raise InvariantViolationError(
                    f"Tick {state.tick}: Engelli/tikali hucreye giris -> {rid} konum {pos}"
                )

            cell_cap = state.warehouse.cell_capacities.get(pos, 1)
            occ = occupants_by_cell.setdefault(pos, [])
            occ.append(rid)
            if len(occ) > cell_cap:
                raise InvariantViolationError(
                    f"Tick {state.tick}: Dugum carpismasi ({pos}) -> {', '.join(occ)} (kapasite={cell_cap})"
                )
            curr_positions[rid] = pos

        return curr_positions

    @staticmethod
    def _verify_edge_swaps(
        tick: int,
        prev_positions: dict[str, Position],
        curr_positions: dict[str, Position],
    ) -> None:
        """O(N) kenar takas carpismasi kontrolu (cell_capacities >= 1 uyumlu)."""
        prev_pos_to_rids: dict[Position, list[str]] = {}
        for rid, pos in prev_positions.items():
            prev_pos_to_rids.setdefault(pos, []).append(rid)

        for r1, cur1 in curr_positions.items():
            prev1 = prev_positions.get(r1)
            if prev1 is None or prev1 == cur1:
                continue
            for r2 in prev_pos_to_rids.get(cur1, ()):
                if r2 != r1 and curr_positions.get(r2) == prev1:
                    raise InvariantViolationError(
                        f"Tick {tick}: Kenar takas carpismasi -> {r1} ve {r2}"
                    )

    @staticmethod
    def _verify_stations(state: SimulationState) -> None:
        for sid, station in state.stations.items():
            if len(station.active_robots) > station.capacity:
                raise InvariantViolationError(
                    f"Tick {state.tick}: Istasyon kapasite asimi -> {sid} "
                    f"({len(station.active_robots)}/{station.capacity})"
                )
            if len(set(station.active_robots)) != len(station.active_robots):
                raise InvariantViolationError(
                    f"Tick {state.tick}: Istasyonda duplike aktif robot -> {sid} ({station.active_robots})"
                )
            for rid in station.active_robots:
                robot = state.robots.get(rid)
                if (
                    robot is None
                    or robot.status == RobotStatus.BROKEN
                    or robot.position != station.position
                ):
                    raise InvariantViolationError(
                        f"Tick {state.tick}: Hayalet istasyon kaydi -> {sid} icinde {rid} gecersiz."
                    )

    @staticmethod
    def _verify_robot_status_and_order_links(state: SimulationState) -> None:
        seen_active_orders: dict[str, str] = {}
        for rid, robot in state.robots.items():
            if robot.status == RobotStatus.CHARGING:
                valid_charger = any(
                    st.station_type == CellType.CHARGING_STATION
                    and st.position == robot.position
                    and rid in st.active_robots
                    for st in state.stations.values()
                )
                if not valid_charger:
                    raise InvariantViolationError(
                        f"Tick {state.tick}: CHARGING durumundaki robot gecerli bir sarj "
                        f"istasyonunda aktif degil -> {rid} konum {robot.position}"
                    )

            oid = robot.active_order_id
            if oid is None:
                continue
            if oid in seen_active_orders:
                raise InvariantViolationError(
                    f"Tick {state.tick}: Ayni siparis birden fazla robotta aktif -> "
                    f"{oid} ({seen_active_orders[oid]}, {rid})"
                )
            seen_active_orders[oid] = rid
            if oid in state.orders:
                ord_obj = state.orders[oid]
                if ord_obj.status == OrderStatus.COMPLETED:
                    raise InvariantViolationError(
                        f"Tick {state.tick}: Tamamlanmis siparis hala robotta aktif -> {rid} ({oid})"
                    )
                if ord_obj.assigned_robot_id != rid:
                    raise InvariantViolationError(
                        f"Tick {state.tick}: Robot-siparis atama uyusmazligi -> "
                        f"{rid}.active_order_id={oid}, order.assigned_robot_id={ord_obj.assigned_robot_id}"
                    )

    def _verify_orders(self, state: SimulationState) -> None:
        for oid, order in state.orders.items():
            if oid in self.completed_verified and order.status != OrderStatus.COMPLETED:
                raise InvariantViolationError(
                    f"Tick {state.tick}: Tamamlanmis siparis geriye alindi -> {oid} ({order.status.value})"
                )

            if order.status in (OrderStatus.PENDING, OrderStatus.ASSIGNED):
                self.picked_up_verified.discard(oid)
                self._picked_up_by.pop(oid, None)
                continue

            if order.status == OrderStatus.PICKED_UP:
                if oid not in self.picked_up_verified:
                    rid = order.assigned_robot_id
                    if (
                        rid is None
                        or rid not in state.robots
                        or state.robots[rid].position != order.rack_node
                    ):
                        raise InvariantViolationError(
                            f"Tick {state.tick}: Sahte PICKED_UP ihlali -> {oid} raf konumunda ({order.rack_node}) yuklenmedi."
                        )
                    self.picked_up_verified.add(oid)
                    self._picked_up_by[oid] = rid
                elif oid in self._picked_up_by and order.assigned_robot_id != self._picked_up_by[oid]:
                    raise InvariantViolationError(
                        f"Tick {state.tick}: PICKED_UP siparisi raftan yeniden alinmadan baska robota "
                        f"devredildi -> {oid} ({self._picked_up_by[oid]} -> {order.assigned_robot_id})"
                    )
            elif order.status == OrderStatus.COMPLETED and oid not in self.completed_verified:
                if oid not in self.picked_up_verified:
                    raise InvariantViolationError(
                        f"Tick {state.tick}: Siparis butunlugu ihlali -> {oid} raftan alinmadan tamamlandi."
                    )
                if oid in self._picked_up_by and order.assigned_robot_id != self._picked_up_by[oid]:
                    raise InvariantViolationError(
                        f"Tick {state.tick}: Siparis raftan alan robottan baska bir robot tarafindan "
                        f"tamamlandi -> {oid} ({self._picked_up_by[oid]} -> {order.assigned_robot_id})"
                    )
                if order.completion_time is None:
                    raise InvariantViolationError(
                        f"Tick {state.tick}: Tamamlanan siparisin completion_time degeri bos -> {oid}"
                    )
                rid = order.assigned_robot_id
                station = state.stations.get(order.target_station_id)
                if (
                    rid is None
                    or rid not in state.robots
                    or station is None
                    or state.robots[rid].position != station.position
                ):
                    raise InvariantViolationError(
                        f"Tick {state.tick}: Teslim noktasi ihlali -> {oid} hedef istasyon "
                        f"{order.target_station_id} disinda tamamlandi."
                    )
                self.completed_verified.add(oid)