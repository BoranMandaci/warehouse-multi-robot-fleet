from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Mapping, Optional

from src.core.interfaces import AssignmentTravelEstimate
from src.core.models import (
    CellType,
    Order,
    Position,
    RobotState,
    RobotStatus,
    SimulationState,
)
from src.mapf.common import (
    PriorityConfig,
    ReservationTable,
    get_hard_obstacles,
    load_mapf_yaml_section,
    shortest_path_astar,
    start_hop_heuristic,
)
from src.mapf.prioritized_st_astar import (
    PrioritizedSTAStarConfig,
    PrioritizedSTAStarPlanner,
    StepCostFn,
    space_time_astar,
)


@dataclass(frozen=True)
class CongestionAStarConfig(PrioritizedSTAStarConfig):
    """Yogunluk Duyarli Space-Time A* yapilandirmasi (PDF Denklem 1, YAML destekli).

    c(u -> v, t) = base_cost + alpha * rho_corridor(v, t) + beta * I_reverse_flow(u, v, t)
    """
    alpha: float = 2.0
    beta: float = 3.0
    time_window: int = 1

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.alpha < 0.0 or not math.isfinite(self.alpha):
            raise ValueError(f"alpha negatif olmayan sonlu bir sayi olmalidir: {self.alpha}")
        if self.beta < 0.0 or not math.isfinite(self.beta):
            raise ValueError(f"beta negatif olmayan sonlu bir sayi olmalidir: {self.beta}")
        if self.time_window < 0:
            raise ValueError(f"time_window negatif olamaz: {self.time_window}")

    @classmethod
    def from_dict(cls, data: Optional[Mapping[str, Any]]) -> CongestionAStarConfig:
        if not data:
            return cls()
        sec = data.get("congestion_astar", data)
        if not isinstance(sec, Mapping):
            sec = {}
        return cls(
            max_time_horizon=int(sec.get("max_time_horizon", 120)),
            max_expansions=int(sec.get("max_expansions", 25000)),
            allow_goal_wait_extension=bool(sec.get("allow_goal_wait_extension", True)),
            priority=PriorityConfig.from_dict(
                sec.get("priority") or data.get("priority")
            ),
            alpha=float(sec.get("alpha", 2.0)),
            beta=float(sec.get("beta", 3.0)),
            time_window=int(sec.get("time_window", 1)),
        )

    @classmethod
    def from_yaml(cls, config_path: str | Path) -> CongestionAStarConfig:
        return cls.from_dict(load_mapf_yaml_section(config_path))


class CongestionAwareSTAStarPlanner(PrioritizedSTAStarPlanner):
    """Rol 2 / Madde 3: Yogunluk Duyarli Space-Time A*.

    Kenar gecis maliyetine mesafeye ek olarak koridor rezervasyon yogunlugunu
    (rho_corridor) ve ters yonlu akis catismasini (I_reverse_flow) ceza olarak
    ekler; ayrica Rol 3 CoupledAllocator icin estimate_ticks arayuzunu saglar.
    """

    def __init__(self, config: Optional[CongestionAStarConfig] = None) -> None:
        cfg = config or CongestionAStarConfig()
        super().__init__(cfg)
        self.config: CongestionAStarConfig = cfg

    def _planner_tag(self) -> str:
        return "CongestionST-A*"

    def _build_step_cost_fn(
        self,
        state: SimulationState,
        robot_id: str,
        reservation_table: ReservationTable,
    ) -> Optional[StepCostFn]:
        alpha = self.config.alpha
        beta = self.config.beta
        time_window = self.config.time_window
        if alpha == 0.0 and beta == 0.0:
            return None

        # Her hucrenin yuruyebilir komsularini lokal olarak onbellekle
        neighbor_cache: dict[Position, list[Position]] = {}

        def _get_nbs(pos: Position) -> list[Position]:
            nbs = neighbor_cache.get(pos)
            if nbs is None:
                nbs = [
                    nb
                    for nb in state.warehouse.adjacency.get(pos, {}).keys()
                    if state.warehouse.cells.get(nb) != CellType.OBSTACLE
                ]
                neighbor_cache[pos] = nbs
            return nbs

        def step_cost(u: Position, v: Position, t: int, base_cost: float) -> float:
            cost = base_cost
            if alpha > 0.0:
                rho = reservation_table.corridor_density(
                    pos=v,
                    t=t + 1,
                    neighbors=_get_nbs(v),
                    time_window=time_window,
                    ignore_robot=robot_id,
                )
                cost += alpha * rho
            if beta > 0.0 and u != v:
                if reservation_table.has_reverse_flow(u, v, t, time_window=time_window):
                    cost += beta
            return cost

        return step_cost

    def _score_path_with_congestion(
        self,
        state: SimulationState,
        robot_id: str,
        path: list[Position],
        res_table: ReservationTable,
        start_t: int = 0,
    ) -> float:
        """Bir rotanin Denklem (1) altindaki toplam yogunluklu maliyetini hesaplar."""
        if len(path) < 2:
            return 0.0
        cost_fn = self._build_step_cost_fn(state, robot_id, res_table)
        total = 0.0
        for idx in range(len(path) - 1):
            u, v = path[idx], path[idx + 1]
            t = start_t + idx
            base = 1.0 if u == v else float(state.warehouse.edge_cost(u, v))
            if cost_fn is not None:
                total += cost_fn(u, v, t, base)
            else:
                total += base
        return total

    def estimate_ticks(
        self,
        state: SimulationState,
        robot: RobotState,
        order: Order,
        tentative: Mapping[str, str],
    ) -> float:
        """Return the penalty-weighted cost used to rank assignments."""
        return self.estimate_assignment(state, robot, order, tentative).routing_cost

    def estimate_assignment(
        self,
        state: SimulationState,
        robot: RobotState,
        order: Order,
        tentative: Mapping[str, str],
    ) -> AssignmentTravelEstimate:
        """Price both route legs, and count actual transitions separately."""
        obstacles = get_hard_obstacles(state)
        station = state.stations.get(order.target_station_id)
        if station is None or station.station_type != CellType.PICKING_STATION:
            return AssignmentTravelEstimate(math.inf, math.inf)

        d1 = self._distance_cache.distance(state, robot.position, order.rack_node, obstacles)
        if not math.isfinite(d1):
            return AssignmentTravelEstimate(math.inf, math.inf)
        d2 = self._distance_cache.distance(state, order.rack_node, station.position, obstacles)
        if not math.isfinite(d2):
            return AssignmentTravelEstimate(math.inf, math.inf)

        # Hafif rezervasyon tablosu: sabit robotlar + aktif rotalar + diger tentative atamalar
        res_table = ReservationTable(
            cell_capacities=state.warehouse.cell_capacities,
            hard_obstacles=obstacles,
        )
        for rid, other in state.robots.items():
            if rid == robot.robot_id:
                continue
            if other.status in (RobotStatus.BROKEN, RobotStatus.CHARGING) or other.remaining_action_ticks > 0:
                res_table.reserve_stationary(rid, other.position, start_t=0)
            elif len(other.path) >= 2:
                res_table.reserve_path(rid, other.path, hold_at_end=False, start_t=0)

        for other_oid, other_rid in sorted(tentative.items()):
            if other_rid == robot.robot_id or other_rid not in state.robots:
                continue
            other_order = state.orders.get(other_oid)
            if other_order is None:
                continue
            other_robot = state.robots[other_rid]
            other_station = state.stations.get(other_order.target_station_id)
            p1 = shortest_path_astar(
                state,
                other_robot.position,
                other_order.rack_node,
                hard_obstacles=obstacles,
                distance_cache=self._distance_cache,
            )
            if p1:
                res_table.reserve_path(other_rid, p1, hold_at_end=False, start_t=0)
                if other_station is not None:
                    p2 = shortest_path_astar(
                        state,
                        other_order.rack_node,
                        other_station.position,
                        hard_obstacles=obstacles,
                        distance_cache=self._distance_cache,
                    )
                    if p2:
                        res_table.reserve_path(
                            other_rid,
                            p2,
                            hold_at_end=False,
                            start_t=len(p1) - 1,
                        )

        # 1. Etap: robot.position -> order.rack_node (zaman-uzay + yogunluk cezasi)
        step_cost_fn = self._build_step_cost_fn(state, robot.robot_id, res_table)
        hop1_map = self._distance_cache.hop_distances_to(state, order.rack_node, obstacles)
        hop1 = start_hop_heuristic(state, robot.position, hop1_map, obstacles)
        leg1_horizon = min(self.config.max_time_horizon, (hop1 if hop1 >= 0 else int(d1)) + 40)
        leg1_path = space_time_astar(
            state=state,
            robot_id=robot.robot_id,
            start=robot.position,
            goal=order.rack_node,
            reservation_table=res_table,
            distance_cache=self._distance_cache,
            hard_obstacles=obstacles,
            max_time_horizon=leg1_horizon,
            max_expansions=min(self.config.max_expansions, 5000),
            require_safe_hold=False,
            step_cost_fn=step_cost_fn,
        )
        if leg1_path is not None:
            leg1_cost = self._score_path_with_congestion(
                state, robot.robot_id, leg1_path, res_table, start_t=0
            )
            t_after_leg1 = len(leg1_path) - 1
        else:
            raw_p1 = shortest_path_astar(
                state,
                robot.position,
                order.rack_node,
                hard_obstacles=obstacles,
                distance_cache=self._distance_cache,
            )
            leg1_cost = (
                self._score_path_with_congestion(state, robot.robot_id, raw_p1, res_table, start_t=0)
                if raw_p1
                else d1
            )
            t_after_leg1 = len(raw_p1) - 1 if raw_p1 else math.ceil(d1)

        # 2. Etap: order.rack_node -> station.position (t_after_leg1 zaman kaymasiyla yogunluk cezasi)
        raw_p2 = shortest_path_astar(
            state,
            order.rack_node,
            station.position,
            hard_obstacles=obstacles,
            distance_cache=self._distance_cache,
        )
        if raw_p2 is None:
            return AssignmentTravelEstimate(math.inf, math.inf)
        leg2_cost = self._score_path_with_congestion(
            state, robot.robot_id, raw_p2, res_table, start_t=t_after_leg1
        )
        return AssignmentTravelEstimate(leg1_cost + leg2_cost, t_after_leg1 + len(raw_p2) - 1)
