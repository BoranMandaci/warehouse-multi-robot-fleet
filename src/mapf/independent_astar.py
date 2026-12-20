from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Mapping, Optional

from src.core.interfaces import BasePathPlanner, Paths
from src.core.models import (
    DecisionEvent,
    EventCategory,
    Order,
    Position,
    RobotState,
    RobotStatus,
    SimulationState,
)
from src.mapf.common import (
    DirectedDistanceCache,
    PriorityConfig,
    ReservationTable,
    compute_priority_key,
    enforce_step_safety,
    get_hard_obstacles,
    is_stationary_robot,
    load_mapf_yaml_section,
    plan_idle_yields,
    shortest_path_astar,
)


@dataclass(frozen=True)
class IndependentAStarConfig:
    """Bagimsiz En Kisa Yol + Yerel Bekleme yapilandirmasi (YAML destekli)."""
    max_expansions: Optional[int] = None
    deduplicate_wait_events: bool = True
    priority: PriorityConfig = field(default_factory=PriorityConfig)

    def __post_init__(self) -> None:
        if self.max_expansions is not None and self.max_expansions < 1:
            raise ValueError(
                f"max_expansions None veya en az 1 olmalidir: {self.max_expansions}"
            )

    @classmethod
    def from_dict(cls, data: Optional[Mapping[str, Any]]) -> IndependentAStarConfig:
        if not data:
            return cls()
        sec = data.get("independent_astar", data)
        if not isinstance(sec, Mapping):
            sec = {}
        max_exp = sec.get("max_expansions")
        return cls(
            max_expansions=int(max_exp) if max_exp is not None else None,
            deduplicate_wait_events=bool(sec.get("deduplicate_wait_events", True)),
            priority=PriorityConfig.from_dict(
                sec.get("priority") or data.get("priority")
            ),
        )

    @classmethod
    def from_yaml(cls, config_path: str | Path) -> IndependentAStarConfig:
        return cls.from_dict(load_mapf_yaml_section(config_path))


class IndependentAStarPlanner(BasePathPlanner):
    """Rol 2 / Madde 1: Bagimsiz En Kisa Yol + Yerel Bekleme (Baz Cizgi).

    Her robot diger robotlari goz ardi ederek yonlu depo grafinda bireysel
    en kisa A* yolunu hesaplar; bir sonraki adimda onundeki hucre doluysa
    veya takas/dugum carpismasi olusacaksa yerel olarak bekler.
    """

    def __init__(self, config: Optional[IndependentAStarConfig] = None) -> None:
        self.config = config or IndependentAStarConfig()
        self._distance_cache = DirectedDistanceCache()
        self._last_wait_key: dict[str, Optional[tuple[str, Position]]] = {}

    def estimate_ticks(
        self,
        state: SimulationState,
        robot: RobotState,
        order: Order,
        tentative: Mapping[str, str],
    ) -> float:
        """Coupled mod arayuzu uyumlulugu icin statik yonlu en kisa yol tahmini."""
        obstacles = get_hard_obstacles(state)
        station = state.stations.get(order.target_station_id)
        if station is None:
            return math.inf
        d1 = self._distance_cache.distance(state, robot.position, order.rack_node, obstacles)
        if not math.isfinite(d1):
            return math.inf
        d2 = self._distance_cache.distance(state, order.rack_node, station.position, obstacles)
        if not math.isfinite(d2):
            return math.inf
        return d1 + d2

    def plan_paths(
        self,
        state: SimulationState,
        goals: dict[str, Position],
        reservations: Optional[dict[Any, Any]] = None,
    ) -> tuple[Paths, list[DecisionEvent]]:
        paths: Paths = {}
        events: list[DecisionEvent] = []
        hard_obstacles = get_hard_obstacles(state)
        ext_res: Optional[ReservationTable] = None
        if reservations is not None:
            ext_res = ReservationTable(
                cell_capacities=state.warehouse.cell_capacities,
                hard_obstacles=hard_obstacles,
            )
            ext_res.load_external_reservations(reservations)

        # 1. Her aktif robot icin diger robotlari goz ardi eden bagimsiz en kisa A* yolu
        active_rids: list[str] = []
        active_desired_next: set[Position] = set()

        for rid in sorted(state.robots.keys()):
            robot = state.robots[rid]
            cur = robot.position
            goal = goals.get(rid)

            if is_stationary_robot(robot, goals):
                self._last_wait_key[rid] = None
                paths[rid] = [cur]
                continue

            if goal is None:
                # IDLE robotlar asama 2'de yield kurallarina gore planlanir
                continue

            active_rids.append(rid)
            raw_path = shortest_path_astar(
                state=state,
                start=cur,
                goal=goal,
                hard_obstacles=hard_obstacles,
                distance_cache=self._distance_cache,
                max_expansions=self.config.max_expansions,
            )

            if raw_path is None or len(raw_path) < 2:
                paths[rid] = [cur, cur]
                wait_key = ("unreachable", goal)
                if (
                    not self.config.deduplicate_wait_events
                    or self._last_wait_key.get(rid) != wait_key
                ):
                    self._last_wait_key[rid] = wait_key
                    events.append(
                        DecisionEvent(
                            tick=state.tick,
                            category=EventCategory.YIELDING,
                            actors=[rid],
                            reason=(
                                f"[IndependentA*] {rid} hedefe ({goal}) ulasilabilir yol "
                                f"bulamadigi icin yerinde bekledi."
                            ),
                            metadata={"planner": "independent_astar", "goal": goal},
                        )
                    )
            else:
                paths[rid] = raw_path
                active_desired_next.add(raw_path[1])

        # 2. Istasyon / gecit / koridor tikayan IDLE robotlari kenara cek (yield)
        idle_events = plan_idle_yields(
            state=state,
            goals=goals,
            paths=paths,
            hard_obstacles=hard_obstacles,
            active_desired_next=active_desired_next,
            planner_tag="IndependentA*",
        )
        events.extend(idle_events)

        # 3. Oncelik sirasina gore tek adimlik yerel bekleme & sifir carpisma guvencesi
        priority_order = sorted(
            state.robots.keys(),
            key=lambda rid: (
                compute_priority_key(
                    state,
                    state.robots[rid],
                    goals[rid],
                    config=self.config.priority,
                    heuristic_dist=float(len(paths.get(rid, ()))),
                )
                if rid in goals
                else (4, 0.0, 0.0, rid)
            ),
        )
        safety_events = enforce_step_safety(
            state=state,
            goals=goals,
            paths=paths,
            hard_obstacles=hard_obstacles,
            priority_order=priority_order,
            planner_tag="IndependentA*",
            external_reservations=ext_res,
        )

        # Bekleme olaylarini deduplicate et (istege bagli)
        held_rids: set[str] = set()
        for ev in safety_events:
            rid = ev.actors[0]
            held_rids.add(rid)
            target = ev.metadata.get("blocked_target", state.robots[rid].position)
            wait_key = ("occupied", target)
            if (
                not self.config.deduplicate_wait_events
                or self._last_wait_key.get(rid) != wait_key
            ):
                self._last_wait_key[rid] = wait_key
                events.append(ev)

        for rid in active_rids:
            if rid not in held_rids and len(paths[rid]) >= 2 and paths[rid][1] != state.robots[rid].position:
                self._last_wait_key[rid] = None

        return paths, events
