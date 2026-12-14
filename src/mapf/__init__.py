from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from src.core.interfaces import BasePathPlanner
from src.mapf.cbs import (
    CBSConfig,
    CBSSolveStats,
    Conflict,
    EdgeConstraint,
    ExactCBSPlanner,
    VertexConstraint,
    find_all_conflicts,
    solve_cbs_subset,
)
from src.mapf.common import (
    DirectedDistanceCache,
    PriorityConfig,
    ReservationTable,
    load_mapf_yaml_section,
)
from src.mapf.congestion_astar import (
    CongestionAStarConfig,
    CongestionAwareSTAStarPlanner,
)
from src.mapf.deadlock import (
    DeadlockConfig,
    DeadlockDetectionResult,
    DeadlockGuardedPlanner,
    DeadlockResolver,
    build_wait_for_graph,
    find_wait_for_cycles,
)
from src.mapf.ecbs import (
    ECBSConfig,
    ECBSPlanner,
    ECBSSolveStats,
    ecbs_low_level_focal_search,
    solve_ecbs_subset,
)
from src.mapf.independent_astar import (
    IndependentAStarConfig,
    IndependentAStarPlanner,
)
from src.mapf.pibt import (
    PIBTConfig,
    PIBTPlanner,
)
from src.mapf.prioritized_st_astar import (
    PrioritizedSTAStarConfig,
    PrioritizedSTAStarPlanner,
    space_time_astar,
)
from src.mapf.rhcr import (
    RHCRConfig,
    RHCRPlanner,
    windowed_space_time_astar,
)


def build_path_planner(
    config: Mapping[str, Any],
    enable_deadlock_recovery: bool | None = None,
) -> BasePathPlanner:
    """YAML 'mapf' sozlugunden Rol 2 rota planlayici ornegi uretir (Zero Hardcoding)."""
    sec = config.get("mapf", config) if isinstance(config, Mapping) else {}
    if not isinstance(sec, Mapping):
        sec = {}
    name = str(sec.get("planner", "prioritized_st_astar")).strip().lower()

    if name == "independent_astar":
        planner: BasePathPlanner = IndependentAStarPlanner(IndependentAStarConfig.from_dict(sec))
    elif name == "prioritized_st_astar":
        planner = PrioritizedSTAStarPlanner(PrioritizedSTAStarConfig.from_dict(sec))
    elif name == "congestion_astar":
        planner = CongestionAwareSTAStarPlanner(CongestionAStarConfig.from_dict(sec))
    elif name == "cbs":
        planner = ExactCBSPlanner(CBSConfig.from_dict(sec))
    elif name == "ecbs":
        planner = ECBSPlanner(ECBSConfig.from_dict(sec))
    elif name == "rhcr":
        planner = RHCRPlanner(RHCRConfig.from_dict(sec))
    elif name == "pibt":
        planner = PIBTPlanner(PIBTConfig.from_dict(sec))
    else:
        raise ValueError(
            f"Bilinmeyen MAPF planlayici: {name!r}. "
            "Gecerliler: independent_astar, prioritized_st_astar, congestion_astar, cbs, ecbs, rhcr, pibt"
        )

    use_deadlock = (
        bool(enable_deadlock_recovery)
        if enable_deadlock_recovery is not None
        else bool(sec.get("enable_deadlock_recovery", False))
    )
    if use_deadlock:
        planner = DeadlockGuardedPlanner(planner, config=DeadlockConfig.from_dict(sec))
    return planner


def build_path_planner_from_yaml(
    config_path: str | Path,
    planner_override: str | None = None,
    enable_deadlock_recovery: bool | None = None,
) -> BasePathPlanner:
    """YAML dosyasindan dogrudan Rol 2 rota planlayici olusturur."""
    sec = load_mapf_yaml_section(config_path)
    if planner_override is not None:
        sec = dict(sec)
        sec["planner"] = planner_override
    return build_path_planner(sec, enable_deadlock_recovery=enable_deadlock_recovery)


__all__ = [
    "CBSConfig",
    "CBSSolveStats",
    "Conflict",
    "CongestionAStarConfig",
    "CongestionAwareSTAStarPlanner",
    "DeadlockConfig",
    "DeadlockDetectionResult",
    "DeadlockGuardedPlanner",
    "DeadlockResolver",
    "DirectedDistanceCache",
    "ECBSConfig",
    "ECBSPlanner",
    "ECBSSolveStats",
    "EdgeConstraint",
    "ExactCBSPlanner",
    "IndependentAStarConfig",
    "IndependentAStarPlanner",
    "PIBTConfig",
    "PIBTPlanner",
    "PrioritizedSTAStarConfig",
    "PrioritizedSTAStarPlanner",
    "PriorityConfig",
    "RHCRConfig",
    "RHCRPlanner",
    "ReservationTable",
    "VertexConstraint",
    "build_path_planner",
    "build_path_planner_from_yaml",
    "build_wait_for_graph",
    "ecbs_low_level_focal_search",
    "find_all_conflicts",
    "find_wait_for_cycles",
    "load_mapf_yaml_section",
    "solve_cbs_subset",
    "solve_ecbs_subset",
    "space_time_astar",
    "windowed_space_time_astar",
]
