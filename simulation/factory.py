"""Tum 4 cekirdek/algoritma rolunu tek YAML yapilandirmasiyla birlestiren strateji fabrikasi.

Bu modul hem canli kontrol paneli (simulation/dashboard/) hem paralel deney motoru
(simulation/run_experiments.py) hem de scripts/run_scheduling_experiments.py (--providers simulation.factory)
tarafindan ortak kullanilir.
"""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
from typing import Any, Mapping, Optional
import yaml

from src.core.engine import EngineConfig, SimulationEngine
from src.core.faults import FaultInjector, FaultType, ScheduledFault
from src.core.interfaces import AssignmentTravelEstimate, BasePathPlanner, Paths
from src.core.models import (
    DecisionEvent,
    Order,
    Position,
    RobotState,
    SimulationState,
)
from src.core.order_generator import OrderGenerator, OrderGeneratorConfig
from src.core.scenario import ScenarioConfig, spawn_fleet_deterministically
from src.core.warehouse import load_warehouse_from_yaml
from src.energy_moo import WarehouseEnergyManager
from src.mapf import (
    CongestionAStarConfig,
    CongestionAwareSTAStarPlanner,
    DeadlockGuardedPlanner,
    build_path_planner,
)
from src.scheduling.assignment_costs import directed_distance

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = ROOT_DIR / "simulation" / "configs" / "default_sim.yaml"
MAPS_DIR = ROOT_DIR / "assets" / "maps"

AVAILABLE_PLANNERS: tuple[str, ...] = (
    "independent_astar",
    "prioritized_st_astar",
    "congestion_astar",
    "cbs",
    "ecbs",
    "rhcr",
    "pibt",
)

AVAILABLE_ALLOCATORS: tuple[str, ...] = (
    "greedy",
    "hungarian",
    "cbba",
)

AVAILABLE_SCHEDULING_MODES: tuple[str, ...] = (
    "decoupled",
    "coupled",
)

AVAILABLE_CHARGING_POLICIES: tuple[str, ...] = (
    "reactive",
    "proactive",
    "opportunistic",
)

AVAILABLE_ORDER_PROFILES: tuple[str, ...] = (
    "poisson",
    "burst",
)


def deep_merge(base: Mapping[str, Any], overrides: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """Iki sozlugu derinlemesine birlestirir; orijinal nesneleri degistirmez."""
    merged = deepcopy(dict(base))
    if not overrides:
        return merged
    for key, value in overrides.items():
        if (
            key in merged
            and isinstance(merged[key], Mapping)
            and isinstance(value, Mapping)
        ):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_yaml_config(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    overrides: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """YAML dosyasini okur ve istege bagli gecersiz kilmalari (overrides) uygular."""
    path = Path(config_path)
    if not path.is_absolute() and not path.exists():
        candidate = ROOT_DIR / path
        if candidate.exists():
            path = candidate
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, Mapping):
        raw = {}
    return deep_merge(raw, overrides)


class _CoupledEstimatorWrapper(BasePathPlanner):
    """CongestionAwareSTAStarPlanner disindaki MAPF planlayicilarini Coupled mod icin uyumlu hale getirir."""

    def __init__(self, inner: BasePathPlanner, estimator: CongestionAwareSTAStarPlanner) -> None:
        self.inner = inner
        self._estimator = estimator

    @property
    def last_detection(self):
        return getattr(self.inner, "last_detection", None)

    def estimate_ticks(
        self,
        state: SimulationState,
        robot: RobotState,
        order: Order,
        tentative: Mapping[str, str],
    ) -> float:
        return float(self._estimator.estimate_ticks(state, robot, order, tentative))

    def estimate_assignment(
        self,
        state: SimulationState,
        robot: RobotState,
        order: Order,
        tentative: Mapping[str, str],
    ) -> AssignmentTravelEstimate:
        est_fn = getattr(self._estimator, "estimate_assignment", None)
        if callable(est_fn):
            return est_fn(state, robot, order, tentative)
        ticks = self.estimate_ticks(state, robot, order, tentative)
        return AssignmentTravelEstimate(elapsed_ticks=ticks, routing_cost=ticks)

    def plan_paths(
        self,
        state: SimulationState,
        goals: dict[str, Position],
        reservations: Optional[dict[Any, Any]] = None,
    ) -> tuple[Paths, list[DecisionEvent]]:
        return self.inner.plan_paths(state, goals, reservations=reservations)


def _is_congestion_planner(planner: BasePathPlanner) -> bool:
    if isinstance(planner, CongestionAwareSTAStarPlanner):
        return True
    if isinstance(planner, DeadlockGuardedPlanner):
        return isinstance(planner.inner_planner, CongestionAwareSTAStarPlanner)
    return False


def _make_energy_admission_cost_fn(energy_manager: WarehouseEnergyManager):
    """Decoupled modda Rol 4 enerji yeterlilik kontrolunu (can_accept_task) gorev atamaya baglar."""

    def cost_fn(robot: RobotState, order: Order, state: SimulationState) -> float:
        if not energy_manager.can_accept_task(robot, order, state):
            return math.inf
        return float(directed_distance(state, robot.position, order.rack_node))

    return cost_fn


def create_strategies(config: Mapping[str, Any]) -> dict[str, Any]:
    """Rol 2 (MAPF) ve Rol 4 (Enerji/MOO) stratejilerini YAML sozlugunden uretir.

    scripts/run_scheduling_experiments.py --providers simulation.factory arayuzu ile tam uyumludur.
    """
    mapf_section = config.get("mapf") if isinstance(config, Mapping) else None
    if not isinstance(mapf_section, Mapping):
        mapf_section = {"planner": "prioritized_st_astar", "enable_deadlock_recovery": True}

    path_planner = build_path_planner(mapf_section)

    sched_section = config.get("scheduling") if isinstance(config, Mapping) else None
    mode = str(sched_section.get("mode", "decoupled")).lower() if isinstance(sched_section, Mapping) else "decoupled"
    if mode == "coupled" and not _is_congestion_planner(path_planner):
        estimator = CongestionAwareSTAStarPlanner(CongestionAStarConfig.from_dict(mapf_section))
        path_planner = _CoupledEstimatorWrapper(path_planner, estimator)

    energy_manager = WarehouseEnergyManager(config)
    return {
        "path_planner": path_planner,
        "energy_manager": energy_manager,
    }


def _resolve_map_path(map_path: str | Path, base_dir: Optional[Path] = None) -> Path:
    raw = Path(map_path)
    if raw.is_absolute() or raw.exists():
        return raw
    if base_dir is not None:
        candidate = base_dir / raw
        if candidate.exists():
            return candidate
    candidate = ROOT_DIR / raw
    if candidate.exists():
        return candidate
    return raw


def _build_engine_config(raw: Mapping[str, Any]) -> EngineConfig:
    sec = raw.get("engine") or {}
    if not isinstance(sec, Mapping):
        sec = {}
    max_log = sec.get("max_event_log_size")
    return EngineConfig(
        enable_turn_penalty=bool(sec.get("enable_turn_penalty", False)),
        enable_fault_preemption=bool(sec.get("enable_fault_preemption", True)),
        pickup_duration_ticks=int(sec.get("pickup_duration_ticks", 1)),
        dropoff_duration_ticks=int(sec.get("dropoff_duration_ticks", 1)),
        step_battery_drain=float(sec.get("step_battery_drain", 0.20)),
        load_energy_coeff=float(sec.get("load_energy_coeff", 0.02)),
        turn_battery_drain=float(sec.get("turn_battery_drain", 0.10)),
        action_battery_drain=float(sec.get("action_battery_drain", 0.15)),
        idle_battery_drain=float(sec.get("idle_battery_drain", 0.05)),
        charge_rate_per_tick=float(sec.get("charge_rate_per_tick", 5.0)),
        battery_capacity_wh=float(sec.get("battery_capacity_wh", 500.0)),
        max_event_log_size=int(max_log) if max_log is not None else None,
    )


def _build_scenario_config(raw: Mapping[str, Any]) -> ScenarioConfig:
    sec = raw.get("scenario") or {}
    if not isinstance(sec, Mapping):
        sec = {}
    return ScenarioConfig(
        map_path=str(sec.get("map_path", "assets/maps/standard_bidirectional.yaml")),
        num_robots=int(sec.get("num_robots", 6)),
        seed=int(sec.get("seed", 42)),
        horizon_ticks=int(sec.get("horizon_ticks", 200)),
        initial_battery_soc=float(sec.get("initial_battery_soc", 100.0)),
    )


def _build_order_config(raw: Mapping[str, Any], default_seed: int) -> OrderGeneratorConfig:
    sec = raw.get("order_generator") or {}
    if not isinstance(sec, Mapping):
        sec = {}
    profile = str(sec.get("profile", "poisson")).strip().lower()
    if profile not in AVAILABLE_ORDER_PROFILES:
        raise ValueError(f"Gecersiz order_generator.profile: {profile!r}")
    return OrderGeneratorConfig(
        seed=int(sec.get("seed", default_seed)),
        profile=profile,
        base_rate=float(sec.get("base_rate", 0.25)),
        burst_multiplier=float(sec.get("burst_multiplier", 3.0)),
        burst_period=int(sec.get("burst_period", 100)),
        burst_duration=int(sec.get("burst_duration", 25)),
        express_ratio=float(sec.get("express_ratio", 0.2)),
        normal_slack_ticks=int(sec.get("normal_slack_ticks", 80)),
        express_slack_ticks=int(sec.get("express_slack_ticks", 35)),
        min_weight=float(sec.get("min_weight", 1.0)),
        max_weight=float(sec.get("max_weight", 15.0)),
    )


def _build_fault_injector(raw: Mapping[str, Any]) -> FaultInjector:
    entries = raw.get("faults") if "faults" in raw else raw.get("scheduled_faults")
    entries = entries or []
    scheduled: list[ScheduledFault] = []
    if isinstance(entries, list):
        for item in entries:
            if not isinstance(item, Mapping):
                continue
            raw_cells = item.get("target_cells") or item.get("cells") or []
            cells = [
                (int(c[0]), int(c[1]))
                for c in raw_cells
                if isinstance(c, (list, tuple)) and len(c) == 2
            ]
            trigger_tick = item.get("trigger_tick", item.get("tick"))
            target_robot_id = item.get("target_robot_id", item.get("robot_id"))
            scheduled.append(
                ScheduledFault(
                    trigger_tick=int(trigger_tick),
                    fault_type=FaultType(str(item["fault_type"]).lower()),
                    target_robot_id=str(target_robot_id) if target_robot_id is not None else None,
                    target_cells=cells,
                    duration_ticks=(
                        int(item["duration_ticks"])
                        if item.get("duration_ticks") is not None
                        else None
                    ),
                    speed_divisor=int(item.get("speed_divisor", 2)),
                    reason=str(item.get("reason", "")),
                )
            )
    return FaultInjector(scheduled_faults=scheduled)


def build_integrated_simulation(
    config: Mapping[str, Any] | str | Path = DEFAULT_CONFIG_PATH,
    overrides: Optional[Mapping[str, Any]] = None,
) -> tuple[SimulationEngine, ScenarioConfig, dict[str, Any]]:
    """Rol 1 + Rol 2 + Rol 3 + Rol 4'un tamamini tek noktadan baglayarak SimulationEngine uretir."""
    base_dir: Optional[Path] = None
    if isinstance(config, (str, Path)):
        cfg_path = Path(config)
        if not cfg_path.is_absolute() and not cfg_path.exists():
            cfg_path = ROOT_DIR / cfg_path
        base_dir = cfg_path.resolve().parent
        merged = load_yaml_config(cfg_path, overrides=overrides)
    else:
        merged = deep_merge(config, overrides)

    # R5-5: scenario.seed override edildiyse ve order_generator.seed ayri verilmediyse senkronize et
    if overrides and isinstance(overrides.get("scenario"), Mapping) and "seed" in overrides["scenario"]:
        og_ov = overrides.get("order_generator")
        if not (isinstance(og_ov, Mapping) and "seed" in og_ov):
            merged.setdefault("order_generator", {})
            merged["order_generator"]["seed"] = int(overrides["scenario"]["seed"])

    scenario_cfg = _build_scenario_config(merged)
    resolved_map = _resolve_map_path(scenario_cfg.map_path, base_dir=base_dir)
    warehouse, stations = load_warehouse_from_yaml(resolved_map)
    engine_cfg = _build_engine_config(merged)
    order_cfg = _build_order_config(merged, default_seed=scenario_cfg.seed)
    fault_injector = _build_fault_injector(merged)

    robots = spawn_fleet_deterministically(
        warehouse=warehouse,
        stations=stations,
        num_robots=scenario_cfg.num_robots,
        seed=scenario_cfg.seed,
        initial_battery_soc=scenario_cfg.initial_battery_soc,
    )
    state = SimulationState(
        tick=0,
        warehouse=warehouse,
        robots=robots,
        orders={},
        stations=stations,
    )

    strategies = create_strategies(merged)
    path_planner = strategies["path_planner"]
    energy_manager = strategies["energy_manager"]

    sched_section = merged.get("scheduling") or {}
    if not isinstance(sched_section, Mapping):
        sched_section = {}

    from src.scheduling import build_allocator
    from src.scheduling.architecture_modes import CoupledAllocator
    from src.scheduling.contingency_handler import ContingencyHandler

    task_allocator = build_allocator(sched_section)
    handover_policy = None
    if "handover" in sched_section and isinstance(sched_section["handover"], Mapping):
        handover_policy = ContingencyHandler(**sched_section["handover"])

    mode = str(sched_section.get("mode", "decoupled")).lower()
    if mode == "coupled":
        coupled_kwargs = dict(sched_section.get("coupled") or {})
        task_allocator = CoupledAllocator(
            task_allocator,
            path_planner,
            energy_manager.quote_assignment,
            **coupled_kwargs,
        )
    elif mode != "decoupled":
        raise ValueError(f"Bilinmeyen scheduling mode: {mode!r}")

    allocation_cost_fn = (
        _make_energy_admission_cost_fn(energy_manager)
        if mode == "decoupled"
        else None
    )

    engine = SimulationEngine(
        state=state,
        path_planner=path_planner,
        task_allocator=task_allocator,
        energy_manager=energy_manager,
        config=engine_cfg,
        order_generator=OrderGenerator(warehouse, stations, order_cfg),
        fault_injector=fault_injector,
        allocation_cost_fn=allocation_cost_fn,
        handover_policy=handover_policy,
    )
    return engine, scenario_cfg, merged


def list_available_maps() -> list[dict[str, str]]:
    """assets/maps altindaki tum YAML depo haritalarini listeler."""
    maps: list[dict[str, str]] = []
    if not MAPS_DIR.exists():
        return maps
    for path in sorted(MAPS_DIR.glob("*.yaml")):
        rel = path.relative_to(ROOT_DIR).as_posix()
        maps.append({"id": path.stem, "label": path.stem.replace("_", " ").title(), "path": rel})
    return maps


def list_available_options() -> dict[str, Any]:
    """Canli kontrol paneli secicileri icin kullanilabilir tum secenekleri dondurur."""
    return {
        "maps": list_available_maps(),
        "planners": list(AVAILABLE_PLANNERS),
        "allocators": list(AVAILABLE_ALLOCATORS),
        "scheduling_modes": list(AVAILABLE_SCHEDULING_MODES),
        "charging_policies": list(AVAILABLE_CHARGING_POLICIES),
        "order_profiles": list(AVAILABLE_ORDER_PROFILES),
    }
