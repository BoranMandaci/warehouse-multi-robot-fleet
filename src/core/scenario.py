from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional
import numpy as np
import yaml

from src.core.engine import EngineConfig, SimulationEngine
from src.core.faults import FaultInjector
from src.core.interfaces import BaseEnergyManager, BasePathPlanner, BaseTaskAllocator
from src.core.mocks import MockEnergyManager, MockPathPlanner, MockTaskAllocator
from src.core.models import (
    CellType,
    Position,
    RobotState,
    SimulationState,
    StationState,
    WarehouseGraph,
)
from src.core.order_generator import OrderGenerator, OrderGeneratorConfig
from src.core.warehouse import load_warehouse_from_yaml


@dataclass
class ScenarioConfig:
    """YAML uzerinden okunan butunlesik senaryo ve filo yapilandirmasi."""
    map_path: str = "assets/maps/standard_bidirectional.yaml"
    num_robots: int = 6
    seed: int = 42
    horizon_ticks: int = 200
    initial_battery_soc: float = 100.0

    def __post_init__(self) -> None:
        if self.num_robots < 1:
            raise ValueError(f"num_robots en az 1 olmalidir: {self.num_robots}")
        if self.horizon_ticks < 1:
            raise ValueError(f"horizon_ticks en az 1 olmalidir: {self.horizon_ticks}")
        if not (0.0 < self.initial_battery_soc <= 100.0):
            raise ValueError(
                f"initial_battery_soc (0, 100] araliginda olmalidir: {self.initial_battery_soc}"
            )

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> ScenarioConfig:
        if not isinstance(raw, Mapping):
            raw = {}
        sec = (raw.get("scenario") or {}) if "scenario" in raw else {}
        if not isinstance(sec, Mapping):
            sec = {}
        return cls(
            map_path=str(sec.get("map_path", "assets/maps/standard_bidirectional.yaml")),
            num_robots=int(sec.get("num_robots", 6)),
            seed=int(sec.get("seed", 42)),
            horizon_ticks=int(sec.get("horizon_ticks", 200)),
            initial_battery_soc=float(sec.get("initial_battery_soc", 100.0)),
        )

    @classmethod
    def from_yaml(cls, file_path: str | Path) -> ScenarioConfig:
        path = Path(file_path)
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        return cls.from_dict(raw)


def spawn_fleet_deterministically(
    warehouse: WarehouseGraph,
    stations: dict[str, StationState],
    num_robots: int,
    seed: int = 42,
    initial_battery_soc: float = 100.0,
) -> dict[str, RobotState]:
    """Deterministik ve cakismasiz bicimde koridor/cep hucrelerine filo yerlestirir."""
    if num_robots < 1:
        raise ValueError(f"num_robots en az 1 olmalidir: {num_robots}")
    if not (0.0 < initial_battery_soc <= 100.0):
        raise ValueError(
            f"initial_battery_soc (0, 100] araliginda olmalidir: {initial_battery_soc}"
        )

    throat_cells: set[Position] = set()
    for st in stations.values():
        nbs = warehouse.get_neighbors(st.position)
        if len(nbs) == 1:
            throat_cells.add(nbs[0])

    walkable_cells = sorted(
        pos
        for pos, ctype in warehouse.cells.items()
        if ctype in (CellType.AISLE, CellType.PASSING_BAY)
    )
    preferred_cells = [p for p in walkable_cells if p not in throat_cells]
    fallback_cells = [p for p in walkable_cells if p in throat_cells]
    total_available = len(preferred_cells) + len(fallback_cells)
    if num_robots > total_available:
        raise ValueError(
            f"Yetersiz yuruyebilir hucre: {num_robots} robot isteniyor ancak {total_available} uygun hucre var."
        )

    rng = np.random.default_rng(seed)
    chosen: list[Position] = []
    if num_robots <= len(preferred_cells):
        idxs = rng.choice(len(preferred_cells), size=num_robots, replace=False)
        chosen = [preferred_cells[int(i)] for i in sorted(idxs)]
    else:
        chosen = list(preferred_cells)
        rem = num_robots - len(preferred_cells)
        idxs = rng.choice(len(fallback_cells), size=rem, replace=False)
        chosen.extend(fallback_cells[int(i)] for i in sorted(idxs))

    return {
        f"R{i + 1:02d}": RobotState(
            robot_id=f"R{i + 1:02d}",
            position=pos,
            battery_soc=initial_battery_soc,
        )
        for i, pos in enumerate(chosen)
    }


def _resolve_map_path(map_path: str | Path, config_path: Path) -> Path:
    """Goreli harita yolunu CWD, config klasoru ve depo koku sirasiyla cozer."""
    raw = Path(map_path)
    if raw.is_absolute() or raw.exists():
        return raw
    from_cfg = config_path.resolve().parent / raw
    if from_cfg.exists():
        return from_cfg
    from_root = Path(__file__).resolve().parents[2] / raw
    if from_root.exists():
        return from_root
    return raw


def build_simulation_from_yaml(
    config_path: str | Path,
    path_planner: Optional[BasePathPlanner] = None,
    task_allocator: Optional[BaseTaskAllocator] = None,
    energy_manager: Optional[BaseEnergyManager] = None,
) -> tuple[SimulationEngine, ScenarioConfig]:
    """Tek YAML yapilandirma dosyasindan tam hazir SimulationEngine ve ScenarioConfig uretir."""
    cfg_path = Path(config_path)
    with cfg_path.open("r", encoding="utf-8") as config_file:
        raw = yaml.safe_load(config_file)
    if not isinstance(raw, dict):
        raw = {}

    scenario_cfg = ScenarioConfig.from_dict(raw)
    resolved_map = _resolve_map_path(scenario_cfg.map_path, cfg_path)
    warehouse, stations = load_warehouse_from_yaml(resolved_map)
    engine_cfg = EngineConfig.from_dict(raw)
    order_cfg = OrderGeneratorConfig.from_dict(raw, default_seed=scenario_cfg.seed)
    fault_injector = FaultInjector.from_dict(raw)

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
    handover_policy = None
    scheduling = raw.get("scheduling")
    if isinstance(scheduling, dict):
        handover_cfg = scheduling.get("handover")
        if isinstance(handover_cfg, dict):
            from src.scheduling.contingency_handler import ContingencyHandler

            handover_policy = ContingencyHandler(**handover_cfg)
        if task_allocator is None and "allocator" in scheduling:
            from src.scheduling import build_allocator

            task_allocator = build_allocator(scheduling)
            mode = scheduling.get("mode", "decoupled")
            if mode == "coupled":
                from src.scheduling.architecture_modes import CoupledAllocator

                energy_quote = getattr(energy_manager, "quote_assignment", None)
                if not callable(getattr(path_planner, "estimate_ticks", None)) or not callable(energy_quote):
                    raise ValueError("Coupled scheduling requires a congestion estimator and assignment energy quotes")
                coupled_raw = scheduling.get("coupled")
                coupled_cfg = {
                    "congestion_threshold_ticks": 4,
                    "min_improvement": 1.0,
                    "energy_weight": 1.0,
                    "queue_weight": 1.0,
                    **(coupled_raw if isinstance(coupled_raw, dict) else {}),
                }
                task_allocator = CoupledAllocator(
                    task_allocator, path_planner, energy_quote, **coupled_cfg
                )
            elif mode != "decoupled":
                raise ValueError(f"Unknown scheduling mode: {mode!r}")
    engine = SimulationEngine(
        state=state,
        path_planner=path_planner or MockPathPlanner(),
        task_allocator=task_allocator or MockTaskAllocator(),
        energy_manager=energy_manager or MockEnergyManager(),
        config=engine_cfg,
        order_generator=OrderGenerator(warehouse, stations, order_cfg),
        fault_injector=fault_injector,
        handover_policy=handover_policy,
    )
    return engine, scenario_cfg
