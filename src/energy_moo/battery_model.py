from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Optional

from src.core.models import RobotState


@dataclass
class BatteryPhysicsConfig:
    """YAML uzerinden okunan batarya tuketim ve CC-CV sarj parametreleri."""
    battery_capacity_wh: float = 500.0
    idle_battery_drain: float = 0.05
    step_battery_drain: float = 0.20
    load_energy_coeff: float = 0.02
    turn_battery_drain: float = 0.10
    action_battery_drain: float = 0.15
    charge_rate_per_tick: float = 5.0
    cc_cv_threshold_soc: float = 80.0
    cv_taper_min_factor: float = 0.25

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]] = None) -> "BatteryPhysicsConfig":
        if not cfg:
            return cls()
        engine_cfg = cfg.get("engine", cfg)
        energy_cfg = cfg.get("energy", {})
        merged = {**engine_cfg, **energy_cfg}
        return cls(
            battery_capacity_wh=float(merged.get("battery_capacity_wh", 500.0)),
            idle_battery_drain=float(merged.get("idle_battery_drain", 0.05)),
            step_battery_drain=float(merged.get("step_battery_drain", 0.20)),
            load_energy_coeff=float(merged.get("load_energy_coeff", 0.02)),
            turn_battery_drain=float(merged.get("turn_battery_drain", 0.10)),
            action_battery_drain=float(merged.get("action_battery_drain", 0.15)),
            charge_rate_per_tick=float(merged.get("charge_rate_per_tick", 5.0)),
            cc_cv_threshold_soc=float(merged.get("cc_cv_threshold_soc", 80.0)),
            cv_taper_min_factor=float(merged.get("cv_taper_min_factor", 0.25)),
        )


class BatteryModel:
    """Durum/yuk bagimli enerji tuketimi ve CC-CV sarj egrisi modeli."""

    def __init__(self, config: Optional[BatteryPhysicsConfig] = None) -> None:
        self.config = config or BatteryPhysicsConfig()

    def compute_step_drain(
        self,
        robot: RobotState,
        moved: bool,
        turned: bool,
        did_action: bool,
        default_drain: Optional[float] = None,
    ) -> float:
        """Bir simulasyon adimindaki (% SoC cinsinden) batarya tuketimini hesaplar.

        Her adimda sabit baz elektronik tuketim (``idle_battery_drain`` / hotel load)
        uygulanir; hareket, donus ve yukleme/bosaltma adimlari bu baz yukun uzerine eklenir.
        """
        cfg = self.config
        drain = cfg.idle_battery_drain
        if moved:
            drain += cfg.step_battery_drain + (cfg.load_energy_coeff * max(0.0, robot.load_weight))
        if turned:
            drain += cfg.turn_battery_drain
        if did_action:
            drain += cfg.action_battery_drain
        return max(0.0, drain)

    def compute_charge_delta(
        self,
        robot: RobotState,
        default_rate: Optional[float] = None,
    ) -> float:
        """CC-CV sarj egrisine gore adim basina (% SoC) dolum miktarini hesaplar.

        - %0 - cc_cv_threshold_soc (%80): Sabit Akim (CC) -> tam hiz (base_rate)
        - %80 - %100: Sabit Gerilim (CV) -> lineer azalan hiz (taper)
        """
        cfg = self.config
        base_rate = default_rate if default_rate is not None else cfg.charge_rate_per_tick
        soc = max(0.0, min(100.0, robot.battery_soc))

        if soc >= 100.0:
            return 0.0

        threshold = cfg.cc_cv_threshold_soc
        if soc < threshold:
            delta = base_rate
        else:
            remaining_span = max(1e-6, 100.0 - threshold)
            progress_in_cv = (soc - threshold) / remaining_span  # 0.0 -> 1.0
            factor = 1.0 - progress_in_cv * (1.0 - cfg.cv_taper_min_factor)
            delta = base_rate * max(cfg.cv_taper_min_factor, factor)

        return min(delta, 100.0 - soc)

    def estimate_travel_drain(
        self,
        distance_steps: int | float,
        load_weight: float = 0.0,
        estimated_turns: int = 0,
        actions: int = 0,
    ) -> float:
        """Verilen adim sayisi ve yuk icin tahmini % SoC tuketimini dondurur.

        ``compute_step_drain()`` ile birebir uyumlu olmasi icin hareket, donus ve islem
        adimlarinin her biri baz elektronik tuketim (``idle_battery_drain``) dahil hesaplanir.
        """
        if not math.isfinite(float(distance_steps)):
            return float("inf")
        cfg = self.config
        move_cost = float(distance_steps) * (
            cfg.idle_battery_drain + cfg.step_battery_drain + cfg.load_energy_coeff * max(0.0, load_weight)
        )
        turn_cost = estimated_turns * (cfg.idle_battery_drain + cfg.turn_battery_drain)
        action_cost = actions * (cfg.idle_battery_drain + cfg.action_battery_drain)
        return move_cost + turn_cost + action_cost

    def soc_to_wh(self, soc_delta: float) -> float:
        """Yuzde SoC degisimini Watt-saat (Wh) birimine cevirir."""
        return (soc_delta / 100.0) * self.config.battery_capacity_wh