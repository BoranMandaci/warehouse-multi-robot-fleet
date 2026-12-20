from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
import json
from pathlib import Path
from typing import Any, Mapping
import numpy as np
import yaml

from src.core.models import (
    CellType,
    Order,
    OrderStatus,
    Position,
    StationState,
    WarehouseGraph,
)


class ArrivalProfile(str, Enum):
    POISSON = "poisson"  # Sabit ortalamali homojen Poisson varisi
    BURST = "burst"      # Periyodik yogun saat (peak-hour) dalgalari


@dataclass
class OrderGeneratorConfig:
    seed: int = 42
    profile: ArrivalProfile = ArrivalProfile.POISSON
    base_rate: float = 0.25          # Tick basina ortalama siparis (lambda)
    burst_multiplier: float = 3.0    # Yogun saatte lambda carpani
    burst_period: int = 100          # Kac tickte bir yogun saat baslar
    burst_duration: int = 25         # Yogun saat kac tick surer
    express_ratio: float = 0.2       # Ekspres (oncelik=2) siparis orani
    normal_slack_ticks: int = 80     # Normal siparis teslim suresi (d_i = r_i + slack)
    express_slack_ticks: int = 35    # Ekspres siparis teslim suresi
    min_weight: float = 1.0          # kg
    max_weight: float = 15.0         # kg

    def __post_init__(self) -> None:
        if isinstance(self.profile, ArrivalProfile):
            pass
        elif isinstance(self.profile, str):
            try:
                self.profile = ArrivalProfile(self.profile.strip().lower())
            except ValueError as exc:
                raise ValueError(
                    f"Gecersiz siparis varis profili: {self.profile!r}. "
                    f"Beklenen: {[p.value for p in ArrivalProfile]}"
                ) from exc
        else:
            raise ValueError(
                f"Gecersiz siparis varis profili tipi: {type(self.profile).__name__}"
            )
        if self.base_rate < 0.0:
            raise ValueError(f"base_rate negatif olamaz: {self.base_rate}")
        if self.burst_multiplier < 0.0:
            raise ValueError(f"burst_multiplier negatif olamaz: {self.burst_multiplier}")
        if self.burst_period < 1:
            raise ValueError(f"burst_period en az 1 olmalidir: {self.burst_period}")
        if self.burst_duration < 0:
            raise ValueError(f"burst_duration negatif olamaz: {self.burst_duration}")
        if self.burst_duration > self.burst_period:
            raise ValueError(
                f"burst_duration ({self.burst_duration}) burst_period ({self.burst_period}) degerini asamaz."
            )
        if not (0.0 <= self.express_ratio <= 1.0):
            raise ValueError(f"express_ratio [0, 1] araliginda olmalidir: {self.express_ratio}")
        if self.min_weight < 0.0 or self.min_weight > self.max_weight:
            raise ValueError(
                f"Gecersiz agirlik araligi: min={self.min_weight}, max={self.max_weight}"
            )
        if self.normal_slack_ticks < 0 or self.express_slack_ticks < 0:
            raise ValueError("Teslim suresi (slack) negatif olamaz.")

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, Any] | None,
        default_seed: int = 42,
    ) -> OrderGeneratorConfig:
        if not isinstance(raw, Mapping):
            raw = {}
        sec = (raw.get("order_generator") or {}) if "order_generator" in raw else raw
        if not isinstance(sec, Mapping):
            sec = {}
        return cls(
            seed=int(sec.get("seed", default_seed)),
            profile=sec.get("profile", ArrivalProfile.POISSON),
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

    @classmethod
    def from_yaml(cls, file_path: str | Path) -> OrderGeneratorConfig:
        path = Path(file_path)
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        return cls.from_dict(raw)


class OrderGenerator:
    """Seed tabanli deterministik dinamik siparis ureteci."""

    def __init__(
        self,
        warehouse: WarehouseGraph,
        stations: dict[str, StationState],
        config: OrderGeneratorConfig | None = None,
    ) -> None:
        self.config = config or OrderGeneratorConfig()
        self.rng = np.random.default_rng(self.config.seed)

        # Deterministik secim icin raf ve hazirlama istasyonlari sirali tutulur
        self.rack_nodes: list[Position] = sorted(
            pos for pos, ctype in warehouse.cells.items() if ctype == CellType.RACK
        )
        self.picking_station_ids: list[str] = sorted(
            sid
            for sid, st in stations.items()
            if st.station_type == CellType.PICKING_STATION
        )

        if not self.rack_nodes:
            raise ValueError("Haritada siparis uretilecek raf (RACK) bulunamadi.")
        if not self.picking_station_ids:
            raise ValueError("Haritada hedef hazirlama istasyonu (PICKING_STATION) bulunamadi.")

        self._counter = 0

    def _current_lambda(self, tick: int) -> float:
        if self.config.profile == ArrivalProfile.POISSON:
            return self.config.base_rate

        phase = (tick - 1) % self.config.burst_period
        if phase < self.config.burst_duration:
            return self.config.base_rate * self.config.burst_multiplier
        return self.config.base_rate

    def __call__(self, tick: int) -> list[Order]:
        """Belirtilen tick aninda sisteme giren yeni siparisleri uretir."""
        lam = self._current_lambda(tick)
        num_orders = int(self.rng.poisson(lam))
        orders: list[Order] = []

        for _ in range(num_orders):
            self._counter += 1
            is_express = bool(self.rng.random() < self.config.express_ratio)
            priority = 2 if is_express else 1
            slack = (
                self.config.express_slack_ticks
                if is_express
                else self.config.normal_slack_ticks
            )

            rack_idx = int(self.rng.integers(0, len(self.rack_nodes)))
            station_idx = int(self.rng.integers(0, len(self.picking_station_ids)))
            weight = round(
                float(self.rng.uniform(self.config.min_weight, self.config.max_weight)),
                2,
            )

            orders.append(
                Order(
                    order_id=f"ORD-{self._counter:04d}",
                    arrival_time=tick,
                    due_time=tick + slack,
                    priority=priority,
                    rack_node=self.rack_nodes[rack_idx],
                    target_station_id=self.picking_station_ids[station_idx],
                    weight=weight,
                )
            )
        return orders

    def generate_horizon(self, total_ticks: int) -> list[Order]:
        """Tum simulasyon ufku icin siparis listesini onceden uretir."""
        all_orders: list[Order] = []
        for t in range(1, total_ticks + 1):
            all_orders.extend(self(t))
        return all_orders


def save_orders_to_json(orders: list[Order], file_path: str | Path) -> Path:
    """Siparis listesini assets/datasets/ altina JSON olarak kaydeder."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: list[dict[str, Any]] = [
        {
            "order_id": o.order_id,
            "arrival_time": o.arrival_time,
            "due_time": o.due_time,
            "priority": o.priority,
            "rack_node": [o.rack_node[0], o.rack_node[1]],
            "target_station_id": o.target_station_id,
            "weight": o.weight,
        }
        for o in orders
    ]
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return path


def load_orders_from_json(file_path: str | Path) -> list[Order]:
    """JSON dosyasindan siparis listesini geri yukler."""
    path = Path(file_path)
    with path.open("r", encoding="utf-8") as f:
        raw: list[dict[str, Any]] = json.load(f)

    return [
        Order(
            order_id=item["order_id"],
            arrival_time=int(item["arrival_time"]),
            due_time=int(item["due_time"]),
            priority=int(item["priority"]),
            rack_node=(int(item["rack_node"][0]), int(item["rack_node"][1])),
            target_station_id=str(item["target_station_id"]),
            weight=float(item["weight"]),
            status=OrderStatus.PENDING,
        )
        for item in raw
    ]


class StaticOrderReplay:
    """Kaydedilmis JSON veri setini zaman adimlarina gore taze kopyalarla motora besler."""

    def __init__(self, orders: list[Order]) -> None:
        self._by_tick: dict[int, list[Order]] = {}
        for o in orders:
            clean = replace(
                o,
                status=OrderStatus.PENDING,
                assigned_robot_id=None,
                completion_time=None,
                reassignment_count=0,
            )
            self._by_tick.setdefault(clean.arrival_time, []).append(clean)

    def __call__(self, tick: int) -> list[Order]:
        return [replace(o) for o in self._by_tick.get(tick, [])]


if __name__ == "__main__":
    from src.core.warehouse import load_warehouse_from_yaml

    g, st = load_warehouse_from_yaml("assets/maps/standard_bidirectional.yaml")
    for profile_name, cfg in [
        ("sample_poisson_orders.json", OrderGeneratorConfig(seed=42, profile=ArrivalProfile.POISSON, base_rate=0.25)),
        ("sample_burst_orders.json", OrderGeneratorConfig(seed=42, profile=ArrivalProfile.BURST, base_rate=0.20, burst_multiplier=3.5)),
    ]:
        gen = OrderGenerator(g, st, cfg)
        dataset = gen.generate_horizon(total_ticks=200)
        out = save_orders_to_json(dataset, Path("assets/datasets") / profile_name)
        print(f"OK -> {out} ({len(dataset)} siparis)")