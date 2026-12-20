from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from pathlib import Path
from typing import Any, Mapping, Optional
import yaml

from src.core.interfaces import BaseEnergyManager, ChargingDecisions
from src.core.models import (
    DecisionEvent,
    EventCategory,
    Order,
    OrderStatus,
    Position,
    RobotState,
    RobotStatus,
    SimulationState,
)
from src.energy_moo.battery_model import BatteryModel, BatteryPhysicsConfig
from src.energy_moo.charger_manager import ChargerManager
from src.energy_moo.moo_optimizer import MOOOptimizer, MOOWeights


class ChargingPolicyType(str, Enum):
    REACTIVE = "reactive"           # 1. Baz: %20 altina dusunce %100 tam sarj
    PROACTIVE = "proactive"         # 2. Guvenli: Gorev + en yakin sarj enerjisi yetmiyorsa erken sarj
    OPPORTUNISTIC = "opportunistic" # 3. Firsatci & Kismi: Sakin anlarda bos slotta %80 CC sinirina sarj


@dataclass
class ChargingPolicyConfig:
    policy: ChargingPolicyType = ChargingPolicyType.PROACTIVE
    reactive_low_soc: float = 20.0
    critical_soc: float = 15.0
    safety_margin_soc: float = 8.0
    opportunistic_trigger_soc: float = 65.0
    opportunistic_target_soc: float = 80.0
    full_target_soc: float = 100.0
    pickup_ticks: int = 1
    dropoff_ticks: int = 1

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]] = None) -> "ChargingPolicyConfig":
        if not cfg:
            return cls()
        engine_cfg = cfg.get("engine", {})
        energy_cfg = cfg.get("energy", cfg)
        policy_str = str(energy_cfg.get("charging_policy", "proactive")).lower()
        try:
            policy = ChargingPolicyType(policy_str)
        except ValueError:
            policy = ChargingPolicyType.PROACTIVE

        return cls(
            policy=policy,
            reactive_low_soc=float(energy_cfg.get("reactive_low_soc", 20.0)),
            critical_soc=float(energy_cfg.get("critical_soc", 15.0)),
            safety_margin_soc=float(energy_cfg.get("safety_margin_soc", 8.0)),
            opportunistic_trigger_soc=float(energy_cfg.get("opportunistic_trigger_soc", 65.0)),
            opportunistic_target_soc=float(energy_cfg.get("opportunistic_target_soc", 80.0)),
            full_target_soc=float(energy_cfg.get("full_target_soc", 100.0)),
            pickup_ticks=int(engine_cfg.get("pickup_duration_ticks", 1)),
            dropoff_ticks=int(engine_cfg.get("dropoff_duration_ticks", 1)),
        )


class WarehouseEnergyManager(BaseEnergyManager):
    """Rol 4 ana karar yoneticisi: Enerji tahmini, 3 seviyeli sarj politikasi ve MOO skoru."""

    def __init__(self, config: Optional[Mapping[str, Any]] = None) -> None:
        self.physics_cfg = BatteryPhysicsConfig.from_dict(config)
        self.policy_cfg = ChargingPolicyConfig.from_dict(config)
        self.battery = BatteryModel(self.physics_cfg)
        self.chargers = ChargerManager(critical_soc_threshold=self.policy_cfg.critical_soc)
        self.moo = MOOOptimizer(MOOWeights.from_dict(config))
        self._dist_cache_key: Optional[tuple[Any, ...]] = None
        self._dist_cache: dict[Position, dict[Position, float]] = {}

    @classmethod
    def from_yaml(cls, file_path: str | Path) -> "WarehouseEnergyManager":
        """YAML yapilandirma dosyasindan (default_sim.yaml vb.) WarehouseEnergyManager olusturur."""
        path = Path(file_path)
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        if not isinstance(raw, Mapping):
            raw = {}
        return cls(raw)

    @staticmethod
    def _manhattan(a: Position, b: Position) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _cached_distance(self, state: SimulationState, start: Position, goal: Position) -> float:
        """Tick bazli yonlu en kisa mesafe onbellegini kullanarak hedef mesafesini dondurur."""
        if not state.is_cell_traversable(goal):
            return math.inf
        adj = state.warehouse.adjacency
        if not adj:
            return float(self._manhattan(start, goal))
        edge_count = sum(len(nbs) for nbs in adj.values())
        edge_weight_sum = round(sum(float(w) for nbs in adj.values() for w in nbs.values()), 6)
        blocked_key = frozenset(state.blocked_cells)
        cache_key = (id(state.warehouse), state.tick, blocked_key, len(adj), edge_count, edge_weight_sum)
        if self._dist_cache_key != cache_key:
            self._dist_cache_key = cache_key
            self._dist_cache.clear()
        if start not in self._dist_cache:
            self._dist_cache[start] = self.chargers._directed_distances(start, state)
        return self._dist_cache[start].get(goal, math.inf)

    def evaluate_energy(
        self,
        robot: RobotState,
        task: Order,
        state: SimulationState,
    ) -> float:
        """Robotun Mevcut Konum -> Raf -> Hazirlama Istasyonu tahmini % SoC tuketimini hesaplar."""
        station = state.stations.get(task.target_station_id)
        dropoff_pos = station.position if station is not None else task.rack_node

        empty_dist = self._cached_distance(state, robot.position, task.rack_node)
        loaded_dist = self._cached_distance(state, task.rack_node, dropoff_pos)
        if not math.isfinite(empty_dist) or not math.isfinite(loaded_dist):
            return math.inf

        d_to_rack = int(math.ceil(empty_dist))
        d_to_station = int(math.ceil(loaded_dist))

        # Izgara donuslerini yaklasik mesafenin %25'i olarak tahmin et
        est_turns_1 = max(1, d_to_rack // 4) if state.enable_turn_penalty and d_to_rack > 0 else 0
        est_turns_2 = max(1, d_to_station // 4) if state.enable_turn_penalty and d_to_station > 0 else 0

        leg1 = self.battery.estimate_travel_drain(
            distance_steps=d_to_rack,
            load_weight=0.0,
            estimated_turns=est_turns_1,
            actions=self.policy_cfg.pickup_ticks,
        )
        leg2 = self.battery.estimate_travel_drain(
            distance_steps=d_to_station,
            load_weight=task.weight,
            estimated_turns=est_turns_2,
            actions=self.policy_cfg.dropoff_ticks,
        )
        return leg1 + leg2

    def estimate_roundtrip_with_charger(
        self,
        robot: RobotState,
        task: Order,
        state: SimulationState,
    ) -> float:
        """Proaktif politika icin: Gorev enerjisi + teslimat istasyonundan en yakin sarja gidis enerjisi."""
        task_drain = self.evaluate_energy(robot, task, state)
        if not math.isfinite(task_drain):
            return math.inf
        station = state.stations.get(task.target_station_id)
        end_pos = station.position if station is not None else task.rack_node
        d_to_charger = self.chargers.nearest_charger_distance(end_pos, state)
        if not math.isfinite(d_to_charger):
            return math.inf
        charger_leg = self.battery.estimate_travel_drain(distance_steps=d_to_charger, load_weight=0.0)
        return task_drain + charger_leg + self.policy_cfg.safety_margin_soc

    def can_accept_task(
        self,
        robot: RobotState,
        task: Order,
        state: SimulationState,
    ) -> bool:
        """Rol 3 atama katmaninin cagirabilecegi enerji yeterlilik kontrolu."""
        if robot.status == RobotStatus.BROKEN:
            return False
        if self.policy_cfg.policy == ChargingPolicyType.REACTIVE:
            return robot.battery_soc > self.policy_cfg.reactive_low_soc
        required = self.estimate_roundtrip_with_charger(robot, task, state)
        return robot.battery_soc >= required

    def quote_assignment(self, state: SimulationState, robot: RobotState, order: Order, travel_ticks: float):
        from math import ceil, inf, isfinite

        from src.core.graph import directed_distance, shortest_distances
        from src.core.interfaces import EnergyQuote

        station = state.stations[order.target_station_id]
        empty = directed_distance(state, robot.position, order.rack_node)
        loaded = directed_distance(state, order.rack_node, station.position)
        from src.scheduling.architecture_modes import EnergyQuote

        station = state.stations.get(order.target_station_id)
        if station is None:
            return EnergyQuote(0.0, 0.0, False)
        empty = self._cached_distance(state, robot.position, order.rack_node)
        loaded = self._cached_distance(state, order.rack_node, station.position)
        if not isfinite(empty + loaded + travel_ticks):
            return EnergyQuote(0.0, 0.0, False)
        task_soc = (
            self.battery.estimate_travel_drain(ceil(empty), 0.0, actions=self.policy_cfg.pickup_ticks)
            + self.battery.estimate_travel_drain(ceil(loaded), order.weight, actions=self.policy_cfg.dropoff_ticks)
            + max(0.0, travel_ticks - empty - loaded) * self.physics_cfg.idle_battery_drain
        )
        candidates = []
        distances_from_station = shortest_distances(state, station.position)
        for charger in self.chargers.get_charging_stations(state):
            distance = distances_from_station.get(charger.position, inf)
            if charger.position in state.blocked_cells:
                continue
            distance = self._cached_distance(state, station.position, charger.position)
            if not isfinite(distance):
                continue
            wait = self.chargers.estimate_station_wait_ticks(charger, state)
            reserve = (self.battery.estimate_travel_drain(ceil(distance), 0.0)
                       + self.policy_cfg.safety_margin_soc)
            if robot.battery_soc >= task_soc + reserve:
                candidates.append((distance + wait, charger.station_id, wait))
        if self.policy_cfg.policy == ChargingPolicyType.REACTIVE:
            can_accept = robot.battery_soc > max(task_soc, self.policy_cfg.reactive_low_soc)
        else:
            can_accept = bool(candidates)
        return EnergyQuote(task_soc, min(candidates)[2] if candidates else 0.0, can_accept)

    def decide_charging(
        self,
        state: SimulationState,
    ) -> tuple[ChargingDecisions, list[DecisionEvent]]:
        """Secili sarj politikasina gore sarja gidecek robotlari ve hedeflerini belirler."""
        decisions: ChargingDecisions = {}
        events: list[DecisionEvent] = []
        cfg = self.policy_cfg

        # Bekleyen atanmamis ve gelis zamani gelmis siparis sayisi (firsatci sarj icin yogunluk gostergesi)
        pending_orders = sum(
            1
            for o in state.orders.values()
            if o.status == OrderStatus.PENDING
            and o.assigned_robot_id is None
            and o.arrival_time <= state.tick
        )
        free_charger_slots = sum(
            max(0, st.capacity - len(set(st.active_robots) | set(st.reservations)))
            for st in self.chargers.get_charging_stations(state)
            if st.position not in state.blocked_cells
        )

        mandatory_opp_floor = max(cfg.critical_soc, cfg.reactive_low_soc + cfg.safety_margin_soc)
        surplus_idle_robots = sum(
            1
            for r in state.robots.values()
            if r.status == RobotStatus.IDLE
            and not r.is_degraded
            and r.active_order_id is None
            and r.target_charging_station_id is None
            and r.battery_soc > mandatory_opp_floor
        )

        # Kritik bataryali robotlara oncelik vermek icin bataryaya gore sirala
        sorted_robots = sorted(state.robots.values(), key=lambda r: r.battery_soc)

        for robot in sorted_robots:
            if robot.status == RobotStatus.BROKEN:
                continue

            # Zaten sarja gidiyor veya sarjdaysa mevcut hedefi koru
            if robot.status in (RobotStatus.MOVING_TO_CHARGE, RobotStatus.CHARGING):
                if robot.target_charging_station_id:
                    decisions[robot.robot_id] = robot.target_charging_station_id
                continue

            # Aktif siparisi olan robota mudahale etme (motor aktif gorevde sarj kabul etmez;
            # aksi halde hayalet istasyon rezervasyonu ve sahte sarj olayi uretilir)
            has_active_task = (
                robot.active_order_id is not None
                or robot.status in (RobotStatus.MOVING_TO_PICKUP, RobotStatus.CARRYING)
            )
            if has_active_task:
                    continue

            should_charge = False
            target_soc = cfg.full_target_soc
            reason = ""

            if robot.battery_soc <= cfg.critical_soc:
                should_charge = True
                target_soc = cfg.full_target_soc
                reason = f"Kritik batarya seviyesi (%{robot.battery_soc:.1f} <= %{cfg.critical_soc:.1f}), acil sarj."

            elif cfg.policy == ChargingPolicyType.REACTIVE:
                if robot.battery_soc <= cfg.reactive_low_soc:
                    should_charge = True
                    target_soc = cfg.full_target_soc
                    reason = f"Reaktif tam sarj esigi asildi (%{robot.battery_soc:.1f} <= %{cfg.reactive_low_soc:.1f})."

            elif cfg.policy == ChargingPolicyType.PROACTIVE:
                d_charger = self.chargers.nearest_charger_distance(robot.position, state)
                min_safe = self.battery.estimate_travel_drain(d_charger) + cfg.safety_margin_soc
                # Bosta iken minimum gorev + sarj rezervi altindaysa proaktif sarja al
                proactive_floor = max(cfg.reactive_low_soc + cfg.safety_margin_soc, min_safe + 10.0)
                if robot.battery_soc <= proactive_floor:
                    should_charge = True
                    target_soc = cfg.full_target_soc
                    reason = (
                        f"Proaktif guvenli sarj: mevcut SoC (%{robot.battery_soc:.1f}) "
                        f"gorev+sarj guvenlik tabaninin (%{proactive_floor:.1f}) altinda."
                    )

            elif cfg.policy == ChargingPolicyType.OPPORTUNISTIC:
                # 1) Standart guvenlik tabani altindaysa tam/guvenli sarj
                if robot.battery_soc <= cfg.reactive_low_soc + cfg.safety_margin_soc:
                    should_charge = True
                    target_soc = cfg.opportunistic_target_soc
                    reason = f"Dusuk batarya (%{robot.battery_soc:.1f}), hizli CC esigine (%{target_soc:.0f}) sarj."
                # 2) Bosta, bekleyen siparislere yetecek fazladan saglikli robot ve bos sarj slotu varsa %80 hizli bolgeye kadar firsatci sarj
                elif (
                    robot.status == RobotStatus.IDLE
                    and robot.battery_soc < cfg.opportunistic_trigger_soc
                    and free_charger_slots > 0
                    and (
                        pending_orders == 0
                        if robot.is_degraded
                        else surplus_idle_robots > pending_orders
                    )
                ):
                    should_charge = True
                    target_soc = cfg.opportunistic_target_soc
                    reason = (
                        f"Firsatci kismi sarj: bos istasyon mevcutken SoC %{robot.battery_soc:.1f} -> "
                        f"%{target_soc:.0f} CC hizli sarj bolgesine tamamlaniyor."
                    )

            if not should_charge:
                continue

            selection = self.chargers.select_best_station(robot, state)
            if selection is None:
                continue

            self.chargers.reserve_station(
                robot=robot,
                station_id=selection.station_id,
                state=state,
                eta_ticks=selection.travel_distance,
            )
            robot.charging_target_soc = target_soc
            robot.target_charging_station_id = selection.station_id
            decisions[robot.robot_id] = selection.station_id

            if free_charger_slots > 0:
                free_charger_slots -= 1
            if (
                cfg.policy == ChargingPolicyType.OPPORTUNISTIC
                and not robot.is_degraded
                and robot.battery_soc > mandatory_opp_floor
                and surplus_idle_robots > 0
            ):
                surplus_idle_robots -= 1

            events.append(
                DecisionEvent(
                    tick=state.tick,
                    category=EventCategory.CHARGING,
                    actors=[robot.robot_id, selection.station_id],
                    reason=f"{robot.robot_id} -> {selection.station_id} (hedef %{target_soc:.0f}): {reason}",
                    cost_delta=selection.score,
                    metadata={
                        "policy": cfg.policy.value,
                        "battery_soc": round(robot.battery_soc, 2),
                        "target_soc": target_soc,
                        "estimated_wait_ticks": round(selection.estimated_wait_ticks, 2),
                    },
                )
            )

        return decisions, events

    def compute_moo_score(self, metrics: dict[str, float]) -> float:
        """4 KPI hedefini (Makespan, Gecikme, Birim Enerji, Jain Adillik) birlestiren skoru dondurur."""
        return self.moo.compute_weighted_score(metrics)

    def compute_step_drain(
        self,
        robot: RobotState,
        moved: bool,
        turned: bool,
        did_action: bool,
        default_drain: float,
    ) -> float:
        return self.battery.compute_step_drain(robot, moved, turned, did_action, default_drain)

    def compute_charge_delta(
        self,
        robot: RobotState,
        default_rate: float,
    ) -> float:
        return self.battery.compute_charge_delta(robot, default_rate)