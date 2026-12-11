from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

Position = tuple[int, int]  # (x, y) koordinati


class CellType(str, Enum):
    AISLE = "aisle"                      # Standart koridor
    RACK = "rack"                        # Raf / urun alma noktasi
    PASSING_BAY = "passing_bay"          # Dar koridor gecis cebi
    PICKING_STATION = "picking_station"  # Siparis hazirlama istasyonu
    CHARGING_STATION = "charging_station"# Sarj istasyonu
    OBSTACLE = "obstacle"                # Duvar / gecilemez alan


class Direction(int, Enum):
    NORTH = 0
    EAST = 1
    SOUTH = 2
    WEST = 3


class RobotStatus(str, Enum):
    IDLE = "idle"
    MOVING_TO_PICKUP = "moving_to_pickup"
    CARRYING = "carrying"
    CHARGING = "charging"
    WAITING = "waiting"
    DEADLOCKED = "deadlocked"
    BROKEN = "broken"


class OrderStatus(str, Enum):
    PENDING = "pending"
    ASSIGNED = "assigned"
    PICKED_UP = "picked_up"
    COMPLETED = "completed"


class EventCategory(str, Enum):
    ALLOCATION = "allocation"
    ROUTING = "routing"
    YIELDING = "yielding"
    DEADLOCK = "deadlock"
    CHARGING = "charging"
    FAULT_HANDOVER = "fault_handover"
    SYSTEM = "system"


@dataclass
class WarehouseGraph:
    """Yonlu graf tabanli depo haritasi."""
    name: str
    width: int
    height: int
    cells: dict[Position, CellType] = field(default_factory=dict)
    # Yonlu kenarlar: u -> {v: gecis_maliyeti}
    adjacency: dict[Position, dict[Position, float]] = field(default_factory=dict)
    cell_capacities: dict[Position, int] = field(default_factory=dict)

    def get_neighbors(self, pos: Position) -> list[Position]:
        """Bir hucreden yon kurallarina uygun gidilebilecek komsulari dondurur."""
        return list(self.adjacency.get(pos, {}).keys())

    def edge_cost(self, u: Position, v: Position) -> float:
        return self.adjacency.get(u, {}).get(v, float("inf"))

    def is_valid_move(self, u: Position, v: Position) -> bool:
        """Bekleme (u == v) veya tanimli yonlu kenar uzerinden hareket gecerli mi?"""
        return u == v or v in self.adjacency.get(u, {})


@dataclass
class RobotState:
    robot_id: str
    position: Position
    orientation: Direction = Direction.NORTH
    status: RobotStatus = RobotStatus.IDLE
    active_order_id: Optional[str] = None
    battery_soc: float = 100.0  # 0.0 - 100.0 yuzde
    path: list[Position] = field(default_factory=list)
    load_weight: float = 0.0    # kg cinsinden tasinan yuk
    # Ariza / yavaslama ve telemetri alanlari
    is_degraded: bool = False
    speed_divisor: int = 1      # Normalde 1, yavaslamada 2 veya 3 tickte bir hareket
    wait_ticks: int = 0
    total_energy_consumed: float = 0.0
    completed_orders: int = 0


@dataclass
class Order:
    order_id: str
    arrival_time: int           # r_i
    due_time: int               # d_i
    priority: int               # 1: normal, 2: ekspres
    rack_node: Position
    target_station_id: str
    weight: float               # m_i
    assigned_robot_id: Optional[str] = None
    completion_time: Optional[int] = None  # C_i
    status: OrderStatus = OrderStatus.PENDING


@dataclass
class StationState:
    station_id: str
    station_type: CellType      # PICKING_STATION veya CHARGING_STATION
    position: Position
    capacity: int = 1
    active_robots: list[str] = field(default_factory=list)
    reservations: dict[str, int] = field(default_factory=dict)  # robot_id -> tahmini varis tick
    queue: list[str] = field(default_factory=list)

    @property
    def is_full(self) -> bool:
        return len(self.active_robots) >= self.capacity


@dataclass
class DecisionEvent:
    """Canli arayuz ve raporlama icin aciklanabilir karar kaydi."""
    tick: int
    category: EventCategory
    actors: list[str]
    reason: str
    cost_delta: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SimulationState:
    """Simulasyonun herhangi bir t anindaki tam fotografidir."""
    tick: int
    warehouse: WarehouseGraph
    robots: dict[str, RobotState] = field(default_factory=dict)
    orders: dict[str, Order] = field(default_factory=dict)
    stations: dict[str, StationState] = field(default_factory=dict)
    blocked_cells: set[Position] = field(default_factory=set)