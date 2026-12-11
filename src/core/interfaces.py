from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Optional

from src.core.models import (
    DecisionEvent,
    Order,
    Position,
    RobotState,
    SimulationState,
)

# Tip kisaltmalari
Paths = dict[str, list[Position]]   # robot_id -> [(x1, y1), (x2, y2), ...]
Assignments = dict[str, str]        # order_id -> robot_id
ChargingDecisions = dict[str, str]  # robot_id -> charging_station_id


class BasePathPlanner(ABC):
    """Rol 2 (MAPF) tum rota algoritmalarini bu siniftan turetecektir."""

    @abstractmethod
    def plan_paths(
        self,
        state: SimulationState,
        goals: dict[str, Position],
        reservations: Optional[dict[Any, Any]] = None,
    ) -> tuple[Paths, list[DecisionEvent]]:
        """Verilen hedeflere carpisma olmadan rotalar ve karar olaylari uretir."""
        raise NotImplementedError


class BaseTaskAllocator(ABC):
    """Rol 3 (Gorev Dagitimi & MILP) tum atama yontemlerini buradan turetecektir."""

    @abstractmethod
    def allocate(
        self,
        state: SimulationState,
        orders: list[Order],
        cost_fn: Optional[Callable[[RobotState, Order, SimulationState], float]] = None,
    ) -> tuple[Assignments, list[DecisionEvent]]:
        """Bekleyen siparisleri uygun robotlara atar ve karar olaylari dondurur."""
        raise NotImplementedError


class BaseEnergyManager(ABC):
    """Rol 4 (Enerji & MOO) pil fizigi, sarj politikasi ve MOO skorunu buradan turetecektir."""

    @abstractmethod
    def evaluate_energy(
        self,
        robot: RobotState,
        task: Order,
        state: SimulationState,
    ) -> float:
        """Bir robotun ilgili gorevi tamamlamak icin harcayacagi tahmini enerjiyi hesaplar."""
        raise NotImplementedError

    @abstractmethod
    def decide_charging(
        self,
        state: SimulationState,
    ) -> tuple[ChargingDecisions, list[DecisionEvent]]:
        """Hangi robotun hangi sarj istasyonuna gidecegine karar verir."""
        raise NotImplementedError

    @abstractmethod
    def compute_moo_score(self, metrics: dict[str, float]) -> float:
        """Cok amacli optimizasyon (Makespan, Gecikme, Enerji, Adillik) skorunu dondurur."""
        raise NotImplementedError