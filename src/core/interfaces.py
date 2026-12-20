from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Optional

from src.core.models import (
    DecisionEvent,
    Order,
    Position,
    RobotState,
    SimulationState,
)

Paths = dict[str, list[Position]]   # robot_id -> [(x1, y1), (x2, y2), ...]
Assignments = dict[str, str]        # order_id -> robot_id
ChargingDecisions = dict[str, str]  # robot_id -> charging_station_id


@dataclass(frozen=True)
class AssignmentTravelEstimate:
    """Separate planner scoring units from elapsed simulation ticks."""

    routing_cost: float
    elapsed_ticks: float


@dataclass(frozen=True)
class EnergyQuote:
    """Rol 3 (gorev dagitimi) <-> Rol 4 (enerji) arasi paylasilan sozlesme tipi.

    Rol 4 enerji yoneticileri bu degeri uretir, Rol 3 tahsis stratejileri
    (ör. `CoupledAllocator`) tuketir; iki katman da yalnizca bu ortak tipi
    Rol 1 uzerinden bilir, birbirlerinin somut moduellerini import etmez.
    """

    task_soc: float
    charger_wait_ticks: float
    can_accept: bool


class BasePathPlanner(ABC):
    """Rol 2 (MAPF) tum rota algoritmalarini bu siniftan turetecektir."""

    @abstractmethod
    def plan_paths(
        self,
        state: SimulationState,
        goals: dict[str, Position],
        reservations: Optional[dict[Any, Any]] = None,
    ) -> tuple[Paths, list[DecisionEvent]]:
        """Verilen hedeflere carpisma olmadan rotalar ve karar olaylari uretir.

        Sozlesme notu: `goals` yalnizca aktif/mesgul robotlarin hedeflerini icerir.
        `IDLE` robotlar (`rid not in goals`, `status == RobotStatus.IDLE`) `state.robots`
        icinde mevcuttur ve istasyon hucrelerini, tek girisli istasyon kapi hucrelerini
        veya aktif robotlarin gecis koridorlarini tikadiklarinda planlayici tarafindan
        kenara cekilmelidir (yield).
        """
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

    def compute_step_drain(
        self,
        robot: RobotState,
        moved: bool,
        turned: bool,
        did_action: bool,
        default_drain: float,
    ) -> float:
        """Rol 4 yuk bagimli enerji fizigini bu metodu ezerek motora baglayabilir."""
        return default_drain

    def compute_charge_delta(
        self,
        robot: RobotState,
        default_rate: float,
    ) -> float:
        """Rol 4 CC-CV sarj egrisini bu metodu ezerek motora baglayabilir."""
        return default_rate