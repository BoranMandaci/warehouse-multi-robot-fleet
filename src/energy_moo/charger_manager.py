from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.core.models import (
    CellType,
    Position,
    RobotState,
    SimulationState,
    StationState,
)


@dataclass
class StationSelection:
    station_id: str
    position: Position
    estimated_wait_ticks: float
    travel_distance: int
    score: float


class ChargerManager:
    """Sarj istasyonlarinin kapasite, rezervasyon ve oncelikli kuyruk yoneticisi."""

    def __init__(self, critical_soc_threshold: float = 15.0) -> None:
        self.critical_soc_threshold = critical_soc_threshold

    def get_charging_stations(self, state: SimulationState) -> list[StationState]:
        return [
            st for st in state.stations.values()
            if st.station_type == CellType.CHARGING_STATION
        ]

    @staticmethod
    def _manhattan(a: Position, b: Position) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def estimate_station_wait_ticks(
        self,
        station: StationState,
        state: SimulationState,
        avg_charge_ticks: float = 12.0,
    ) -> float:
        """Istasyondaki mevcut doluluk, rezervasyon ve kuyruga gore tahmini bekleme suresi."""
        active_count = len(station.active_robots)
        reserved_count = len(station.reservations)
        queued_count = len(station.queue)
        total_load = active_count + reserved_count + queued_count

        if total_load < station.capacity:
            return 0.0

        overflow = total_load - station.capacity + 1
        return (overflow / max(1, station.capacity)) * avg_charge_ticks

    def select_best_station(
        self,
        robot: RobotState,
        state: SimulationState,
        wait_weight: float = 1.5,
    ) -> Optional[StationSelection]:
        """Robot icin mesafe + istasyon kuyruk beklemesini dengeleyen en uygun sarj istasyonunu secer."""
        stations = self.get_charging_stations(state)
        if not stations:
            return None

        best: Optional[StationSelection] = None
        for st in stations:
            # Istasyon hucresi dinamik olarak blokluysa atla
            if st.position in state.blocked_cells:
                continue

            dist = self._manhattan(robot.position, st.position)
            wait = self.estimate_station_wait_ticks(st, state)
            # Kritik bataryali robot icin mesafe daha agirlikli, normalde kuyruk dengesi onemli
            w = 0.8 if robot.battery_soc <= self.critical_soc_threshold else wait_weight
            score = dist + w * wait

            candidate = StationSelection(
                station_id=st.station_id,
                position=st.position,
                estimated_wait_ticks=wait,
                travel_distance=dist,
                score=score,
            )
            if best is None or candidate.score < best.score:
                best = candidate

        return best

    def reserve_station(
        self,
        robot: RobotState,
        station_id: str,
        state: SimulationState,
        eta_ticks: int = 0,
    ) -> bool:
        """Secilen sarj istasyonunda robot icin slot veya oncelikli kuyruk kaydi olusturur."""
        station = state.stations.get(station_id)
        if station is None:
            return False

        # Once diger istasyonlardaki eski rezervasyonlari temizle
        for st in self.get_charging_stations(state):
            if st.station_id != station_id:
                st.reservations.pop(robot.robot_id, None)
                if robot.robot_id in st.queue:
                    st.queue.remove(robot.robot_id)

        station.reservations[robot.robot_id] = state.tick + max(0, eta_ticks)

        if station.is_full and robot.robot_id not in station.active_robots:
            if robot.robot_id not in station.queue:
                if robot.battery_soc <= self.critical_soc_threshold:
                    station.queue.insert(0, robot.robot_id)
                else:
                    station.queue.append(robot.robot_id)
        return True

    def nearest_charger_distance(self, pos: Position, state: SimulationState) -> int:
        """Verilen noktadan en yakin uygun sarj istasyonuna Manhattan mesafesini dondurur."""
        stations = [
            st for st in self.get_charging_stations(state)
            if st.position not in state.blocked_cells
        ]
        if not stations:
            return 0
        return min(self._manhattan(pos, st.position) for st in stations)