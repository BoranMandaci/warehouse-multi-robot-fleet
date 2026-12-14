from dataclasses import dataclass
from math import ceil, floor, isfinite
from types import MappingProxyType
from typing import Mapping

from src.core.models import CellType, OrderStatus, Position, RobotStatus, SimulationState, Order
from src.energy_moo.battery_model import BatteryModel, BatteryPhysicsConfig
from src.scheduling.assignment_costs import AssignmentCosts


@dataclass(frozen=True)
class ScheduleConfig:
    horizon_ticks: int
    energy_units_per_soc: int
    min_soc: float
    max_soc: float
    pickup_ticks: int
    dropoff_ticks: int
    charge_rate: float
    objective: tuple[int, int, int]
    battery: BatteryPhysicsConfig | None = None


@dataclass(frozen=True)
class Job:
    rack: Position
    station: str
    release: int
    due: int
    weight: float


@dataclass(frozen=True)
class SchedulingInstance:
    tick: int
    config: ScheduleConfig
    robots: Mapping[str, tuple[Position, int]]
    jobs: Mapping[str, Job]
    stations: Mapping[str, tuple[Position, int]]
    chargers: tuple[str, ...]
    legs: Mapping[tuple[Position, Position], int]
    battery: BatteryModel

    @property
    def minimum(self):
        return ceil(self.config.min_soc * self.config.energy_units_per_soc)

    @property
    def maximum(self):
        return floor(self.config.max_soc * self.config.energy_units_per_soc)

    @property
    def charge_per_tick(self):
        return floor(self.config.charge_rate * self.config.energy_units_per_soc)

    def drain(self, ticks, weight=0.0, actions=0):
        return ceil(self.battery.estimate_travel_drain(ticks, weight, actions=actions)
                    * self.config.energy_units_per_soc)


@dataclass(frozen=True)
class Visit:
    order_id: str | None
    station: str
    start: int
    end: int
    energy: int
    pickup_end: int | None = None
    arrival: int | None = None
    service_start: int | None = None


Schedule = dict[str, tuple[Visit, ...]]


@dataclass(frozen=True)
class ScheduleMetrics:
    makespan: int
    total_tardiness: int
    energy: int
    objective: int


@dataclass(frozen=True)
class SolveResult:
    status: str
    schedule: Schedule | None
    metrics: ScheduleMetrics | None
    lower_bound: float | None
    runtime_seconds: float


def build_instance(state: SimulationState, orders: list[Order], config: ScheduleConfig) -> SchedulingInstance:
    if (config.horizon_ticks <= state.tick or config.energy_units_per_soc < 1
            or not 0 <= config.min_soc < config.max_soc <= 100
            or min(config.pickup_ticks, config.dropoff_ticks) < 1 or config.charge_rate <= 0
            or len(config.objective) != 3 or min(config.objective) < 0):
        raise ValueError('Invalid scheduling configuration')
    if any(r.status != RobotStatus.IDLE or r.active_order_id is not None or r.is_degraded
           or r.target_charging_station_id is not None for r in state.robots.values()):
        raise ValueError('Benchmark requires healthy idle robots')
    if any(s.active_robots or s.queue or s.reservations for s in state.stations.values()):
        raise ValueError('Benchmark requires unreserved stations')
    if any(o.status != OrderStatus.PENDING or o.target_station_id not in state.stations
           or state.stations[o.target_station_id].station_type != CellType.PICKING_STATION for o in orders):
        raise ValueError('Benchmark requires pending orders with valid preparation stations')
    jobs = {o.order_id: Job(o.rack_node, o.target_station_id, o.arrival_time, o.due_time, o.weight)
            for o in sorted(orders, key=lambda o: o.order_id)}
    if len(jobs) != len(orders):
        raise ValueError('Duplicate order IDs')
    robots = {rid: (r.position, floor(r.battery_soc * config.energy_units_per_soc))
              for rid, r in sorted(state.robots.items())}
    stations = {sid: (s.position, s.capacity) for sid, s in sorted(state.stations.items())}
    positions = {p for p, _ in (*robots.values(), *stations.values())} | {j.rack for j in jobs.values()}
    costs = AssignmentCosts(state, None)
    legs = {(a, b): ceil(distance) for a in positions for b in positions
            if isfinite(distance := costs.distance(a, b))}
    return SchedulingInstance(state.tick, config, MappingProxyType(robots), MappingProxyType(jobs),
                              MappingProxyType(stations), tuple(sid for sid in stations
                              if state.stations[sid].station_type == CellType.CHARGING_STATION),
                              MappingProxyType(legs), BatteryModel(config.battery))


def evaluate_schedule(instance: SchedulingInstance, schedule: Schedule) -> ScheduleMetrics:
    if set(schedule) - instance.robots.keys():
        raise ValueError('Unknown robot')
    cfg, legs = instance.config, instance.legs
    seen = set()
    makespan, tardiness, energy = instance.tick, 0, 0
    calendars = {sid: [] for sid in instance.stations}
    for rid, route in schedule.items():
        position, soc = instance.robots[rid]
        available, charged = instance.tick, False
        for visit in route:
            destination = instance.stations[visit.station][0]
            if not instance.minimum <= soc <= instance.maximum or not available <= visit.start < visit.end <= cfg.horizon_ticks:
                raise ValueError('Invalid visit timing or starting SoC')
            if visit.order_id is None:
                travel = legs.get((position, destination))
                if (charged or visit.station not in instance.chargers or travel is None
                        or visit.start < available + travel):
                    raise ValueError('Invalid charging detour')
                drain = instance.drain(travel)
                if soc - drain < instance.minimum or instance.charge_per_tick <= 0:
                    raise ValueError('Charger is not reachable with available SoC')
                soc = min(instance.maximum, soc - drain + instance.charge_per_tick * (visit.end - visit.start))
                calendars[visit.station].append((visit.start, visit.end))
                charged = True
            else:
                job = instance.jobs[visit.order_id]
                empty, loaded = legs.get((position, job.rack)), legs.get((job.rack, destination))
                if (visit.order_id in seen or job.station != visit.station or empty is None or loaded is None
                        or visit.start < job.release or visit.pickup_end != visit.start + empty + cfg.pickup_ticks
                        or visit.arrival != visit.pickup_end + loaded or visit.service_start is None
                        or visit.service_start < visit.arrival or visit.end != visit.service_start + cfg.dropoff_ticks):
                    raise ValueError('Invalid job visit')
                drain = (instance.drain(empty, actions=cfg.pickup_ticks)
                         + instance.drain(loaded, job.weight, cfg.dropoff_ticks))
                soc -= drain
                seen.add(visit.order_id)
                makespan = max(makespan, visit.end)
                tardiness += max(0, visit.end - job.due)
                calendars[visit.station].append((visit.service_start, visit.end))
                charged = False
            if soc != visit.energy or not instance.minimum <= soc <= instance.maximum:
                raise ValueError('Invalid visit energy')
            energy += drain
            available, position = visit.end, destination
        if charged:
            raise ValueError('Trailing charge without an order')
    if seen != instance.jobs.keys():
        raise ValueError('Schedule must serve each order exactly once')
    for sid, intervals in calendars.items():
        active = 0
        for _, delta in sorted(event for start, end in intervals for event in ((start, 1), (end, -1))):
            active += delta
            if active > instance.stations[sid][1]:
                raise ValueError('Station capacity exceeded')
    weighted = sum(w * v for w, v in zip(cfg.objective, (makespan, tardiness, energy)))
    return ScheduleMetrics(makespan, tardiness, energy, weighted)
