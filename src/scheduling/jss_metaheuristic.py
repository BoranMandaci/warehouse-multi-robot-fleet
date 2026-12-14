from math import exp
from random import Random
from time import perf_counter

from src.scheduling.schedule_model import SchedulingInstance, SolveResult, Visit, evaluate_schedule


def _slot(calendar, capacity, arrival, duration, horizon):
    for start in sorted({arrival, *(end for _, end in calendar if end > arrival)}):
        end = start + duration
        if end > horizon:
            break
        if all(sum(a <= tick < b for a, b in calendar) < capacity
               for tick in {start, *(a for a, _ in calendar if start < a < end)}):
            return start
    return None


def _decode(instance, queues):
    cfg, legs = instance.config, instance.legs
    calendars = {sid: [] for sid in instance.stations}
    routes = {}
    for rid, queue in queues.items():
        position, soc = instance.robots[rid]
        available = instance.tick
        route = []
        for oid in queue:
            job = instance.jobs[oid]
            target, capacity = instance.stations[job.station]
            loaded = legs.get((job.rack, target))
            if loaded is None:
                return None
            loaded_drain = instance.drain(loaded, job.weight, cfg.dropoff_ticks)
            candidates = []
            sources = [(None, position, available, soc)]
            for sid in instance.chargers:
                charger, slots = instance.stations[sid]
                travel = legs.get((position, charger))
                if travel is None or instance.charge_per_tick <= 0:
                    continue
                after = soc - instance.drain(travel)
                if not instance.minimum <= after < instance.maximum:
                    continue
                duration = (instance.maximum - after + instance.charge_per_tick - 1) // instance.charge_per_tick
                start = _slot(calendars[sid], slots, available + travel, duration, cfg.horizon_ticks)
                if start is not None:
                    charge = Visit(None, sid, start, start + duration, instance.maximum)
                    sources.append((charge, charger, charge.end, charge.energy))
            for charge, source, earliest, charge_soc in sources:
                empty = legs.get((source, job.rack))
                if empty is None or not instance.minimum <= charge_soc <= instance.maximum:
                    continue
                end_soc = charge_soc - instance.drain(empty, actions=cfg.pickup_ticks) - loaded_drain
                if end_soc < instance.minimum:
                    continue
                depart = max(earliest, job.release)
                pickup_end = depart + empty + cfg.pickup_ticks
                arrival = pickup_end + loaded
                service = _slot(calendars[job.station], capacity, arrival, cfg.dropoff_ticks, cfg.horizon_ticks)
                if service is not None:
                    visit = Visit(oid, job.station, depart, service + cfg.dropoff_ticks,
                                  end_soc, pickup_end, arrival, service)
                    candidates.append((charge, visit))
            if not candidates:
                return None
            charge, visit = min(candidates, key=lambda pair: (pair[1].end, pair[0] is not None))
            if charge is not None:
                route.append(charge)
                calendars[charge.station].append((charge.start, charge.end))
            route.append(visit)
            calendars[visit.station].append((visit.service_start, visit.end))
            available, position, soc = visit.end, target, visit.energy
        routes[rid] = tuple(route)
    return routes


def solve_jss(instance: SchedulingInstance, *, seed: int, iterations: int,
              initial_temperature: float, cooling: float) -> SolveResult:
    start = perf_counter()
    if iterations < 0 or initial_temperature <= 0 or not 0 < cooling <= 1:
        raise ValueError('Invalid annealing parameters')
    rng = Random(seed)
    queues = {rid: [] for rid in instance.robots}
    for oid in sorted(instance.jobs, key=lambda oid: (instance.jobs[oid].release, instance.jobs[oid].due, oid)):
        best = None
        for rid, route in queues.items():
            for index in range(len(route) + 1):
                route.insert(index, oid)
                candidate = _decode(instance, queues)
                route.pop(index)
                if candidate is not None:
                    completion = max(v.end for visits in candidate.values() for v in visits)
                    key = (completion, rid, index)
                    if best is None or key < best:
                        best = key
        if best is None:
            return SolveResult('UNKNOWN', None, None, None, perf_counter() - start)
        _, rid, index = best
        queues[rid].insert(index, oid)
    current_schedule = _decode(instance, queues)
    current = evaluate_schedule(instance, current_schedule)
    best_schedule, best_metrics = current_schedule, current
    temperature = initial_temperature
    robots = tuple(queues)
    for _ in range(iterations if instance.jobs else 0):
        source = rng.choice([rid for rid in robots if queues[rid]])
        target = rng.choice(robots)
        proposal = {rid: list(route) for rid, route in queues.items()}
        a, b = proposal[source], proposal[target]
        i = rng.randrange(len(a))
        if b and rng.randrange(2):
            j = rng.randrange(len(b))
            a[i], b[j] = b[j], a[i]
        else:
            order = a.pop(i)
            b.insert(rng.randrange(len(b) + 1), order)
        schedule = _decode(instance, proposal)
        if schedule is not None:
            metrics = evaluate_schedule(instance, schedule)
            delta = metrics.objective - current.objective
            if delta <= 0 or (temperature > 0 and rng.random() < exp(-delta / temperature)):
                queues, current = proposal, metrics
                if metrics.objective < best_metrics.objective:
                    best_schedule, best_metrics = schedule, metrics
        temperature *= cooling
    return SolveResult('FEASIBLE', best_schedule, best_metrics, None, perf_counter() - start)
