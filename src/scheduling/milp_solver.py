from time import perf_counter

from ortools.sat.python import cp_model

from src.scheduling.schedule_model import SchedulingInstance, SolveResult, Visit, evaluate_schedule


def optimality_gap_pct(heuristic_objective: int, proven_optimum: int) -> float | None:
    if proven_optimum == 0:
        return 0.0 if heuristic_objective == 0 else None
    return 100 * (heuristic_objective - proven_optimum) / proven_optimum


def solve_exact(instance: SchedulingInstance, *, time_limit_seconds: float, seed: int) -> SolveResult:
    began = perf_counter()
    cfg, legs = instance.config, instance.legs
    limit = cfg.horizon_ticks
    model = cp_model.CpModel()
    ids = (None, *instance.jobs)
    occupancy = {sid: [] for sid in instance.stations}
    cost_terms = []
    assignment = {oid: [] for oid in instance.jobs}
    makespan = model.new_int_var(instance.tick, limit, 'makespan')
    routes = {}
    for rid, (position, initial) in instance.robots.items():
        used = {oid: model.new_bool_var(f'{rid}:{oid}') for oid in instance.jobs}
        ends = {None: instance.tick}
        energy = {None: initial}
        service, starts = {}, {}
        arcs = [(0, 0, model.new_bool_var(f'{rid}:empty'))]
        transitions = []
        for j, oid in enumerate(ids[1:], 1):
            job = instance.jobs[oid]
            assignment[oid].append(used[oid])
            arcs.append((j, j, ~used[oid]))
            arcs.append((j, 0, model.new_bool_var(f'{rid}:{oid}:end')))
            service[oid] = model.new_int_var(instance.tick, limit, f'{rid}:{oid}:service')
            starts[oid] = model.new_int_var(instance.tick, limit, f'{rid}:{oid}:departure')
            ends[oid] = model.new_int_var(instance.tick, limit, f'{rid}:{oid}:completion')
            energy[oid] = model.new_int_var(instance.minimum, instance.maximum, f'{rid}:{oid}:soc')
            late = model.new_int_var(0, max(0, limit - job.due), f'{rid}:{oid}:late')
            model.add(starts[oid] >= job.release).only_enforce_if(used[oid])
            model.add(makespan >= ends[oid]).only_enforce_if(used[oid])
            model.add(late >= ends[oid] - job.due).only_enforce_if(used[oid])
            model.add(late == 0).only_enforce_if(~used[oid])
            cost_terms.append(cfg.objective[1] * late)
            occupancy[job.station].append(model.new_optional_interval_var(service[oid], cfg.dropoff_ticks,
                                                       ends[oid], used[oid], f'{rid}:{oid}:prep'))
        for i, previous in enumerate(ids):
            source = position if previous is None else instance.stations[instance.jobs[previous].station][0]
            for j, oid in enumerate(ids[1:], 1):
                if i == j:
                    continue
                job = instance.jobs[oid]
                destination = instance.stations[job.station][0]
                loaded = legs.get((job.rack, destination))
                if loaded is None:
                    continue
                for sid in (None, *instance.chargers):
                    empty = legs.get(((source if sid is None else instance.stations[sid][0]), job.rack))
                    if empty is None:
                        continue
                    label = f'{rid}:{i}:{j}:{sid}'
                    travel = 0 if sid is None else legs.get((source, instance.stations[sid][0]))
                    if travel is None or (sid is not None and instance.charge_per_tick <= 0):
                        continue
                    arc = model.new_bool_var(label)
                    arcs.append((i, j, arc))
                    drain = instance.drain(empty, actions=cfg.pickup_ticks) + instance.drain(loaded, job.weight, cfg.dropoff_ticks)
                    ready, soc, charge = ends[previous], energy[previous], None
                    model.add(soc >= instance.minimum).only_enforce_if(arc)
                    model.add(soc <= instance.maximum).only_enforce_if(arc)
                    if sid is not None:
                        charge_start = model.new_int_var(instance.tick, limit, label + ':start')
                        charge_end = model.new_int_var(instance.tick, limit, label + ':end')
                        duration = model.new_int_var(1, limit - instance.tick, label + ':duration')
                        gained = model.new_int_var(0, instance.maximum, label + ':charged')
                        detour_drain = instance.drain(travel)
                        before = model.new_int_var(instance.minimum, instance.maximum, label + ':arrival-soc')
                        model.add(before == soc - detour_drain).only_enforce_if(arc)
                        model.add(charge_start >= ready + travel).only_enforce_if(arc)
                        model.add_min_equality(gained, [instance.maximum, before + instance.charge_per_tick * duration])
                        occupancy[sid].append(model.new_optional_interval_var(charge_start, duration,
                                                           charge_end, arc, label + ':slot'))
                        charge = (sid, charge_start, charge_end, gained)
                        ready, soc = charge_end, gained
                        cost_terms.append(cfg.objective[2] * detour_drain * arc)
                    model.add(starts[oid] >= ready).only_enforce_if(arc)
                    model.add(service[oid] >= starts[oid] + empty + cfg.pickup_ticks + loaded).only_enforce_if(arc)
                    model.add(energy[oid] == soc - drain).only_enforce_if(arc)
                    cost_terms.append(cfg.objective[2] * drain * arc)
                    transitions.append((previous, oid, arc, charge, empty, loaded))
        model.add_circuit(arcs)
        routes[rid] = starts, ends, service, energy, transitions
    for choices in assignment.values():
        model.add_exactly_one(choices)
    for sid, intervals in occupancy.items():
        if intervals:
            model.add_cumulative(intervals, [1] * len(intervals), instance.stations[sid][1])
    model.minimize(cfg.objective[0] * makespan + sum(cost_terms))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_seconds
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = seed
    status = solver.solve(model)
    name = solver.status_name(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        if status == cp_model.MODEL_INVALID:
            raise ValueError(model.validate())
        return SolveResult(name, None, None, None, perf_counter() - began)
    value = solver.value
    schedule = {}
    for rid, (starts, ends, service, energy, transitions) in routes.items():
        selected = {arc[0]: arc[1:] for arc in transitions if value(arc[2])}
        visits = []
        previous = None
        while previous in selected:
            oid, _, charge, empty, loaded = selected[previous]
            if charge is not None:
                sid, begin, end, soc = charge
                visits.append(Visit(None, sid, value(begin), value(end), value(soc)))
            start = value(starts[oid])
            pickup = start + empty + cfg.pickup_ticks
            visits.append(Visit(oid, instance.jobs[oid].station, start, value(ends[oid]), value(energy[oid]),
                                pickup, pickup + loaded, value(service[oid])))
            previous = oid
        schedule[rid] = tuple(visits)
    metrics = evaluate_schedule(instance, schedule)
    return SolveResult(name, schedule, metrics, solver.best_objective_bound, perf_counter() - began)
