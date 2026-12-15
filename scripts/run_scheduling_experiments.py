"""Paired Role 3 experiments; no cross-objective optimality comparisons."""
from copy import deepcopy
from dataclasses import replace
import argparse
import csv
from hashlib import sha256
from itertools import product
import json
from math import ceil
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import yaml

from src.core import build_simulation_from_yaml
from src.core.models import CellType, Order, OrderStatus
from src.energy_moo.battery_model import BatteryPhysicsConfig
from src.energy_moo.charging_policies import WarehouseEnergyManager
from src.mapf import build_path_planner
from src.scheduling.jss_metaheuristic import solve_jss
from src.scheduling.milp_solver import optimality_gap_pct, solve_exact
from src.scheduling.schedule_model import ScheduleConfig, build_instance


FIELDS = ('suite', 'seed', 'scenario_hash', 'robots', 'orders', 'method', 'architecture', 'status',
          'planner', 'deadlock_recovery', 'energy_policy', 'horizon_ticks', 'solver_limit_seconds',
          'objective', 'objective_units', 'lower_bound', 'optimality_gap_pct', 'runtime_seconds',
          'completed_orders', 'makespan', 'total_tardiness', 'total_energy_wh', 'allocation_latency_ms',
          'path_latency_ms', 'reassigned_orders', 'fault_fraction', 'fault_tick', 'fault_robot_ids',
          'recovery_ticks', 'recovery_status')


def _build(config, *, live=False):
    strategies = dict(path_planner=build_path_planner(config),
                      energy_manager=WarehouseEnergyManager(config)) if live else {}
    with TemporaryDirectory() as directory:
        path = Path(directory) / 'scenario.yaml'
        path.write_text(yaml.safe_dump(config), encoding='utf-8')
        return build_simulation_from_yaml(path, **strategies)[0]


def _orders(state, n, seed, options):
    rng = Random(seed)
    racks = sorted(p for p, cell in state.warehouse.cells.items() if cell == CellType.RACK)
    stations = sorted(s.station_id for s in state.stations.values() if s.station_type == CellType.PICKING_STATION)
    for i in range(n):
        tick = 1 + i * options['release_interval']
        yield Order(f'O{i:04d}', tick, tick + options['deadline_slack'], 1,
                    rng.choice(racks), rng.choice(stations), options['payload_kg'])


def _offline(config, state, orders, seed):
    settings, engine = config['scheduling'], config['engine']
    s = dict(settings['schedule'])
    weights = s.pop('objective')
    sc = ScheduleConfig(**s, pickup_ticks=engine['pickup_duration_ticks'], dropoff_ticks=engine['dropoff_duration_ticks'],
                        charge_rate=engine['charge_rate_per_tick'], objective=tuple(weights[k] for k in ('makespan', 'tardiness', 'energy')),
                        battery=BatteryPhysicsConfig.from_dict(engine))
    instance = build_instance(state, orders, sc)
    exact = solve_exact(instance, seed=seed, **settings['exact'])
    annealing = solve_jss(instance, seed=seed, **settings['jss'])
    for method, result in [('annealing', annealing), ('cp-sat', exact)]:
        metrics = result.metrics
        yield dict(method=method, architecture='static_schedule', status=result.status,
                   runtime_seconds=result.runtime_seconds, lower_bound=result.lower_bound,
                   solver_limit_seconds=settings['exact']['time_limit_seconds'] if method == 'cp-sat' else None,
                   objective=metrics.objective if metrics else None, objective_units='weighted_ticks_and_scaled_soc',
                   makespan=metrics.makespan if metrics else None, total_tardiness=metrics.total_tardiness if metrics else None,
                   optimality_gap_pct=optimality_gap_pct(metrics.objective, exact.metrics.objective)
                   if metrics is not None and exact.status == 'OPTIMAL' else None)


def _online(engine, orders, config, fault_tick=None, recovery_window=None):
    arrivals = {}
    for order in orders:
        arrivals.setdefault(order.arrival_time, []).append(replace(order))
    engine.order_generator = lambda tick: arrivals.get(tick, [])
    engine.run(config['scenario']['horizon_ticks'])
    kpis = engine.build_kpi_summary()
    latency = kpis['latency_ms']
    row = dict(method=config['scheduling']['allocator'], architecture=config['scheduling']['mode'],
               planner=config['mapf']['planner'], deadlock_recovery=config['mapf']['enable_deadlock_recovery'],
               energy_policy=engine.energy_manager.policy_cfg.policy.value, horizon_ticks=config['scenario']['horizon_ticks'],
               status='COMPLETED_RUN', completed_orders=kpis['completed_orders'], makespan=kpis['makespan'],
               total_tardiness=kpis['total_tardiness'], total_energy_wh=kpis['total_energy_wh'],
               reassigned_orders=kpis['reassigned_orders'], allocation_latency_ms=latency['allocation']['p95_ms'],
               path_latency_ms=latency['path_planning']['p95_ms'])
    if fault_tick is not None:
        end = engine.state.tick
        counts = [0] * (end + 1)
        for order in engine.state.orders.values():
            if order.status == OrderStatus.COMPLETED:
                counts[order.completion_time] += 1
        baseline = sum(counts[max(0, fault_tick - recovery_window):fault_tick])
        recovered = next((tick for tick in range(fault_tick + recovery_window, end + 1)
                          if 10 * sum(counts[tick - recovery_window + 1:tick + 1]) >= 9 * baseline), None) if baseline else None
        row.update(recovery_ticks=recovered - fault_tick if recovered is not None else None,
                   recovery_status='recovered' if recovered is not None else ('censored' if baseline else 'zero_baseline'))
    return row


def run(config_path, suite):
    options = yaml.safe_load(Path(config_path).read_text(encoding='utf-8'))
    matrix = options[suite]
    template = yaml.safe_load(Path(options['simulation']).read_text(encoding='utf-8'))
    scenario = template['scenario']
    scenario['map_path'] = matrix.get('map_path', scenario['map_path'])
    scenario['horizon_ticks'] = matrix.get('horizon_ticks', scenario['horizon_ticks'])
    map_path = Path(scenario['map_path']).resolve()
    map_digest = sha256(map_path.read_bytes()).hexdigest()
    if 'planner' in matrix:
        template['mapf'] = yaml.safe_load(Path(options['mapf']).read_text(encoding='utf-8'))['mapf']
        template['mapf'].update(planner=matrix['planner'],
                                enable_deadlock_recovery=matrix['deadlock_recovery'])
        if 'deadlock' in matrix:
            template['mapf'].setdefault('deadlock', {}).update(matrix['deadlock'])
    if suite in ('D2', 'D3', 'D6'):
        mapf = template.setdefault('mapf', {})
        mapf['planner'] = str(mapf.get('planner', 'prioritized_st_astar')).strip().lower()
        mapf['enable_deadlock_recovery'] = bool(mapf.get('enable_deadlock_recovery', False))
    if 'exact_time_limit_seconds' in matrix:
        template['scheduling']['exact']['time_limit_seconds'] = matrix['exact_time_limit_seconds']
    for count, seed in product(matrix['robots'], matrix.get('seeds', options['seeds'])):
        options_orders = matrix.get('orders') or [matrix['orders_per_robot'] * count]
        config = deepcopy(template)
        config['scenario'].update(num_robots=count, seed=seed)
        effective = deepcopy(config)
        if suite == 'D6':
            effective.pop('faults', None)
            effective['engine'].pop('enable_fault_preemption', None)
        config['scenario']['map_path'] = str(map_path)
        base = _build(config)
        for n in options_orders:
            orders = list(_orders(base.state, n, seed, options | matrix))
            workload = [(o.order_id, o.arrival_time, o.due_time, o.priority, o.rack_node,
                         o.target_station_id, o.weight) for o in orders]
            case = [effective, map_digest, workload]
            fingerprint = sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()
            common = dict(suite=suite, seed=seed, robots=count, orders=n, scenario_hash=fingerprint)
            if suite in ('D2', 'D3', 'D6') and orders and orders[-1].arrival_time > scenario['horizon_ticks']:
                raise ValueError(f'{suite} horizon does not include all {n} order arrivals')
            if suite in ('smoke', 'D3', 'D4'):
                for row in _offline(config, base.state, orders, seed):
                    yield common | row
            if suite == 'D2':
                for allocator in ('hungarian', 'cbba'):
                    config['scheduling']['allocator'] = allocator
                    yield common | _online(_build(config, live=True), orders, config)
            elif suite == 'D3':
                for mode in ('decoupled', 'coupled'):
                    config['scheduling']['mode'] = mode
                    yield common | _online(_build(config, live=True), orders, config)
                config['scheduling']['mode'] = 'decoupled'
            elif suite == 'D6':
                for fraction in matrix['fault_fractions']:
                    fault_tick = matrix['fault_tick']
                    ids = sorted(Random(seed).sample(sorted(base.state.robots), ceil(fraction * count)))
                    config['faults'] = [dict(trigger_tick=fault_tick, fault_type='breakdown', target_robot_id=rid) for rid in ids]
                    for handover in (False, True):
                        config['engine']['enable_fault_preemption'] = handover
                        row = _online(_build(config, live=True), orders, config, fault_tick, matrix['recovery_window'])
                        row.update(architecture='handover' if handover else 'static',
                                   fault_fraction=len(ids) / count, fault_tick=fault_tick, fault_robot_ids=';'.join(ids),
                                   scenario_hash=sha256(json.dumps([*case, config['faults'], matrix['recovery_window']],
                                                                  sort_keys=True).encode()).hexdigest())
                        yield common | row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--suite', required=True, choices=('smoke', 'D2', 'D3', 'D4', 'D6'))
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        writer.writerows(run(args.config, args.suite))


if __name__ == '__main__':
    main()
