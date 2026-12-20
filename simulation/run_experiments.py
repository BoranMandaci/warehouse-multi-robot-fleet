"""Rol 5: Arayuzsuz paralel benchmark kosucusu (D1-D6) ve SQLite veri kayitcisi.

Kullanim:
    python -m simulation.run_experiments
    python -m simulation.run_experiments --suites D1 D5 D6 --workers 4
    python -m simulation.run_experiments --fast --db results/experiments_smoke.db
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
import math
import os
from pathlib import Path
from random import Random
import sqlite3
import sys
import time
from typing import Any
import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from simulation.factory import build_integrated_simulation, deep_merge, load_yaml_config
from src.core.models import CellType, Order, OrderStatus
from src.energy_moo.battery_model import BatteryPhysicsConfig
from src.scheduling.jss_metaheuristic import solve_jss
from src.scheduling.milp_solver import optimality_gap_pct, solve_exact
from src.scheduling.schedule_model import ScheduleConfig, build_instance

DEFAULT_EXPERIMENTS_YAML = ROOT_DIR / "simulation" / "configs" / "experiments.yaml"


def init_db(db_path: Path) -> None:
    """SQLite deney veritabaninda 4 zorunlu tabloyu olusturur."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                suite TEXT NOT NULL,
                label TEXT NOT NULL,
                seed INTEGER NOT NULL,
                map_name TEXT,
                num_robots INTEGER,
                order_rate REAL,
                planner TEXT,
                allocator TEXT,
                scheduling_mode TEXT,
                charging_policy TEXT,
                deadlock_recovery INTEGER,
                extra_json TEXT,
                status TEXT,
                wall_time_s REAL,
                completed_orders INTEGER,
                total_orders INTEGER,
                makespan INTEGER,
                throughput_per_1000 REAL,
                total_tardiness REAL,
                mean_tardiness REAL,
                uncompleted_tardiness REAL,
                wait_ratio REAL,
                total_distance INTEGER,
                total_energy_wh REAL,
                energy_per_order_wh REAL,
                jain_fairness_index REAL,
                deadlock_count INTEGER,
                battery_depletion_count INTEGER,
                reassigned_orders INTEGER,
                latency_p50_ms REAL,
                latency_p95_ms REAL,
                latency_max_ms REAL,
                alloc_latency_p95_ms REAL,
                path_latency_p95_ms REAL,
                optimality_gap_pct REAL,
                recovery_ticks INTEGER,
                fault_fraction REAL,
                timeout_flag INTEGER,
                moo_score REAL
            );

            CREATE TABLE IF NOT EXISTS metrics_timeseries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                tick INTEGER NOT NULL,
                completed_orders INTEGER,
                active_orders INTEGER,
                throughput_per_1000 REAL,
                wait_ratio REAL,
                avg_battery_soc REAL,
                planning_time_ms REAL,
                FOREIGN KEY(run_id) REFERENCES runs(run_id)
            );

            CREATE TABLE IF NOT EXISTS orders_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                order_id TEXT NOT NULL,
                arrival_time INTEGER,
                due_time INTEGER,
                priority INTEGER,
                weight REAL,
                assigned_robot_id TEXT,
                completion_time INTEGER,
                status TEXT,
                tardiness INTEGER,
                reassignment_count INTEGER,
                FOREIGN KEY(run_id) REFERENCES runs(run_id)
            );

            CREATE TABLE IF NOT EXISTS decision_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                tick INTEGER NOT NULL,
                category TEXT,
                actors TEXT,
                reason TEXT,
                cost_delta REAL,
                FOREIGN KEY(run_id) REFERENCES runs(run_id)
            );

            CREATE INDEX IF NOT EXISTS idx_runs_suite ON runs(suite);
            CREATE INDEX IF NOT EXISTS idx_ts_run ON metrics_timeseries(run_id);
            CREATE INDEX IF NOT EXISTS idx_orders_run ON orders_log(run_id);
            CREATE INDEX IF NOT EXISTS idx_events_run ON decision_events(run_id);
            """
        )


def _compute_recovery_ticks(
    orders: dict[str, Order],
    end_tick: int,
    fault_tick: int,
    window: int,
) -> int | None:
    counts = [0] * (end_tick + 1)
    for o in orders.values():
        if o.status == OrderStatus.COMPLETED and o.completion_time is not None and o.completion_time <= end_tick:
            counts[o.completion_time] += 1
    baseline = sum(counts[max(0, fault_tick - window) : fault_tick])
    if baseline <= 0:
        return None
    for t in range(fault_tick + window, end_tick + 1):
        post = sum(counts[t - window + 1 : t + 1])
        if 10 * post >= 9 * baseline:
            return t - fault_tick
    return None


def _execute_simulation_job(job: dict[str, Any]) -> dict[str, Any]:
    """Tek bir simulasyon deneyini izole surecte (process) calistirir."""
    run_id = job["run_id"]
    base_cfg_path = job["base_config"]
    overrides = job["overrides"]
    stride = int(job.get("timeseries_stride", 10))
    max_events = int(job.get("record_events_max_per_run", 300))

    t0 = time.perf_counter()
    engine, scen_cfg, merged = build_integrated_simulation(base_cfg_path, overrides=overrides)

    # D6: handover devre disi birakilmak istenirse
    if job.get("disable_handover", False):
        engine.handover_policy = None

    # D6: Dinamik olarak ilk k robotu ve bir koridor hucresini ariza takvimine ekle
    fault_tick = job.get("fault_tick")
    fault_fraction = job.get("fault_fraction")
    fault_duration = job.get("fault_duration_ticks", 60)
    if fault_tick is not None and fault_fraction is not None:
        robot_ids = sorted(engine.state.robots.keys())
        k_broken = max(1, math.ceil(len(robot_ids) * float(fault_fraction)))
        from src.core.faults import FaultType, ScheduledFault

        sched_faults = [
            ScheduledFault(
                trigger_tick=int(fault_tick),
                fault_type=FaultType.BREAKDOWN,
                target_robot_id=rid,
                duration_ticks=int(fault_duration),
                reason=f"D6 senaryo arizasi ({int(fault_fraction*100)}%)",
            )
            for rid in robot_ids[:k_broken]
        ]
        # Bir adet gecilebilir koridor hucresini gecici kapat (bos bir hucre sec)
        occupied = {r.position for r in engine.state.robots.values()}
        aisle_candidates = [
            pos
            for pos, ctype in sorted(engine.state.warehouse.cells.items())
            if ctype == CellType.AISLE and pos not in occupied
        ]
        if aisle_candidates:
            mid_cell = aisle_candidates[len(aisle_candidates) // 2]
            sched_faults.append(
                ScheduledFault(
                    trigger_tick=int(fault_tick),
                    fault_type=FaultType.AISLE_BLOCKED,
                    target_cells=[mid_cell],
                    duration_ticks=int(fault_duration),
                    reason="D6 gecici koridor kapanmasi",
                )
            )
        engine.fault_injector._scheduled.extend(sched_faults)

    timeseries: list[tuple[Any, ...]] = []
    for _ in range(scen_cfg.horizon_ticks):
        summary = engine.step()
        if summary.tick % stride == 0 or summary.tick == scen_cfg.horizon_ticks:
            kpis_now = engine.build_kpi_summary()
            avg_soc = (
                sum(r.battery_soc for r in engine.state.robots.values())
                / max(1, len(engine.state.robots))
            )
            timeseries.append(
                (
                    run_id,
                    summary.tick,
                    summary.completed_orders,
                    summary.active_orders,
                    float(kpis_now["throughput_per_1000"]),
                    float(kpis_now["wait_ratio"]),
                    round(avg_soc, 3),
                    round(summary.planning_time_ns / 1e6, 4),
                )
            )

    wall_time = time.perf_counter() - t0
    kpis = engine.build_kpi_summary()
    lat = kpis["latency_ms"]
    moo_score = float(engine.energy_manager.compute_moo_score(kpis))

    # Timeout bayragi: herhangi bir planlama adimi limitine ulastiysa veya p95 > 350ms
    timeout_flag = 1 if lat["path_planning"]["max_ms"] >= 350.0 else 0

    recovery_ticks = None
    if fault_tick is not None:
        recovery_ticks = _compute_recovery_ticks(
            engine.state.orders,
            engine.state.tick,
            int(fault_tick),
            int(job.get("recovery_window_ticks", 20)),
        )

    orders_rows = [
        (
            run_id,
            o.order_id,
            o.arrival_time,
            o.due_time,
            o.priority,
            o.weight,
            o.assigned_robot_id,
            o.completion_time,
            o.status.value,
            max(0, (o.completion_time or engine.state.tick) - o.due_time),
            o.reassignment_count,
        )
        for o in engine.state.orders.values()
    ]

    events_rows = [
        (
            run_id,
            ev.tick,
            ev.category.value,
            ",".join(ev.actors),
            ev.reason,
            float(ev.cost_delta),
        )
        for ev in engine.event_log[:max_events]
    ]

    run_row = (
        run_id,
        job["suite"],
        job["label"],
        int(scen_cfg.seed),
        engine.state.warehouse.name,
        int(scen_cfg.num_robots),
        float(merged.get("order_generator", {}).get("base_rate", 0.0)),
        str(merged.get("mapf", {}).get("planner", "")),
        str(merged.get("scheduling", {}).get("allocator", "")),
        str(merged.get("scheduling", {}).get("mode", "")),
        str(merged.get("energy", {}).get("charging_policy", "")),
        int(bool(merged.get("mapf", {}).get("enable_deadlock_recovery", False))),
        json.dumps(job.get("extra", {}), ensure_ascii=False),
        "COMPLETED",
        round(wall_time, 4),
        int(kpis["completed_orders"]),
        int(kpis["total_orders"]),
        int(kpis["makespan"]),
        float(kpis["throughput_per_1000"]),
        float(kpis["total_tardiness"]),
        float(kpis["mean_tardiness"]),
        float(kpis["uncompleted_tardiness"]),
        float(kpis["wait_ratio"]),
        int(kpis["total_distance"]),
        float(kpis["total_energy_wh"]),
        float(kpis["energy_per_order_wh"]),
        float(kpis["jain_fairness_index"]),
        int(kpis["deadlock_count"]),
        int(kpis["battery_depletion_count"]),
        int(kpis["reassigned_orders"]),
        float(lat["p50_ms"]),
        float(lat["p95_ms"]),
        float(lat["max_ms"]),
        float(lat["allocation"]["p95_ms"]),
        float(lat["path_planning"]["p95_ms"]),
        None,
        recovery_ticks,
        float(fault_fraction) if fault_fraction is not None else None,
        timeout_flag,
        round(moo_score, 6),
    )

    return {
        "runs": [run_row],
        "timeseries": timeseries,
        "orders": orders_rows,
        "events": events_rows,
    }


def _execute_d4_job(job: dict[str, Any]) -> dict[str, Any]:
    """D4 (Optimalite & MILP Siniri): Exact CP-SAT vs SA vs Online Hungarian+ECBS."""
    base_cfg_path = job["base_config"]
    seed = int(job["seed"])
    num_robots = int(job["num_robots"])
    num_orders = int(job["num_orders"])
    overrides = {
        "scenario": {
            "map_path": job["map_path"],
            "num_robots": num_robots,
            "seed": seed,
            "horizon_ticks": int(job["online_horizon_ticks"]),
        },
        "mapf": {"planner": "ecbs", "enable_deadlock_recovery": True},
        "scheduling": {"allocator": "hungarian", "mode": "decoupled"},
    }
    engine, _, merged = build_integrated_simulation(base_cfg_path, overrides=overrides)

    # Deterministik sabit siparis listesi uret
    rng = Random(seed)
    racks = sorted(p for p, c in engine.state.warehouse.cells.items() if c == CellType.RACK)
    stations = sorted(
        s.station_id
        for s in engine.state.stations.values()
        if s.station_type == CellType.PICKING_STATION
    )
    orders = [
        Order(
            order_id=f"O{i:04d}",
            arrival_time=1 + i * int(job["release_interval"]),
            due_time=1 + i * int(job["release_interval"]) + int(job["deadline_slack"]),
            priority=2 if i % 4 == 0 else 1,
            rack_node=rng.choice(racks),
            target_station_id=rng.choice(stations),
            weight=float(job["payload_kg"]),
        )
        for i in range(num_orders)
    ]

    # 1) Offline CP-SAT & Simulated Annealing
    s_cfg = dict(merged["scheduling"]["schedule"])
    weights = s_cfg.pop("objective")
    eng_cfg = merged["engine"]
    sc = ScheduleConfig(
        **s_cfg,
        pickup_ticks=eng_cfg["pickup_duration_ticks"],
        dropoff_ticks=eng_cfg["dropoff_duration_ticks"],
        charge_rate=eng_cfg["charge_rate_per_tick"],
        objective=(weights["makespan"], weights["tardiness"], weights["energy"]),
        battery=BatteryPhysicsConfig.from_dict(eng_cfg),
    )
    instance = build_instance(engine.state, orders, sc)

    exact = solve_exact(
        instance,
        seed=seed,
        time_limit_seconds=float(job["exact_time_limit_seconds"]),
    )
    jss_cfg = dict(merged["scheduling"]["jss"])
    jss_cfg["iterations"] = int(job["jss_iterations"])
    sa = solve_jss(
        instance,
        seed=seed,
        **jss_cfg,
    )
    exact_obj = exact.metrics.objective if exact.metrics is not None else None

    run_rows: list[tuple[Any, ...]] = []
    for method, res in [("exact_cp_sat", exact), ("jss_sa", sa)]:
        m = res.metrics
        gap = (
            optimality_gap_pct(m.objective, exact_obj)
            if (m is not None and exact_obj is not None and exact.status == "OPTIMAL")
            else None
        )
        timeout_flag = 1 if res.status not in ("OPTIMAL", "FEASIBLE", "COMPLETED") else 0
        run_rows.append(
            (
                f"{job['run_id']}__{method}",
                "D4",
                method,
                seed,
                engine.state.warehouse.name,
                num_robots,
                float(num_orders),
                "static_schedule",
                method,
                "offline",
                "proactive",
                0,
                json.dumps(
                    {
                        "num_orders": num_orders,
                        "objective": m.objective if m else None,
                        "lower_bound": res.lower_bound,
                    }
                ),
                res.status,
                round(float(res.runtime_seconds), 4),
                num_orders if m else 0,
                num_orders,
                int(m.makespan) if m else None,
                None,
                float(m.total_tardiness) if m else None,
                (float(m.total_tardiness) / num_orders) if m else None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                round(float(gap), 4) if gap is not None else None,
                None,
                None,
                timeout_flag,
                None,
            )
        )

    # 2) Online Hungarian + ECBS (ayri model oldugu icin offline CP-SAT ile cross-objective gap hesaplanmaz)
    arrivals: dict[int, list[Order]] = {}
    for o in orders:
        arrivals.setdefault(o.arrival_time, []).append(replace(o))
    engine.order_generator = lambda tick: arrivals.get(tick, [])
    t0 = time.perf_counter()
    engine.run(int(job["online_horizon_ticks"]))
    wall_online = time.perf_counter() - t0
    kpis = engine.build_kpi_summary()
    lat = kpis["latency_ms"]
    run_rows.append(
        (
            f"{job['run_id']}__hungarian_ecbs",
            "D4",
            "hungarian_ecbs",
            seed,
            engine.state.warehouse.name,
            num_robots,
            float(num_orders),
            "ecbs",
            "hungarian",
            "decoupled",
            "proactive",
            1,
            json.dumps({"num_orders": num_orders}),
            "COMPLETED",
            round(wall_online, 4),
            int(kpis["completed_orders"]),
            int(kpis["total_orders"]),
            int(kpis["makespan"]),
            float(kpis["throughput_per_1000"]),
            float(kpis["total_tardiness"]),
            float(kpis["mean_tardiness"]),
            float(kpis["uncompleted_tardiness"]),
            float(kpis["wait_ratio"]),
            int(kpis["total_distance"]),
            float(kpis["total_energy_wh"]),
            float(kpis["energy_per_order_wh"]),
            float(kpis["jain_fairness_index"]),
            int(kpis["deadlock_count"]),
            int(kpis["battery_depletion_count"]),
            int(kpis["reassigned_orders"]),
            float(lat["p50_ms"]),
            float(lat["p95_ms"]),
            float(lat["max_ms"]),
            float(lat["allocation"]["p95_ms"]),
            float(lat["path_planning"]["p95_ms"]),
            None,
            None,
            None,
            0,
            float(engine.energy_manager.compute_moo_score(kpis)),
        )
    )
    return {"runs": run_rows, "timeseries": [], "orders": [], "events": []}


def _run_job_dispatch(job: dict[str, Any]) -> dict[str, Any]:
    if job.get("kind") == "d4":
        return _execute_d4_job(job)
    return _execute_simulation_job(job)


def build_jobs(
    exp_cfg: dict[str, Any],
    selected_suites: list[str] | None = None,
    seeds_limit: int | None = None,
    fast_mode: bool = False,
) -> list[dict[str, Any]]:
    base_config = str(exp_cfg.get("base_config", "simulation/configs/default_sim.yaml"))
    seeds = list(exp_cfg.get("seeds", [11, 23, 41, 59, 83]))
    if fast_mode:
        seeds = seeds[:1]
    elif seeds_limit is not None:
        seeds = seeds[:seeds_limit]

    stride = int(exp_cfg.get("timeseries_stride", 10))
    max_events = int(exp_cfg.get("record_events_max_per_run", 300))
    suites_cfg = exp_cfg.get("suites", {})
    suites_to_run = selected_suites or list(suites_cfg.keys())

    jobs: list[dict[str, Any]] = []

    # D1: En Kisa Yol Yanilgisi
    if "D1" in suites_to_run and "D1" in suites_cfg:
        s = suites_cfg["D1"]
        maps = s["maps"][:2] if fast_mode else s["maps"]
        rates = s["order_rates"][:1] if fast_mode else s["order_rates"]
        horizon = 40 if fast_mode else int(s["horizon_ticks"])
        for mp in maps:
            map_stem = Path(mp).stem
            for rate in rates:
                for pl in s["planners"]:
                    for seed in seeds:
                        label = f"{map_stem}__r{rate}__{pl['name']}"
                        jobs.append(
                            {
                                "kind": "sim",
                                "run_id": f"D1__{label}__s{seed}",
                                "suite": "D1",
                                "label": pl["name"],
                                "base_config": base_config,
                                "timeseries_stride": stride,
                                "record_events_max_per_run": max_events,
                                "extra": {"map_stem": map_stem, "order_rate": rate},
                                "overrides": {
                                    "scenario": {
                                        "map_path": mp,
                                        "num_robots": int(s["num_robots"]),
                                        "seed": seed,
                                        "horizon_ticks": horizon,
                                    },
                                    "order_generator": {"seed": seed, "base_rate": float(rate)},
                                    "mapf": {
                                        "planner": pl["name"],
                                        "enable_deadlock_recovery": bool(pl["enable_deadlock_recovery"]),
                                    },
                                    "scheduling": {
                                        "allocator": s["allocator"],
                                        "mode": s["scheduling_mode"],
                                    },
                                    "energy": {"charging_policy": s["charging_policy"]},
                                },
                            }
                        )

    # D2: Olceklenebilirlik & Darbogaz
    if "D2" in suites_to_run and "D2" in suites_cfg:
        s = suites_cfg["D2"]
        counts = [5, 10] if fast_mode else list(s["robot_counts"])
        horizon = 25 if fast_mode else int(s["horizon_ticks"])
        for n_rob in counts:
            rate = round(float(s["order_rate_per_robot"]) * n_rob, 3)
            for method in s["mapf_methods"]:
                if n_rob > int(method.get("max_robots", 100)):
                    continue
                for seed in seeds:
                    mapf_ov = deep_merge(
                        {"planner": method["planner"], "enable_deadlock_recovery": False},
                        method.get("mapf_overrides"),
                    )
                    jobs.append(
                        {
                            "kind": "sim",
                            "run_id": f"D2__{method['label']}__n{n_rob}__s{seed}",
                            "suite": "D2",
                            "label": method["label"],
                            "base_config": base_config,
                            "timeseries_stride": stride,
                            "record_events_max_per_run": max_events,
                            "extra": {"comparison": "mapf_scalability"},
                            "overrides": {
                                "scenario": {
                                    "map_path": s["map_path"],
                                    "num_robots": n_rob,
                                    "seed": seed,
                                    "horizon_ticks": horizon,
                                },
                                "order_generator": {"seed": seed, "base_rate": rate},
                                "mapf": mapf_ov,
                                "scheduling": {"allocator": "hungarian", "mode": "decoupled"},
                                "energy": {"charging_policy": s["charging_policy"]},
                            },
                        }
                    )
            for alloc_m in s.get("allocator_methods", []):
                for seed in seeds:
                    jobs.append(
                        {
                            "kind": "sim",
                            "run_id": f"D2__{alloc_m['label']}__n{n_rob}__s{seed}",
                            "suite": "D2",
                            "label": alloc_m["label"],
                            "base_config": base_config,
                            "timeseries_stride": stride,
                            "record_events_max_per_run": max_events,
                            "extra": {"comparison": "allocator_scalability"},
                            "overrides": {
                                "scenario": {
                                    "map_path": s["map_path"],
                                    "num_robots": n_rob,
                                    "seed": seed,
                                    "horizon_ticks": horizon,
                                },
                                "order_generator": {"seed": seed, "base_rate": rate},
                                "mapf": {"planner": alloc_m["planner"], "enable_deadlock_recovery": False},
                                "scheduling": {"allocator": alloc_m["allocator"], "mode": "decoupled"},
                                "energy": {"charging_policy": s["charging_policy"]},
                            },
                        }
                    )

    # D3: Butunlesik vs Hiyerarsik
    if "D3" in suites_to_run and "D3" in suites_cfg:
        s = suites_cfg["D3"]
        counts = [5] if fast_mode else list(s["robot_counts"])
        horizon = 40 if fast_mode else int(s["horizon_ticks"])
        for n_rob in counts:
            rate = round(float(s["order_rate_per_robot"]) * n_rob, 3)
            for arch in s["architectures"]:
                for seed in seeds:
                    jobs.append(
                        {
                            "kind": "sim",
                            "run_id": f"D3__{arch['label']}__n{n_rob}__s{seed}",
                            "suite": "D3",
                            "label": arch["label"],
                            "base_config": base_config,
                            "timeseries_stride": stride,
                            "record_events_max_per_run": max_events,
                            "extra": {"architecture": arch["scheduling_mode"]},
                            "overrides": {
                                "scenario": {
                                    "map_path": s["map_path"],
                                    "num_robots": n_rob,
                                    "seed": seed,
                                    "horizon_ticks": horizon,
                                },
                                "order_generator": {"seed": seed, "base_rate": rate},
                                "mapf": {
                                    "planner": arch["planner"],
                                    "enable_deadlock_recovery": bool(arch["enable_deadlock_recovery"]),
                                },
                                "scheduling": {
                                    "allocator": arch["allocator"],
                                    "mode": arch["scheduling_mode"],
                                },
                                "energy": {"charging_policy": s["charging_policy"]},
                            },
                        }
                    )

    # D4: Optimalite & MILP Siniri
    if "D4" in suites_to_run and "D4" in suites_cfg:
        s = suites_cfg["D4"]
        cases = s["cases"][:1] if fast_mode else s["cases"]
        for c in cases:
            for seed in seeds:
                jobs.append(
                    {
                        "kind": "d4",
                        "run_id": f"D4__r{c['num_robots']}_o{c['num_orders']}__s{seed}",
                        "suite": "D4",
                        "base_config": base_config,
                        "map_path": s["map_path"],
                        "num_robots": int(c["num_robots"]),
                        "num_orders": int(c["num_orders"]),
                        "seed": seed,
                        "release_interval": int(s["release_interval"]),
                        "deadline_slack": int(s["deadline_slack"]),
                        "payload_kg": float(s["payload_kg"]),
                        "exact_time_limit_seconds": 2.0 if fast_mode else float(s["exact_time_limit_seconds"]),
                        "jss_iterations": 100 if fast_mode else int(s["jss_iterations"]),
                        "online_horizon_ticks": 60 if fast_mode else int(s["online_horizon_ticks"]),
                    }
                )

    # D5: Enerji & MOO
    if "D5" in suites_to_run and "D5" in suites_cfg:
        s = suites_cfg["D5"]
        horizon = 60 if fast_mode else int(s["horizon_ticks"])
        for policy in s["charging_policies"]:
            for seed in seeds:
                jobs.append(
                    {
                        "kind": "sim",
                        "run_id": f"D5__{policy}__s{seed}",
                        "suite": "D5",
                        "label": policy,
                        "base_config": base_config,
                        "timeseries_stride": stride,
                        "record_events_max_per_run": max_events,
                        "extra": {"charging_policy": policy},
                        "overrides": {
                            "scenario": {
                                "map_path": s["map_path"],
                                "num_robots": int(s["num_robots"]),
                                "seed": seed,
                                "horizon_ticks": horizon,
                                "initial_battery_soc": float(s["initial_battery_soc"]),
                            },
                            "order_generator": {
                                "seed": seed,
                                "profile": s["order_profile"],
                                "base_rate": float(s["order_base_rate"]),
                            },
                            "mapf": {
                                "planner": s["planner"],
                                "enable_deadlock_recovery": bool(s["enable_deadlock_recovery"]),
                            },
                            "scheduling": {"allocator": s["allocator"], "mode": "decoupled"},
                            "energy": {"charging_policy": policy},
                        },
                    }
                )

    # D6: Ariza & Gecikme Dayanikliligi
    if "D6" in suites_to_run and "D6" in suites_cfg:
        s = suites_cfg["D6"]
        fracs = s["fault_fractions"][:1] if fast_mode else s["fault_fractions"]
        horizon = 90 if fast_mode else int(s["horizon_ticks"])
        ftick = 30 if fast_mode else int(s["fault_tick"])
        for frac in fracs:
            for mode in s["modes"]:
                for seed in seeds:
                    jobs.append(
                        {
                            "kind": "sim",
                            "run_id": f"D6__{mode['label']}__f{int(frac*100)}__s{seed}",
                            "suite": "D6",
                            "label": mode["label"],
                            "base_config": base_config,
                            "timeseries_stride": stride,
                            "record_events_max_per_run": max_events,
                            "fault_tick": ftick,
                            "fault_fraction": float(frac),
                            "fault_duration_ticks": int(s["fault_duration_ticks"]),
                            "recovery_window_ticks": int(s["recovery_window_ticks"]),
                            "disable_handover": not bool(mode["use_handover"]),
                            "extra": {"fault_fraction": frac, "resilience_mode": mode["label"]},
                            "overrides": {
                                "scenario": {
                                    "map_path": s["map_path"],
                                    "num_robots": int(s["num_robots"]),
                                    "seed": seed,
                                    "horizon_ticks": horizon,
                                },
                                "engine": {
                                    "enable_fault_preemption": bool(mode["enable_fault_preemption"]),
                                },
                                "order_generator": {
                                    "seed": seed,
                                    "base_rate": float(s["order_base_rate"]),
                                },
                                "mapf": {
                                    "planner": s["planner"],
                                    "enable_deadlock_recovery": bool(mode["enable_deadlock_recovery"]),
                                },
                                "scheduling": {"allocator": s["allocator"], "mode": "decoupled"},
                                "energy": {"charging_policy": s["charging_policy"]},
                            },
                        }
                    )

    return jobs


def save_results_to_db(db_path: Path, batch: dict[str, Any]) -> None:
    with sqlite3.connect(db_path) as conn:
        run_ids = [r[0] for r in batch["runs"]]
        if run_ids:
            # Yeniden kosumda eski alt tablo kayitlarini temizle (R5-6)
            for rid in run_ids:
                conn.execute("DELETE FROM metrics_timeseries WHERE run_id = ?", (rid,))
                conn.execute("DELETE FROM orders_log WHERE run_id = ?", (rid,))
                conn.execute("DELETE FROM decision_events WHERE run_id = ?", (rid,))
            conn.executemany(
                """
                INSERT OR REPLACE INTO runs VALUES (
                    ?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?
                )
                """,
                batch["runs"],
            )
        if batch["timeseries"]:
            conn.executemany(
                """
                INSERT INTO metrics_timeseries (
                    run_id, tick, completed_orders, active_orders,
                    throughput_per_1000, wait_ratio, avg_battery_soc, planning_time_ms
                ) VALUES (?,?,?,?,?,?,?,?)
                """,
                batch["timeseries"],
            )
        if batch["orders"]:
            conn.executemany(
                """
                INSERT INTO orders_log (
                    run_id, order_id, arrival_time, due_time, priority, weight,
                    assigned_robot_id, completion_time, status, tardiness, reassignment_count
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?)
                """,
                batch["orders"],
            )
        if batch["events"]:
            conn.executemany(
                """
                INSERT INTO decision_events (
                    run_id, tick, category, actors, reason, cost_delta
                ) VALUES (?,?,?,?,?,?)
                """,
                batch["events"],
            )


def run_experiments(
    config_path: str | Path = DEFAULT_EXPERIMENTS_YAML,
    suites: list[str] | None = None,
    db_path: str | Path | None = None,
    workers: int | None = None,
    seeds_limit: int | None = None,
    fast_mode: bool = False,
) -> Path:
    exp_cfg = load_yaml_config(config_path)
    target_db = Path(db_path or exp_cfg.get("output_db", "results/experiments.db"))
    if not target_db.is_absolute():
        target_db = ROOT_DIR / target_db
    init_db(target_db)

    jobs = build_jobs(
        exp_cfg,
        selected_suites=suites,
        seeds_limit=seeds_limit,
        fast_mode=fast_mode,
    )
    n_workers = workers if workers is not None else max(1, min(os.cpu_count() or 2, 6))
    print(f"[Experiment Engine] {len(jobs)} deney isi olusturuldu -> {target_db} (workers={n_workers})")

    t_start = time.perf_counter()
    completed = 0
    errors: list[tuple[str, str]] = []
    if n_workers <= 1 or len(jobs) <= 1:
        for job in jobs:
            res = _run_job_dispatch(job)
            save_results_to_db(target_db, res)
            completed += 1
            if completed % 10 == 0 or completed == len(jobs):
                print(f"  Ilerleme: {completed}/{len(jobs)} ({time.perf_counter() - t_start:.1f}s)")
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            future_map = {pool.submit(_run_job_dispatch, job): job["run_id"] for job in jobs}
            for fut in as_completed(future_map):
                rid = future_map[fut]
                try:
                    res = fut.result()
                    save_results_to_db(target_db, res)
                except Exception as exc:
                    print(f"  [HATA] {rid}: {exc}")
                    errors.append((rid, str(exc)))
                completed += 1
                if completed % 10 == 0 or completed == len(jobs):
                    print(f"  Ilerleme: {completed}/{len(jobs)} ({time.perf_counter() - t_start:.1f}s)")

    print(f"[Experiment Engine] Tamamlandi: {completed} is, {time.perf_counter() - t_start:.1f}s")
    if errors:
        raise RuntimeError(f"{len(errors)} deney isi basarisiz oldu: {errors[:3]}")
    return target_db


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="D1-D6 paralel deney motoru (Rol 5)")
    parser.add_argument("--config", default=str(DEFAULT_EXPERIMENTS_YAML), help="Deney YAML dosyasi")
    parser.add_argument("--suites", nargs="+", default=None, help="Calistirilacak setler (orn: D1 D2 D5)")
    parser.add_argument("--db", default=None, help="Cikti SQLite veritabani yolu")
    parser.add_argument("--workers", type=int, default=None, help="Paralel isci sayisi")
    parser.add_argument("--seeds-limit", type=int, default=None, help="Maksimum seed sayisi")
    parser.add_argument("--fast", action="store_true", help="Hizli dogrulama (smoke) modu")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_experiments(
        config_path=args.config,
        suites=args.suites,
        db_path=args.db,
        workers=args.workers,
        seeds_limit=args.seeds_limit,
        fast_mode=args.fast,
    )
