from __future__ import annotations

import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core.engine import EngineConfig, SimulationEngine
from src.core.mocks import MockTaskAllocator
from src.core.models import (
    CellType,
    Order,
    RobotState,
    SimulationState,
    StationState,
    WarehouseGraph,
)
from src.energy_moo import (
    BatteryModel,
    BatteryPhysicsConfig,
    MOOOptimizer,
    WarehouseEnergyManager,
)
from src.mapf import build_path_planner

FIG_DIR = ROOT_DIR / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def build_benchmark_state(initial_socs: list[float] | None = None) -> SimulationState:
    """4 robotlu, 2 sarj istasyonlu ve 12 siparisli standart depo senaryosu."""
    wh = WarehouseGraph(name="benchmark_wh_12x8", width=12, height=8)
    for x in range(12):
        for y in range(8):
            wh.cells[(x, y)] = CellType.AISLE

    rack_coords = [(2, 2), (2, 5), (5, 2), (5, 5), (8, 2), (8, 5)]
    for rc in rack_coords:
        wh.cells[rc] = CellType.RACK

    wh.cells[(11, 1)] = CellType.PICKING_STATION
    wh.cells[(11, 6)] = CellType.PICKING_STATION
    wh.cells[(0, 1)] = CellType.CHARGING_STATION
    wh.cells[(0, 6)] = CellType.CHARGING_STATION

    for x in range(12):
        for y in range(8):
            nbs = {}
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = x + dx, y + dy
                if (nx, ny) in wh.cells:
                    nbs[(nx, ny)] = 1.0
            wh.adjacency[(x, y)] = nbs

    stations = {
        "P1": StationState("P1", CellType.PICKING_STATION, (11, 1), capacity=2),
        "P2": StationState("P2", CellType.PICKING_STATION, (11, 6), capacity=2),
        "C1": StationState("C1", CellType.CHARGING_STATION, (0, 1), capacity=2),
        "C2": StationState("C2", CellType.CHARGING_STATION, (0, 6), capacity=2),
    }
    for st in stations.values():
        wh.cell_capacities[st.position] = st.capacity

    socs = initial_socs or [24.0, 42.0, 68.0, 88.0]
    starts = [(1, 0), (3, 7), (7, 0), (9, 7)]
    robots = {
        f"R{i+1}": RobotState(f"R{i+1}", starts[i], battery_soc=socs[i])
        for i in range(4)
    }

    orders: dict[str, Order] = {}
    for idx in range(12):
        oid = f"O{idx+1:02d}"
        orders[oid] = Order(
            order_id=oid,
            arrival_time=(idx // 3) * 10,
            due_time=45 + idx * 8,
            priority=(idx % 3) + 1,
            rack_node=rack_coords[idx % len(rack_coords)],
            target_station_id="P1" if idx % 2 == 0 else "P2",
            weight=float(4.0 + (idx % 5) * 3.0),
        )

    return SimulationState(tick=0, warehouse=wh, robots=robots, orders=orders, stations=stations)


def run_policy_comparison(base_cfg: dict) -> list[dict]:
    """3 sarj politikasini (reactive, proactive, opportunistic) ayni senaryoda kiyaslar."""
    policies = ["reactive", "proactive", "opportunistic"]
    results: list[dict] = []
    engine_cfg = EngineConfig.from_yaml(str(ROOT_DIR / "simulation" / "configs" / "default_sim.yaml"))
    mapf_cfg = base_cfg.get("mapf") or {"planner": "prioritized_st_astar", "enable_deadlock_recovery": True}

    for policy in policies:
        run_cfg = {
            **base_cfg,
            "energy": {**base_cfg.get("energy", {}), "charging_policy": policy},
        }
        state = build_benchmark_state()
        energy_mgr = WarehouseEnergyManager(run_cfg)
        path_planner = build_path_planner(mapf_cfg)
        engine = SimulationEngine(
            state=state,
            path_planner=path_planner,
            task_allocator=MockTaskAllocator(),
            energy_manager=energy_mgr,
            config=engine_cfg,
        )
        engine.run(100)
        kpis = engine.build_kpi_summary()
        moo_score = energy_mgr.compute_moo_score(kpis)
        final_socs = [r.battery_soc for r in state.robots.values()]

        row = {
            "policy": policy,
            "completed_orders": int(kpis.get("completed_orders", 0)),
            "total_orders": int(kpis.get("total_orders", 0)),
            "makespan": float(kpis.get("makespan", 100.0)),
            "total_tardiness": float(kpis.get("total_tardiness", kpis.get("tardiness", 0.0))),
            "uncompleted_tardiness": float(kpis.get("uncompleted_tardiness", 0.0)),
            "energy_per_order": float(kpis.get("energy_per_order", 0.0)),
            "energy_per_order_wh": float(kpis.get("energy_per_order_wh", 0.0)),
            "jain_fairness": float(kpis.get("jain_fairness_index", kpis.get("fairness", 1.0))),
            "moo_weighted_score": float(moo_score),
            "avg_final_soc": float(np.mean(final_socs)),
            "min_final_soc": float(np.min(final_socs)),
        }
        results.append(row)

    csv_path = FIG_DIR / "policy_comparison.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    colors = ["#e74c3c", "#2980b9", "#27ae60"]
    labels = [
        f"{r['policy'].capitalize()}\n({r['completed_orders']}/{r['total_orders']}, M={r['makespan']:.0f}t)"
        for r in results
    ]

    bars0 = axes[0].bar(labels, [r["moo_weighted_score"] for r in results], color=colors)
    axes[0].set_title("MOO Agirlikli Skor (Dusuk = Daha Iyi)")
    axes[0].set_ylabel("Normalize Skor")
    axes[0].bar_label(bars0, fmt="%.3f", padding=2, fontsize=8)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    bars1 = axes[1].bar(labels, [r["energy_per_order_wh"] for r in results], color=colors)
    axes[1].set_title("Siparis Basina Enerji Tuketimi (Wh)")
    axes[1].set_ylabel("Enerji / Siparis (Wh)")
    axes[1].bar_label(bars1, fmt="%.1f", padding=2, fontsize=8)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    bars2 = axes[2].bar(labels, [r["avg_final_soc"] for r in results], color=colors)
    axes[2].set_title("Simulasyon Sonu Ortalama Batarya (%)")
    axes[2].set_ylabel("Ortalama SoC (%)")
    axes[2].set_ylim(0, 108)
    axes[2].bar_label(bars2, fmt="%.1f%%", padding=2, fontsize=8)
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle("Sarj Politikalari Performans Karsilastirmasi (Reactive vs Proactive vs Opportunistic)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "charging_policy_comparison.png", dpi=200)
    plt.close(fig)
    return results


def plot_battery_physics() -> None:
    """CC-CV sarj egrisi ve yuk bagimli batarya tuketim grafigini uretir."""
    model = BatteryModel(BatteryPhysicsConfig())

    # 1) CC-CV Sarj Egrisi (0% -> 100%)
    robot = RobotState("R_TEST", (0, 1), battery_soc=5.0)
    socs = [robot.battery_soc]
    deltas = []
    for _ in range(120):
        d = model.compute_charge_delta(robot)
        deltas.append(d)
        robot.battery_soc = min(100.0, robot.battery_soc + d)
        socs.append(robot.battery_soc)
        if robot.battery_soc >= 99.9:
            break

    # 2) Yuk Bagimli Enerji Tuketimi (0 kg -> 20 kg)
    loads = np.linspace(0.0, 20.0, 21)
    drains = []
    for w in loads:
        r_load = RobotState("R_LOAD", (1, 1), load_weight=float(w), battery_soc=60.0)
        drains.append(model.compute_step_drain(r_load, moved=True, turned=False, did_action=False))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(range(len(socs)), socs, color="#1f77b4", linewidth=2.2, label="Batarya SoC (%)")
    axes[0].axhline(80.0, color="#d62728", linestyle="--", linewidth=1.3, label="CC -> CV Gecis Esigi (%80)")
    axes[0].set_title("CC-CV Batarya Sarj Profili")
    axes[0].set_xlabel("Sarj Adimi (Tick)")
    axes[0].set_ylabel("Sarj Durumu - SoC (%)")
    axes[0].set_ylim(0, 105)
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].plot(loads, drains, marker="o", markersize=4, color="#ff7f0e", linewidth=2.0)
    axes[1].set_title("Tasima Yukune Bagli Adim Basina Enerji Tuketimi")
    axes[1].set_xlabel("Robot Yuk Agirligi (kg)")
    axes[1].set_ylabel("Adim Basina SoC Tuketimi (%)")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    fig.suptitle("Rol 4 Fiziksel Batarya Modeli Dogrulamasi", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "battery_cc_cv_and_drain.png", dpi=200)
    plt.close(fig)


def run_nsga2_pareto_experiments(base_cfg: dict) -> tuple[np.ndarray, list[dict]]:
    """NSGA-II ile 3 amacli Pareto cephesi uretir, Epsilon-Constraint uygular ve 2B/3B grafikleri kaydeder."""
    moo = MOOOptimizer()
    sim_yaml = str(ROOT_DIR / "simulation" / "configs" / "default_sim.yaml")
    engine_cfg = EngineConfig.from_yaml(sim_yaml)
    mapf_cfg = base_cfg.get("mapf") or {"planner": "prioritized_st_astar", "enable_deadlock_recovery": True}
    horizon = 100
    eval_records: list[dict] = []

    def evaluate_candidate(x: np.ndarray) -> np.ndarray:
        critical_soc = float(x[0])
        reactive_low_soc = float(x[0])
        proactive_soc = float(max(reactive_low_soc + 5.0, x[1]))
        safety_margin_soc = float(max(2.0, proactive_soc - reactive_low_soc))
        opportunistic_trigger_soc = float(min(90.0, proactive_soc + 15.0))
        full_target_soc = float(max(proactive_soc + 10.0, x[2]))
        opportunistic_target_soc = float(min(95.0, max(opportunistic_trigger_soc + 5.0, full_target_soc)))

        run_cfg = {
            **base_cfg,
            "energy": {
                **base_cfg.get("energy", {}),
                "charging_policy": "proactive",
                "critical_soc": critical_soc,
                "reactive_low_soc": reactive_low_soc,
                "safety_margin_soc": safety_margin_soc,
                "opportunistic_trigger_soc": opportunistic_trigger_soc,
                "opportunistic_target_soc": opportunistic_target_soc,
                "full_target_soc": full_target_soc,
            },
        }
        state = build_benchmark_state()
        energy_mgr = WarehouseEnergyManager(run_cfg)
        path_planner = build_path_planner(mapf_cfg)
        engine = SimulationEngine(
            state=state,
            path_planner=path_planner,
            task_allocator=MockTaskAllocator(),
            energy_manager=energy_mgr,
            config=engine_cfg,
        )
        engine.run(horizon)
        kpis = engine.build_kpi_summary()

        completed = int(kpis.get("completed_orders", 0))
        total = int(kpis.get("total_orders", 0))
        makespan = (
            float(kpis.get("makespan", horizon))
            if completed == total
            else float(horizon + (total - completed) * 10)
        )
        energy_per_order = float(kpis.get("energy_per_order", 0.0)) if completed > 0 else 999.0
        energy_per_order_wh = float(kpis.get("energy_per_order_wh", 0.0)) if completed > 0 else 9999.0
        fairness = float(kpis.get("jain_fairness_index", kpis.get("fairness", 1.0)))
        unfairness = max(0.0, 1.0 - min(1.0, fairness))

        eval_records.append({
            "critical_soc": round(critical_soc, 3),
            "reactive_low_soc": round(reactive_low_soc, 3),
            "safety_margin_soc": round(safety_margin_soc, 3),
            "opportunistic_trigger_soc": round(opportunistic_trigger_soc, 3),
            "opportunistic_target_soc": round(opportunistic_target_soc, 3),
            "full_target_soc": round(full_target_soc, 3),
            "completed_orders": completed,
            "total_orders": total,
            "makespan": makespan,
            "energy_per_order": energy_per_order,
            "energy_per_order_wh": energy_per_order_wh,
            "jain_fairness_index": fairness,
            "unfairness": unfairness,
        })
        return np.array([makespan, energy_per_order, unfairness], dtype=float)

    res = moo.run_nsga2(
        evaluate_fn=evaluate_candidate,
        n_var=3,
        n_obj=3,
        xl=[10.0, 20.0, 60.0],
        xu=[30.0, 65.0, 100.0],
        pop_size=16,
        n_gen=10,
        seed=42,
    )
    raw_pareto_F = res["pareto_F"]
    _, unique_idx = np.unique(np.round(raw_pareto_F, 6), axis=0, return_index=True)
    pareto_F = raw_pareto_F[np.sort(unique_idx)]

    # Tum degerlendirilen noktalar arasindan benzersiz Pareto kayitlarini cikar ve Epsilon-Constraint uygula
    all_pts = np.array([[r["makespan"], r["energy_per_order"], r["unfairness"]] for r in eval_records], dtype=float)
    _, eff_idx = moo.extract_pareto_front(all_pts)
    seen_obj: set[tuple[float, float, float]] = set()
    pareto_records: list[dict] = []
    for idx in eff_idx:
        rec = eval_records[int(idx)]
        key = (round(rec["makespan"], 6), round(rec["energy_per_order"], 6), round(rec["unfairness"], 6))
        if key not in seen_obj:
            seen_obj.add(key)
            pareto_records.append(rec)

    eps_selected = moo.epsilon_constraint_filter(
        pareto_records,
        primary_key="makespan",
        epsilons={"energy_per_order": 6.20, "unfairness": 0.15},
        min_bounds={"jain_fairness_index": 0.85, "completed_orders": 12},
    )

    # 2B Pareto Cephesi Grafigi (Makespan vs Enerji/Siparis)
    fig2d, ax2d = plt.subplots(figsize=(7.8, 5.4))
    ax2d.scatter(
        all_pts[:, 0],
        all_pts[:, 1],
        c="#bdc3c7",
        s=28,
        alpha=0.45,
        label="Degerlendirilen Cozumler",
    )
    sc = ax2d.scatter(
        pareto_F[:, 0],
        pareto_F[:, 1],
        c=pareto_F[:, 2],
        cmap="viridis",
        s=95,
        edgecolors="black",
        linewidths=0.8,
        zorder=4,
        label="NSGA-II Pareto Cephesi",
    )
    if eps_selected:
        best_eps = eps_selected[0]
        ax2d.scatter(
            [best_eps["makespan"]],
            [best_eps["energy_per_order"]],
            marker="*",
            s=220,
            c="#e74c3c",
            edgecolors="black",
            linewidths=0.8,
            zorder=5,
            label=f"Epsilon-Constraint En Iyi (M={best_eps['makespan']:.0f}, J={best_eps['jain_fairness_index']:.2f})",
        )
    cbar = fig2d.colorbar(sc, ax=ax2d)
    cbar.set_label("Adaletsizlik (1 - Jain Fairness Index)")
    ax2d.set_title("NSGA-II 2B Pareto Cephesi: Makespan vs. Siparis Basina Enerji (% SoC)")
    ax2d.set_xlabel("Makespan (Tick)")
    ax2d.set_ylabel("Siparis Basina Enerji Tuketimi (% SoC)")
    ax2d.legend(loc="best", fontsize=8)
    ax2d.grid(True, linestyle="--", alpha=0.4)
    fig2d.tight_layout()
    fig2d.savefig(FIG_DIR / "nsga2_pareto_2d.png", dpi=200)
    plt.close(fig2d)

    # 3B Pareto Cephesi Grafigi
    fig3d = plt.figure(figsize=(8.2, 6.2))
    ax3d = fig3d.add_subplot(111, projection="3d")
    ax3d.scatter(
        all_pts[:, 0],
        all_pts[:, 1],
        all_pts[:, 2],
        c="#bdc3c7",
        s=20,
        alpha=0.35,
        label="Degerlendirilenler",
    )
    ax3d.scatter(
        pareto_F[:, 0],
        pareto_F[:, 1],
        pareto_F[:, 2],
        c=pareto_F[:, 1],
        cmap="plasma",
        s=85,
        edgecolors="black",
        linewidths=0.8,
        label="Pareto Cephesi",
    )
    ax3d.set_title("NSGA-II 3B Pareto Cephesi (Makespan - Enerji - Adaletsizlik)")
    ax3d.set_xlabel("Makespan (Tick)")
    ax3d.set_ylabel("Enerji / Siparis (% SoC)")
    ax3d.set_zlabel("1 - Jain Index")
    ax3d.legend(loc="best", fontsize=8)
    fig3d.tight_layout()
    fig3d.savefig(FIG_DIR / "nsga2_pareto_3d.png", dpi=200)
    plt.close(fig3d)

    return pareto_F, eps_selected


def main() -> None:
    with open(ROOT_DIR / "simulation" / "configs" / "default_sim.yaml", "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    policy_rows = run_policy_comparison(base_cfg)
    plot_battery_physics()
    pareto_F, eps_selected = run_nsga2_pareto_experiments(base_cfg)

    print("=== SARJ POLITIKASI KIYASLAMA TABLOSU ===")
    for r in policy_rows:
        print(
            f"{r['policy']:<14} | Tamamlanan={r['completed_orders']}/{r['total_orders']} | "
            f"Makespan={r['makespan']:.1f} | Gecikme={r['total_tardiness']:.1f} "
            f"(Tamamlanmayan={r['uncompleted_tardiness']:.1f}) | "
            f"Enerji/Siparis={r['energy_per_order']:.3f}% ({r['energy_per_order_wh']:.2f} Wh) | "
            f"Jain={r['jain_fairness']:.4f} | MOO_Skor={r['moo_weighted_score']:.4f}"
        )
    print(f"\nNSGA-II Benzersiz Pareto Cozum Sayisi: {len(pareto_F)}")
    for pt in pareto_F:
        print(f"  Makespan={pt[0]:.1f} | Enerji/Siparis={pt[1]:.3f}% | Adaletsizlik={pt[2]:.4f}")
    print(f"\nEpsilon-Constraint Uygun Cozum Sayisi: {len(eps_selected)}")
    for rec in eps_selected[:5]:
        print(
            f"  Makespan={rec['makespan']:.1f} | Enerji={rec['energy_per_order']:.3f}% "
            f"({rec['energy_per_order_wh']:.2f} Wh) | Jain={rec['jain_fairness_index']:.4f} | "
            f"critical={rec['critical_soc']}, reactive={rec['reactive_low_soc']}, "
            f"safety={rec['safety_margin_soc']}, target={rec['full_target_soc']}"
        )
    print(f"Grafikler kaydedildi: {FIG_DIR}")


if __name__ == "__main__":
    main()
