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
from src.core.mocks import MockPathPlanner, MockTaskAllocator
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

    for policy in policies:
        run_cfg = {
            **base_cfg,
            "energy": {**base_cfg.get("energy", {}), "charging_policy": policy},
        }
        state = build_benchmark_state()
        energy_mgr = WarehouseEnergyManager(run_cfg)
        engine = SimulationEngine(
            state=state,
            path_planner=MockPathPlanner(),
            task_allocator=MockTaskAllocator(),
            energy_manager=energy_mgr,
            config=EngineConfig.from_yaml(str(ROOT_DIR / "simulation" / "configs" / "default_sim.yaml")),
        )
        engine.run(100)
        kpis = engine.build_kpi_summary()
        moo_score = energy_mgr.compute_moo_score(kpis)
        final_socs = [r.battery_soc for r in state.robots.values()]

        row = {
            "policy": policy,
            "makespan": float(kpis.get("makespan", 100.0)),
            "total_tardiness": float(kpis.get("total_tardiness", kpis.get("tardiness", 0.0))),
            "energy_per_order": float(kpis.get("energy_per_order", 0.0)),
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
    labels = [r["policy"].capitalize() for r in results]

    axes[0].bar(labels, [r["moo_weighted_score"] for r in results], color=colors)
    axes[0].set_title("MOO Agirlikli Skor (Dusuk = Daha Iyi)")
    axes[0].set_ylabel("Normalize Skor")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    axes[1].bar(labels, [r["energy_per_order"] for r in results], color=colors)
    axes[1].set_title("Siparis Basina Enerji Tuketimi")
    axes[1].set_ylabel("Enerji / Siparis")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    axes[2].bar(labels, [r["avg_final_soc"] for r in results], color=colors)
    axes[2].set_title("Simulasyon Sonu Ortalama Batarya (%)")
    axes[2].set_ylabel("Ortalama SoC (%)")
    axes[2].set_ylim(0, 105)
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


def run_nsga2_pareto_experiments(base_cfg: dict) -> np.ndarray:
    """NSGA-II ile 3 amacli Pareto cephesi uretir ve 2B/3B grafikleri kaydeder."""
    moo = MOOOptimizer()
    sim_yaml = str(ROOT_DIR / "simulation" / "configs" / "default_sim.yaml")

    def evaluate_candidate(x: np.ndarray) -> np.ndarray:
        critical_soc = float(x[0])
        proactive_soc = float(max(x[0] + 10.0, x[1]))
        target_soc = float(max(proactive_soc + 10.0, x[2]))

        run_cfg = {
            **base_cfg,
            "energy": {
                **base_cfg.get("energy", {}),
                "charging_policy": "proactive",
                "critical_soc_threshold": critical_soc,
                "low_soc_threshold": critical_soc,
                "proactive_soc_threshold": proactive_soc,
                "opportunistic_soc_threshold": min(90.0, proactive_soc + 15.0),
                "target_soc": target_soc,
            },
        }
        state = build_benchmark_state()
        energy_mgr = WarehouseEnergyManager(run_cfg)
        engine = SimulationEngine(
            state=state,
            path_planner=MockPathPlanner(),
            task_allocator=MockTaskAllocator(),
            energy_manager=energy_mgr,
            config=EngineConfig.from_yaml(sim_yaml),
        )
        engine.run(60)
        kpis = engine.build_kpi_summary()

        makespan = float(kpis.get("makespan", 60.0))
        energy_per_order = float(kpis.get("energy_per_order", 0.0))
        fairness = float(kpis.get("jain_fairness_index", kpis.get("fairness", 1.0)))
        unfairness = max(0.0, 1.0 - min(1.0, fairness))
        return np.array([makespan, energy_per_order, unfairness], dtype=float)

    res = moo.run_nsga2(
        evaluate_fn=evaluate_candidate,
        n_var=3,
        n_obj=3,
        xl=[12.0, 35.0, 75.0],
        xu=[30.0, 65.0, 100.0],
        pop_size=16,
        n_gen=10,
        seed=42,
    )
    pareto_F = res["pareto_F"]

    # 2B Pareto Cephesi Grafigi (Makespan vs Enerji/Siparis)
    fig2d, ax2d = plt.subplots(figsize=(7.5, 5.2))
    sc = ax2d.scatter(
        pareto_F[:, 0],
        pareto_F[:, 1],
        c=pareto_F[:, 2],
        cmap="viridis",
        s=75,
        edgecolors="black",
        linewidths=0.7,
    )
    cbar = fig2d.colorbar(sc, ax=ax2d)
    cbar.set_label("Adaletsizlik (1 - Jain Fairness Index)")
    ax2d.set_title("NSGA-II 2B Pareto Cephesi: Makespan vs. Siparis Basina Enerji")
    ax2d.set_xlabel("Makespan (Tick)")
    ax2d.set_ylabel("Siparis Basina Enerji Tuketimi")
    ax2d.grid(True, linestyle="--", alpha=0.4)
    fig2d.tight_layout()
    fig2d.savefig(FIG_DIR / "nsga2_pareto_2d.png", dpi=200)
    plt.close(fig2d)

    # 3B Pareto Cephesi Grafigi
    fig3d = plt.figure(figsize=(8.0, 6.0))
    ax3d = fig3d.add_subplot(111, projection="3d")
    ax3d.scatter(
        pareto_F[:, 0],
        pareto_F[:, 1],
        pareto_F[:, 2],
        c=pareto_F[:, 1],
        cmap="plasma",
        s=65,
        edgecolors="black",
    )
    ax3d.set_title("NSGA-II 3B Pareto Cephesi (Makespan - Enerji - Adaletsizlik)")
    ax3d.set_xlabel("Makespan (Tick)")
    ax3d.set_ylabel("Enerji / Siparis")
    ax3d.set_zlabel("1 - Jain Index")
    fig3d.tight_layout()
    fig3d.savefig(FIG_DIR / "nsga2_pareto_3d.png", dpi=200)
    plt.close(fig3d)

    return pareto_F


def main() -> None:
    with open(ROOT_DIR / "simulation" / "configs" / "default_sim.yaml", "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    policy_rows = run_policy_comparison(base_cfg)
    plot_battery_physics()
    pareto_F = run_nsga2_pareto_experiments(base_cfg)

    print("=== SARJ POLITIKASI KIYASLAMA TABLOSU ===")
    for r in policy_rows:
        print(
            f"{r['policy']:<14} | Makespan={r['makespan']:.1f} | "
            f"Enerji/Siparis={r['energy_per_order']:.2f} | "
            f"Jain={r['jain_fairness']:.3f} | MOO_Skor={r['moo_weighted_score']:.4f}"
        )
    print(f"\nNSGA-II Pareto Cozum Sayisi: {len(pareto_F)}")
    print(f"Grafikler kaydedildi: {FIG_DIR}")


if __name__ == "__main__":
    main()
