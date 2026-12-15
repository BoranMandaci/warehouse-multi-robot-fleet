"""Rol 5: SQLite deney veritabanindan istatistiksel analiz (%95 GA), grafikler ve CSV/LaTeX tablolari uretir.

Kullanim:
    python -m scripts.analyze_results --db results/experiments.db
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sqlite3
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

RESULTS_DIR = ROOT_DIR / "results"
FIG_DIR = RESULTS_DIR / "figures"

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    }
)


def mean_ci95(values: pd.Series) -> tuple[float, float]:
    clean = values.dropna().astype(float)
    n = len(clean)
    if n == 0:
        return 0.0, 0.0
    m = float(clean.mean())
    if n == 1:
        return m, 0.0
    se = float(clean.std(ddof=1)) / np.sqrt(n)
    h = float(se * stats.t.ppf(0.975, n - 1))
    return m, h


def load_runs_df(db_path: Path) -> pd.DataFrame:
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query("SELECT * FROM runs", conn)


def build_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "throughput_per_1000",
        "makespan",
        "mean_tardiness",
        "wait_ratio",
        "energy_per_order_wh",
        "jain_fairness_index",
        "deadlock_count",
        "battery_depletion_count",
        "latency_p95_ms",
        "wall_time_s",
        "optimality_gap_pct",
        "recovery_ticks",
    ]
    rows: list[dict[str, Any]] = []
    grouped = df.groupby(["suite", "map_name", "num_robots", "label"], dropna=False)
    for (suite, map_name, n_rob, label), g in grouped:
        entry: dict[str, Any] = {
            "suite": suite,
            "map_name": map_name,
            "num_robots": int(n_rob) if pd.notna(n_rob) else 0,
            "label": label,
            "n_seeds": len(g),
        }
        for col in metrics:
            m, ci = mean_ci95(g[col])
            entry[f"{col}_mean"] = round(m, 4)
            entry[f"{col}_ci95"] = round(ci, 4)
        rows.append(entry)
    return pd.DataFrame(rows)


def export_latex_tables(summary_df: pd.DataFrame, tex_path: Path) -> None:
    lines = [
        "% Otomatik uretilmis D1-D6 deney ozet tablolari (Ortalama +/- %95 Guven Araligi)",
        "% Kaynak: results/experiments.db -> scripts/analyze_results.py",
        "",
    ]
    for suite in ["D1", "D2", "D3", "D4", "D5", "D6"]:
        sub = summary_df[summary_df["suite"] == suite]
        if sub.empty:
            continue
        lines.append(f"% --- {suite} ---")
        lines.append(r"\begin{table}[htbp]")
        lines.append(r"\centering")
        lines.append(rf"\caption{{{suite} Deney Seti Ozet Sonuclari (Ortalama $\pm$ \%95 GA)}}")
        lines.append(r"\begin{tabular}{lcccc}")
        lines.append(r"\hline")
        lines.append(r"Yontem / Konfigurasyon & Throughput & Bekleme (\%) & Gecikme & p95 (ms) \\")
        lines.append(r"\hline")
        for _, r in sub.iterrows():
            lbl = str(r["label"]).replace("_", r"\_")
            tp = f"{r['throughput_per_1000_mean']:.1f} $\\pm$ {r['throughput_per_1000_ci95']:.1f}"
            wr = f"{r['wait_ratio_mean']*100:.1f} $\\pm$ {r['wait_ratio_ci95']*100:.1f}"
            td = f"{r['mean_tardiness_mean']:.1f} $\\pm$ {r['mean_tardiness_ci95']:.1f}"
            lt = f"{r['latency_p95_ms_mean']:.2f} $\\pm$ {r['latency_p95_ms_ci95']:.2f}"
            lines.append(f"{lbl} (n={int(r['num_robots'])}) & {tp} & {wr} & {td} & {lt} \\\\")
        lines.append(r"\hline")
        lines.append(r"\end{tabular}")
        lines.append(r"\end{table}")
        lines.append("")
    tex_path.write_text("\n".join(lines), encoding="utf-8")


def plot_d1(df: pd.DataFrame) -> None:
    sub = df[df["suite"] == "D1"]
    if sub.empty:
        return
    maps = sorted(sub["map_name"].unique())
    planners = ["independent_astar", "prioritized_st_astar", "congestion_astar"]
    colors = ["#ef4444", "#3b82f6", "#22c55e"]
    labels = ["Independent A*", "Prioritized ST-A*", "Congestion-Aware ST-A*"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(maps))
    width = 0.25

    for idx, (pl, col, lbl) in enumerate(zip(planners, colors, labels)):
        tp_m, tp_ci, wr_m, wr_ci = [], [], [], []
        for mp in maps:
            g = sub[(sub["map_name"] == mp) & (sub["label"] == pl)]
            m1, c1 = mean_ci95(g["throughput_per_1000"])
            m2, c2 = mean_ci95(g["wait_ratio"] * 100.0)
            tp_m.append(m1); tp_ci.append(c1)
            wr_m.append(m2); wr_ci.append(c2)
        offset = (idx - 1) * width
        axes[0].bar(x + offset, tp_m, width, yerr=tp_ci, capsize=3, label=lbl, color=col, alpha=0.88)
        axes[1].bar(x + offset, wr_m, width, yerr=wr_ci, capsize=3, label=lbl, color=col, alpha=0.88)

    short_maps = [m.replace("_", "\n") for m in maps]
    axes[0].set_title("D1: Depo Topolojisine Gore Uretkenlik (%95 GA)")
    axes[0].set_ylabel("Throughput (siparis / 1000 tick)")
    axes[0].set_xticks(x); axes[0].set_xticklabels(short_maps, fontsize=8.5)
    axes[0].legend(fontsize=8.5)

    axes[1].set_title("D1: Depo Topolojisine Gore Bekleme / Tikaniklik Orani")
    axes[1].set_ylabel("Bekleme Orani (%)")
    axes[1].set_xticks(x); axes[1].set_xticklabels(short_maps, fontsize=8.5)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "d1_shortest_path_fallacy.png")
    plt.close(fig)


def plot_d2(df: pd.DataFrame) -> None:
    sub = df[df["suite"] == "D2"]
    if sub.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    mapf_methods = ["cbs", "ecbs_w1.2", "ecbs_w1.5", "rhcr", "pibt"]
    for m_name in mapf_methods:
        g = sub[sub["label"] == m_name]
        if g.empty:
            continue
        xs = sorted(g["num_robots"].unique())
        ys, cis = [], []
        for n in xs:
            m, ci = mean_ci95(g[g["num_robots"] == n]["path_latency_p95_ms"])
            ys.append(max(0.01, m)); cis.append(ci)
        axes[0].errorbar(xs, ys, yerr=cis, marker="o", capsize=3, linewidth=2, label=m_name.upper())

    axes[0].set_yscale("log")
    axes[0].set_title("D2: MAPF Planlama Gecikmesi (p95, Log Olcek)")
    axes[0].set_xlabel("Robot Sayisi")
    axes[0].set_ylabel("p95 Planlama Suresi (ms / tick)")
    axes[0].legend(fontsize=8.5)

    alloc_methods = [
        ("hungarian_vs_cbba__hungarian", "Macar (Hungarian)"),
        ("hungarian_vs_cbba__cbba", "Dagitik CBBA"),
    ]
    for m_key, m_lbl in alloc_methods:
        g = sub[sub["label"] == m_key]
        if g.empty:
            continue
        xs = sorted(g["num_robots"].unique())
        ys, cis = [], []
        for n in xs:
            m, ci = mean_ci95(g[g["num_robots"] == n]["alloc_latency_p95_ms"])
            ys.append(m); cis.append(ci)
        axes[1].errorbar(xs, ys, yerr=cis, marker="s", capsize=3, linewidth=2, label=m_lbl)

    axes[1].set_title("D2: Gorev Dagitim Olceklenmesi (Hungarian vs CBBA)")
    axes[1].set_xlabel("Robot Sayisi")
    axes[1].set_ylabel("p95 Atama Suresi (ms / tick)")
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "d2_scalability_bottleneck.png")
    plt.close(fig)


def plot_d3(df: pd.DataFrame) -> None:
    sub = df[df["suite"] == "D3"]
    if sub.empty:
        return
    archs = sorted(sub["label"].unique())
    counts = sorted(sub["num_robots"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    x = np.arange(len(counts))
    w = 0.25

    for idx, arch in enumerate(archs):
        tp_m, tp_c, wr_m, wr_c = [], [], [], []
        for n in counts:
            g = sub[(sub["label"] == arch) & (sub["num_robots"] == n)]
            m1, c1 = mean_ci95(g["throughput_per_1000"])
            m2, c2 = mean_ci95(g["wait_ratio"] * 100.0)
            tp_m.append(m1); tp_c.append(c1)
            wr_m.append(m2); wr_c.append(c2)
        off = (idx - (len(archs) - 1) / 2.0) * w
        axes[0].bar(x + off, tp_m, w, yerr=tp_c, capsize=3, label=arch)
        axes[1].bar(x + off, wr_m, w, yerr=wr_c, capsize=3, label=arch)

    axes[0].set_title("D3: Butunlesik vs Hiyerarsik — Uretkenlik")
    axes[0].set_xticks(x); axes[0].set_xticklabels([f"{n} Robot" for n in counts])
    axes[0].set_ylabel("Throughput (siparis / 1000 tick)")
    axes[0].legend(fontsize=8)

    axes[1].set_title("D3: Butunlesik vs Hiyerarsik — Tikaniklik Orani")
    axes[1].set_xticks(x); axes[1].set_xticklabels([f"{n} Robot" for n in counts])
    axes[1].set_ylabel("Bekleme Orani (%)")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "d3_coupled_vs_decoupled.png")
    plt.close(fig)


def plot_d4(df: pd.DataFrame) -> None:
    sub = df[df["suite"] == "D4"]
    if sub.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    methods = ["exact_cp_sat", "jss_sa", "hungarian_ecbs"]
    lbls = {"exact_cp_sat": "Exact CP-SAT", "jss_sa": "JSS Simulated Annealing", "hungarian_ecbs": "Online Hungarian+ECBS"}

    for m_key in methods:
        g = sub[sub["label"] == m_key]
        if g.empty:
            continue
        xs = sorted(g["num_robots"].unique())
        ys, cis = [], []
        for n in xs:
            m, ci = mean_ci95(g[g["num_robots"] == n]["wall_time_s"])
            ys.append(max(1e-4, m)); cis.append(ci)
        axes[0].errorbar(xs, ys, yerr=cis, marker="o", capsize=3, linewidth=2, label=lbls.get(m_key, m_key))

    axes[0].set_yscale("log")
    axes[0].set_title("D4: Problem Boyutuna Gore Cozum Suresi (Log)")
    axes[0].set_xlabel("Robot Sayisi (Artan Siparis ile)")
    axes[0].set_ylabel("Cozum Suresi (saniye)")
    axes[0].legend(fontsize=8.5)

    # Optimality gap comparison for JSS SA & Online
    gap_methods = ["jss_sa", "hungarian_ecbs"]
    counts = sorted(sub["num_robots"].unique())
    x = np.arange(len(counts))
    w = 0.32
    for idx, m_key in enumerate(gap_methods):
        g = sub[sub["label"] == m_key]
        ys, cis = [], []
        for n in counts:
            m, ci = mean_ci95(g[g["num_robots"] == n]["optimality_gap_pct"])
            ys.append(m); cis.append(ci)
        off = (idx - 0.5) * w
        axes[1].bar(x + off, ys, w, yerr=cis, capsize=3, label=lbls.get(m_key, m_key))

    axes[1].set_title("D4: Kesin Optimuma Uzaklik (Optimality Gap %)")
    axes[1].set_xticks(x); axes[1].set_xticklabels([f"{n} Robot" for n in counts])
    axes[1].set_ylabel("Optimality Gap (%)")
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "d4_optimality_milp_boundary.png")
    plt.close(fig)


def plot_d5(df: pd.DataFrame) -> None:
    sub = df[df["suite"] == "D5"]
    if sub.empty:
        return
    policies = ["reactive", "proactive", "opportunistic"]
    colors = ["#ef4444", "#3b82f6", "#22c55e"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))

    metrics = [
        ("throughput_per_1000", "Uretkenlik (siparis / 1000t)"),
        ("energy_per_order_wh", "Birim Enerji (Wh / siparis)"),
        ("jain_fairness_index", "Adillik Indeksi (Jain)"),
    ]
    x = np.arange(len(policies))
    for ax, (col, title) in zip(axes, metrics):
        ms, cis = [], []
        for p in policies:
            m, ci = mean_ci95(sub[sub["label"] == p][col])
            ms.append(m); cis.append(ci)
        ax.bar(x, ms, yerr=cis, capsize=4, color=colors, alpha=0.88)
        ax.set_title(f"D5: {title}")
        ax.set_xticks(x); ax.set_xticklabels([p.title() for p in policies])

    fig.tight_layout()
    fig.savefig(FIG_DIR / "d5_charging_and_moo.png")
    plt.close(fig)


def plot_d6(df: pd.DataFrame) -> None:
    sub = df[df["suite"] == "D6"]
    if sub.empty:
        return
    modes = ["static_no_handover", "dynamic_handover_deadlock"]
    lbls = {"static_no_handover": "Statik (Devirsiz)", "dynamic_handover_deadlock": "Dinamik Devir + Deadlock"}
    colors = ["#f97316", "#10b981"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(len(modes))

    tp_m, tp_c, td_m, td_c = [], [], [], []
    for m_key in modes:
        g = sub[sub["label"] == m_key]
        m1, c1 = mean_ci95(g["throughput_per_1000"])
        m2, c2 = mean_ci95(g["mean_tardiness"])
        tp_m.append(m1); tp_c.append(c1)
        td_m.append(m2); td_c.append(c2)

    axes[0].bar(x, tp_m, yerr=tp_c, capsize=4, color=colors, alpha=0.88)
    axes[0].set_title("D6: Ariza Altinda Uretkenlik (%95 GA)")
    axes[0].set_ylabel("Throughput (siparis / 1000 tick)")
    axes[0].set_xticks(x); axes[0].set_xticklabels([lbls[m] for m in modes])

    axes[1].bar(x, td_m, yerr=td_c, capsize=4, color=colors, alpha=0.88)
    axes[1].set_title("D6: Ariza Altinda Ortalama Siparis Gecikmesi")
    axes[1].set_ylabel("Ortalama Gecikme (tick)")
    axes[1].set_xticks(x); axes[1].set_xticklabels([lbls[m] for m in modes])

    fig.tight_layout()
    fig.savefig(FIG_DIR / "d6_fault_resilience.png")
    plt.close(fig)


def analyze(db_path: Path) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = load_runs_df(db_path)
    if df.empty:
        print("[Analyze] Veritabaninda kayit bulunamadi.")
        return

    summary_df = build_summary_table(df)
    csv_path = RESULTS_DIR / "summary_d1_d6.csv"
    tex_path = RESULTS_DIR / "summary_tables.tex"
    summary_df.to_csv(csv_path, index=False)
    export_latex_tables(summary_df, tex_path)

    plot_d1(df)
    plot_d2(df)
    plot_d3(df)
    plot_d4(df)
    plot_d5(df)
    plot_d6(df)

    print(f"[Analyze] {len(df)} kosum analiz edildi.")
    print(f"  CSV  -> {csv_path}")
    print(f"  LaTeX-> {tex_path}")
    print(f"  Figs -> {FIG_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SQLite deney sonuclarini analiz eder ve grafik uretir.")
    parser.add_argument("--db", default=str(RESULTS_DIR / "experiments.db"), help="SQLite veritabani yolu")
    args = parser.parse_args()
    analyze(Path(args.db))
