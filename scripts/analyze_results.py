"""Rol 5: SQLite deney veritabanindan istatistiksel analiz (%95 GA), grafikler ve CSV/LaTeX tablolari uretir.

Kullanim:
    python -m scripts.analyze_results --db results/experiments.db
"""
from __future__ import annotations

import argparse
import math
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
    """Ortalama ve %95 t-dagilimi guven yarim-genisligini hesaplar; bos seride NaN dondurur."""
    clean = values.dropna().astype(float)
    n = len(clean)
    if n == 0:
        return float("nan"), float("nan")
    m = float(clean.mean())
    if n == 1:
        return m, 0.0
    se = float(clean.std(ddof=1)) / np.sqrt(n)
    h = float(se * stats.t.ppf(0.975, n - 1))
    return m, h


def _fmt(mean_val: float, ci_val: float, decimals: int = 2, scale: float = 1.0) -> str:
    if pd.isna(mean_val):
        return "--"
    m = float(mean_val) * scale
    c = 0.0 if pd.isna(ci_val) else float(ci_val) * scale
    return f"{m:.{decimals}f} $\\pm$ {c:.{decimals}f}"


def load_runs_df(db_path: Path) -> pd.DataFrame:
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query("SELECT * FROM runs", conn)
    if "uncompleted_tardiness" not in df.columns:
        df["uncompleted_tardiness"] = np.nan
    if "fault_fraction" not in df.columns:
        df["fault_fraction"] = np.nan
    return df


def build_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "throughput_per_1000",
        "makespan",
        "total_tardiness",
        "mean_tardiness",
        "uncompleted_tardiness",
        "wait_ratio",
        "energy_per_order_wh",
        "jain_fairness_index",
        "deadlock_count",
        "battery_depletion_count",
        "latency_p95_ms",
        "alloc_latency_p95_ms",
        "path_latency_p95_ms",
        "wall_time_s",
        "optimality_gap_pct",
        "recovery_ticks",
    ]
    rows: list[dict[str, Any]] = []
    # R5-3: order_rate (D1) ve fault_fraction (D6) ayri gruplanir, havuzlanmaz
    grouped = df.groupby(
        ["suite", "map_name", "num_robots", "order_rate", "fault_fraction", "label"],
        dropna=False,
    )
    for (suite, map_name, n_rob, order_rate, fault_frac, label), g in grouped:
        entry: dict[str, Any] = {
            "suite": suite,
            "map_name": map_name,
            "num_robots": int(n_rob) if pd.notna(n_rob) else 0,
            "order_rate": float(order_rate) if pd.notna(order_rate) else np.nan,
            "fault_fraction": float(fault_frac) if pd.notna(fault_frac) else np.nan,
            "label": label,
            "n_seeds": len(g),
            "n_recovered": int(g["recovery_ticks"].notna().sum()),
            "recovery_rate": round(float(g["recovery_ticks"].notna().mean()), 4),
            "timeout_rate": round(float(g["timeout_flag"].fillna(0).mean()), 4),
        }
        for col in metrics:
            m, ci = mean_ci95(g[col])
            entry[f"{col}_mean"] = round(m, 4) if not math.isnan(m) else np.nan
            entry[f"{col}_ci95"] = round(ci, 4) if not math.isnan(ci) else np.nan
        rows.append(entry)
    return pd.DataFrame(rows)


def export_latex_tables(summary_df: pd.DataFrame, tex_path: Path) -> None:
    """Her deney seti (D1-D6) icin kendi ilgili metrik sutunlariyla LaTeX tablosu uretir."""
    lines = [
        "% Otomatik uretilmis D1-D6 deney ozet tablolari (Ortalama +/- %95 Guven Araligi)",
        "% Kaynak: results/experiments.db -> scripts/analyze_results.py",
        "",
    ]

    # D1
    d1 = summary_df[summary_df["suite"] == "D1"]
    if not d1.empty:
        lines.extend([
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{D1: En Kisa Yol Yanilgisi — Harita ve Siparis Yogunlugu Bazli Ozet (\%95 GA)}",
            r"\begin{tabular}{lcccc}",
            r"\hline",
            r"Harita / Hiz / Planlayici & Throughput & Bekleme (\%) & Wh/Siparis & p95 (ms) \\",
            r"\hline",
        ])
        for _, r in d1.iterrows():
            mp = str(r["map_name"]).replace("_", r"\_")
            lbl = str(r["label"]).replace("_", r"\_")
            rate = f"{r['order_rate']:.2f}" if pd.notna(r["order_rate"]) else "--"
            lines.append(
                f"{mp} ($\\lambda={rate}$, {lbl}) & "
                f"{_fmt(r['throughput_per_1000_mean'], r['throughput_per_1000_ci95'], 1)} & "
                f"{_fmt(r['wait_ratio_mean'], r['wait_ratio_ci95'], 1, 100.0)} & "
                f"{_fmt(r['energy_per_order_wh_mean'], r['energy_per_order_wh_ci95'], 1)} & "
                f"{_fmt(r['path_latency_p95_ms_mean'], r['path_latency_p95_ms_ci95'], 2)} \\\\"
            )
        lines.extend([r"\hline", r"\end{tabular}", r"\end{table}", ""])

    # D2
    d2 = summary_df[summary_df["suite"] == "D2"]
    if not d2.empty:
        lines.extend([
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{D2: Olceklenebilirlik ve Merkezi Planlama Darbogazi (\%95 GA)}",
            r"\begin{tabular}{lcccc}",
            r"\hline",
            r"Yontem (Robot) & Rota p95 (ms) & Atama p95 (ms) & Throughput & Bekleme (\%) \\",
            r"\hline",
        ])
        for _, r in d2.iterrows():
            lbl = str(r["label"]).replace("_", r"\_")
            lines.append(
                f"{lbl} ($n={int(r['num_robots'])}$) & "
                f"{_fmt(r['path_latency_p95_ms_mean'], r['path_latency_p95_ms_ci95'], 2)} & "
                f"{_fmt(r['alloc_latency_p95_ms_mean'], r['alloc_latency_p95_ms_ci95'], 2)} & "
                f"{_fmt(r['throughput_per_1000_mean'], r['throughput_per_1000_ci95'], 1)} & "
                f"{_fmt(r['wait_ratio_mean'], r['wait_ratio_ci95'], 1, 100.0)} \\\\"
            )
        lines.extend([r"\hline", r"\end{tabular}", r"\end{table}", ""])

    # D3
    d3 = summary_df[summary_df["suite"] == "D3"]
    if not d3.empty:
        lines.extend([
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{D3: Butunlesik (Coupled) vs Hiyerarsik (Decoupled) Mimari (\%95 GA)}",
            r"\begin{tabular}{lcccc}",
            r"\hline",
            r"Mimari (Robot) & Throughput & Bekleme (\%) & Ort. Gecikme & Toplam p95 (ms) \\",
            r"\hline",
        ])
        for _, r in d3.iterrows():
            lbl = str(r["label"]).replace("_", r"\_")
            lines.append(
                f"{lbl} ($n={int(r['num_robots'])}$) & "
                f"{_fmt(r['throughput_per_1000_mean'], r['throughput_per_1000_ci95'], 1)} & "
                f"{_fmt(r['wait_ratio_mean'], r['wait_ratio_ci95'], 1, 100.0)} & "
                f"{_fmt(r['mean_tardiness_mean'], r['mean_tardiness_ci95'], 2)} & "
                f"{_fmt(r['latency_p95_ms_mean'], r['latency_p95_ms_ci95'], 2)} \\\\"
            )
        lines.extend([r"\hline", r"\end{tabular}", r"\end{table}", ""])

    # D4
    d4 = summary_df[summary_df["suite"] == "D4"]
    if not d4.empty:
        lines.extend([
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{D4: Optimalite ve CP-SAT/MILP Siniri (\%95 GA)}",
            r"\begin{tabular}{lcccc}",
            r"\hline",
            r"Yontem (Robot, Siparis) & Cozum Suresi (s) & Makespan & Opt. Gap (\%) & Timeout (\%) \\",
            r"\hline",
        ])
        for _, r in d4.iterrows():
            lbl = str(r["label"]).replace("_", r"\_")
            n_ord = int(r["order_rate"]) if pd.notna(r["order_rate"]) else 0
            lines.append(
                f"{lbl} ($R={int(r['num_robots'])}, O={n_ord}$) & "
                f"{_fmt(r['wall_time_s_mean'], r['wall_time_s_ci95'], 3)} & "
                f"{_fmt(r['makespan_mean'], r['makespan_ci95'], 1)} & "
                f"{_fmt(r['optimality_gap_pct_mean'], r['optimality_gap_pct_ci95'], 2)} & "
                f"{r['timeout_rate']*100:.0f}\\% \\\\"
            )
        lines.extend([r"\hline", r"\end{tabular}", r"\end{table}", ""])

    # D5
    d5 = summary_df[summary_df["suite"] == "D5"]
    if not d5.empty:
        lines.extend([
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{D5: Enerji ve Sarj Politikalari Karsilastirmasi (\%95 GA)}",
            r"\begin{tabular}{lcccc}",
            r"\hline",
            r"Sarj Politikasi & Throughput & Wh/Siparis & Jain Adilligi & Pil Tukenmesi \\",
            r"\hline",
        ])
        for _, r in d5.iterrows():
            lbl = str(r["label"]).replace("_", r"\_")
            lines.append(
                f"{lbl} & "
                f"{_fmt(r['throughput_per_1000_mean'], r['throughput_per_1000_ci95'], 1)} & "
                f"{_fmt(r['energy_per_order_wh_mean'], r['energy_per_order_wh_ci95'], 1)} & "
                f"{_fmt(r['jain_fairness_index_mean'], r['jain_fairness_index_ci95'], 3)} & "
                f"{_fmt(r['battery_depletion_count_mean'], r['battery_depletion_count_ci95'], 2)} \\\\"
            )
        lines.extend([r"\hline", r"\end{tabular}", r"\end{table}", ""])

    # D6
    d6 = summary_df[summary_df["suite"] == "D6"]
    if not d6.empty:
        lines.extend([
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{D6: Ariza ve Gecikme Dayanikliligi — Ariza Orani Bazli (\%95 GA)}",
            r"\begin{tabular}{lcccc}",
            r"\hline",
            r"Mod (Ariza \%) & Throughput & Tamamlanmayan Gecikme & Kurtarma Orani & Kurtarma (tick) \\",
            r"\hline",
        ])
        for _, r in d6.iterrows():
            lbl = str(r["label"]).replace("_", r"\_")
            ff = f"{r['fault_fraction']*100:.0f}\\%" if pd.notna(r["fault_fraction"]) else "--"
            lines.append(
                f"{lbl} ({ff}) & "
                f"{_fmt(r['throughput_per_1000_mean'], r['throughput_per_1000_ci95'], 1)} & "
                f"{_fmt(r['uncompleted_tardiness_mean'], r['uncompleted_tardiness_ci95'], 1)} & "
                f"{r['recovery_rate']*100:.0f}\\% ({int(r['n_recovered'])}/{int(r['n_seeds'])}) & "
                f"{_fmt(r['recovery_ticks_mean'], r['recovery_ticks_ci95'], 1)} \\\\"
            )
        lines.extend([r"\hline", r"\end{tabular}", r"\end{table}", ""])

    tex_path.write_text("\n".join(lines), encoding="utf-8")


def _clamped_yerr(means: list[float], cis: list[float]) -> list[list[float]]:
    """Alt hata cubugunun 0'in altina dusmesini engeller."""
    lower = [min(m, c) if (not math.isnan(m) and not math.isnan(c)) else 0.0 for m, c in zip(means, cis)]
    upper = [c if not math.isnan(c) else 0.0 for c in cis]
    return [lower, upper]


def plot_d1(df: pd.DataFrame) -> None:
    sub = df[df["suite"] == "D1"]
    if sub.empty:
        return
    # Orta siparis yogunlugunu (0.30, yoksa ilk degeri) cizerek havuzlama yapmadan temiz kiyasla
    rates = sorted(sub["order_rate"].dropna().unique())
    target_rate = 0.30 if 0.30 in rates else rates[0]
    sub_r = sub[sub["order_rate"] == target_rate]

    maps = sorted(sub_r["map_name"].unique())
    planners = ["independent_astar", "prioritized_st_astar", "congestion_astar"]
    colors = ["#ef4444", "#3b82f6", "#22c55e"]
    labels = ["Independent A*", "Prioritized ST-A*", "Congestion-Aware ST-A*"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(maps))
    width = 0.25

    for idx, (pl, col, lbl) in enumerate(zip(planners, colors, labels)):
        tp_m, tp_ci, wr_m, wr_ci = [], [], [], []
        for mp in maps:
            g = sub_r[(sub_r["map_name"] == mp) & (sub_r["label"] == pl)]
            m1, c1 = mean_ci95(g["throughput_per_1000"])
            m2, c2 = mean_ci95(g["wait_ratio"] * 100.0)
            tp_m.append(0.0 if math.isnan(m1) else m1)
            tp_ci.append(0.0 if math.isnan(c1) else c1)
            wr_m.append(0.0 if math.isnan(m2) else m2)
            wr_ci.append(0.0 if math.isnan(c2) else c2)
        offset = (idx - 1) * width
        axes[0].bar(x + offset, tp_m, width, yerr=_clamped_yerr(tp_m, tp_ci), capsize=3, label=lbl, color=col, alpha=0.88)
        axes[1].bar(x + offset, wr_m, width, yerr=_clamped_yerr(wr_m, wr_ci), capsize=3, label=lbl, color=col, alpha=0.88)

    short_maps = [m.replace("_", "\n") for m in maps]
    axes[0].set_title(f"D1: Topolojiye Gore Uretkenlik (rate={target_rate}, %95 GA)")
    axes[0].set_ylabel("Throughput (siparis / 1000 tick)")
    axes[0].set_xticks(x); axes[0].set_xticklabels(short_maps, fontsize=8.5)
    axes[0].legend(fontsize=8.5)

    axes[1].set_title(f"D1: Topolojiye Gore Bekleme / Tikaniklik (rate={target_rate})")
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
            ys.append(max(0.01, m) if not math.isnan(m) else np.nan)
            cis.append(0.0 if math.isnan(ci) else ci)
        axes[0].errorbar(xs, ys, yerr=cis, marker="o", capsize=3, linewidth=2, label=m_name.upper())

    axes[0].set_yscale("log")
    axes[0].set_title("D2: MAPF Rota Planlama Gecikmesi (p95, Log Olcek)")
    axes[0].set_xlabel("Robot Sayisi")
    axes[0].set_ylabel("Rota Planlama p95 (ms / tick)")
    axes[0].legend(fontsize=8.5)

    # pibt (hungarian) vs hungarian_vs_cbba__cbba (cbba)
    alloc_methods = [
        ("pibt", "Macar (Hungarian + PIBT)"),
        ("hungarian_vs_cbba__cbba", "Dagitik CBBA (+ PIBT)"),
    ]
    for m_key, m_lbl in alloc_methods:
        g = sub[sub["label"] == m_key]
        if g.empty:
            continue
        xs = sorted(g["num_robots"].unique())
        ys, cis = [], []
        for n in xs:
            m, ci = mean_ci95(g[g["num_robots"] == n]["alloc_latency_p95_ms"])
            ys.append(m); cis.append(0.0 if math.isnan(ci) else ci)
        axes[1].errorbar(xs, ys, yerr=cis, marker="s", capsize=3, linewidth=2, label=m_lbl)

    axes[1].set_title("D2: Gorev Dagitim Olceklenmesi (Hungarian vs CBBA)")
    axes[1].set_xlabel("Robot Sayisi")
    axes[1].set_ylabel("Atama p95 (ms / tick)")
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
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.7))
    x = np.arange(len(counts))
    w = 0.8 / max(1, len(archs))

    for idx, arch in enumerate(archs):
        tp_m, tp_c, wr_m, wr_c = [], [], [], []
        for n in counts:
            g = sub[(sub["label"] == arch) & (sub["num_robots"] == n)]
            m1, c1 = mean_ci95(g["throughput_per_1000"])
            m2, c2 = mean_ci95(g["wait_ratio"] * 100.0)
            tp_m.append(0.0 if math.isnan(m1) else m1)
            tp_c.append(0.0 if math.isnan(c1) else c1)
            wr_m.append(0.0 if math.isnan(m2) else m2)
            wr_c.append(0.0 if math.isnan(c2) else c2)
        off = (idx - (len(archs) - 1) / 2.0) * w
        axes[0].bar(x + off, tp_m, w, yerr=_clamped_yerr(tp_m, tp_c), capsize=3, label=arch)
        axes[1].bar(x + off, wr_m, w, yerr=_clamped_yerr(wr_m, wr_c), capsize=3, label=arch)

    axes[0].set_title("D3: Butunlesik vs Hiyerarsik — Uretkenlik (%95 GA)")
    axes[0].set_xticks(x); axes[0].set_xticklabels([f"{n} Robot" for n in counts])
    axes[0].set_ylabel("Throughput (siparis / 1000 tick)")
    axes[0].legend(fontsize=7.5)

    axes[1].set_title("D3: Butunlesik vs Hiyerarsik — Tikaniklik Orani")
    axes[1].set_xticks(x); axes[1].set_xticklabels([f"{n} Robot" for n in counts])
    axes[1].set_ylabel("Bekleme Orani (%)")
    axes[1].legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "d3_coupled_vs_decoupled.png")
    plt.close(fig)


def plot_d4(df: pd.DataFrame) -> None:
    sub = df[df["suite"] == "D4"]
    if sub.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.7))
    methods = ["exact_cp_sat", "jss_sa", "hungarian_ecbs"]
    lbls = {
        "exact_cp_sat": "Exact CP-SAT",
        "jss_sa": "JSS Simulated Annealing",
        "hungarian_ecbs": "Online Hungarian+ECBS",
    }

    for m_key in methods:
        g = sub[sub["label"] == m_key]
        if g.empty:
            continue
        xs = sorted(g["num_robots"].unique())
        ys, cis = [], []
        for n in xs:
            m, ci = mean_ci95(g[g["num_robots"] == n]["wall_time_s"])
            ys.append(max(1e-4, m) if not math.isnan(m) else np.nan)
            cis.append(0.0 if math.isnan(ci) else ci)
        axes[0].errorbar(xs, ys, yerr=cis, marker="o", capsize=3, linewidth=2, label=lbls.get(m_key, m_key))

    axes[0].set_yscale("log")
    axes[0].set_title("D4: Problem Boyutuna Gore Cozum Suresi (Log)")
    axes[0].set_xlabel("Robot Sayisi (Artan Siparis ile)")
    axes[0].set_ylabel("Cozum Suresi (saniye)")
    axes[0].legend(fontsize=8.5)

    # Sag panel: Makespan kiyaslamasi (yalnizca gecerli/non-NULL cozumler)
    counts = sorted(sub["num_robots"].unique())
    x = np.arange(len(counts))
    w = 0.25
    for idx, m_key in enumerate(methods):
        g = sub[sub["label"] == m_key]
        ys, cis = [], []
        for n in counts:
            m, ci = mean_ci95(g[g["num_robots"] == n]["makespan"])
            ys.append(m)
            cis.append(0.0 if math.isnan(ci) else ci)
        off = (idx - 1) * w
        valid_x = [xi + off for xi, yi in zip(x, ys) if not math.isnan(yi)]
        valid_y = [yi for yi in ys if not math.isnan(yi)]
        valid_c = [ci for yi, ci in zip(ys, cis) if not math.isnan(yi)]
        if valid_x:
            axes[1].bar(valid_x, valid_y, w, yerr=_clamped_yerr(valid_y, valid_c), capsize=3, label=lbls.get(m_key, m_key))

    axes[1].set_title("D4: Gecerli Cozumlerde Makespan (Timeout=Bos)")
    axes[1].set_xticks(x); axes[1].set_xticklabels([f"{n} Robot" for n in counts])
    axes[1].set_ylabel("Makespan (tick)")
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
            ms.append(0.0 if math.isnan(m) else m)
            cis.append(0.0 if math.isnan(ci) else ci)
        ax.bar(x, ms, yerr=_clamped_yerr(ms, cis), capsize=4, color=colors, alpha=0.88)
        ax.set_title(f"D5: {title}")
        ax.set_xticks(x); ax.set_xticklabels([p.title() for p in policies])

    fig.tight_layout()
    fig.savefig(FIG_DIR / "d5_charging_and_moo.png")
    plt.close(fig)


def plot_d6(df: pd.DataFrame) -> None:
    sub = df[df["suite"] == "D6"]
    if sub.empty:
        return
    modes = [
        m for m in ["static_no_handover", "static_deadlock_only", "dynamic_handover_deadlock"]
        if m in set(sub["label"].unique())
    ]
    lbls = {
        "static_no_handover": "Statik (Devirsiz, DL=Off)",
        "static_deadlock_only": "Kontrol (Devirsiz, DL=On)",
        "dynamic_handover_deadlock": "Dinamik Devir + DL=On",
    }
    colors = ["#ef4444", "#f59e0b", "#10b981"]
    fracs = sorted(sub["fault_fraction"].dropna().unique())
    if not fracs:
        fracs = [0.25]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7))
    x = np.arange(len(fracs))
    w = 0.8 / max(1, len(modes))

    for idx, m_key in enumerate(modes):
        tp_m, tp_c, ut_m, ut_c = [], [], [], []
        for ff in fracs:
            g = sub[(sub["label"] == m_key) & (sub["fault_fraction"] == ff)]
            m1, c1 = mean_ci95(g["throughput_per_1000"])
            total_plus_uncomp = g["total_tardiness"].fillna(0.0) + g["uncompleted_tardiness"].fillna(0.0)
            m2, c2 = mean_ci95(total_plus_uncomp)
            tp_m.append(0.0 if math.isnan(m1) else m1)
            tp_c.append(0.0 if math.isnan(c1) else c1)
            ut_m.append(0.0 if math.isnan(m2) else m2)
            ut_c.append(0.0 if math.isnan(c2) else c2)
        off = (idx - (len(modes) - 1) / 2.0) * w
        col = colors[idx % len(colors)]
        axes[0].bar(x + off, tp_m, w, yerr=_clamped_yerr(tp_m, tp_c), capsize=3, label=lbls[m_key], color=col, alpha=0.88)
        axes[1].bar(x + off, ut_m, w, yerr=_clamped_yerr(ut_m, ut_c), capsize=3, label=lbls[m_key], color=col, alpha=0.88)

    frac_labels = [f"%{int(round(ff * 100))} Ariza" for ff in fracs]
    axes[0].set_title("D6: Ariza Oranina Gore Uretkenlik (%95 GA)")
    axes[0].set_ylabel("Throughput (siparis / 1000 tick)")
    axes[0].set_xticks(x); axes[0].set_xticklabels(frac_labels)
    axes[0].legend(fontsize=8)

    axes[1].set_title("D6: Toplam + Tamamlanmayan Siparis Gecikmesi")
    axes[1].set_ylabel("Toplam Gecikme Yuku (tick)")
    axes[1].set_xticks(x); axes[1].set_xticklabels(frac_labels)
    axes[1].legend(fontsize=8)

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
