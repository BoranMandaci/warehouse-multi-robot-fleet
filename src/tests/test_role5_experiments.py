"""Rol 5 paralel deney motoru ve SQLite veritabani dogrulama testleri."""
from __future__ import annotations

from pathlib import Path
import sqlite3

from simulation.run_experiments import run_experiments


def test_fast_d1_to_d6_populates_sqlite_tables(tmp_path: Path) -> None:
    db_path = tmp_path / "test_experiments.db"
    run_experiments(
        suites=["D1", "D2", "D3", "D4", "D5", "D6"],
        db_path=db_path,
        workers=2,
        fast_mode=True,
    )
    assert db_path.exists()

    with sqlite3.connect(db_path) as conn:
        suites = {row[0] for row in conn.execute("SELECT DISTINCT suite FROM runs")}
        assert suites == {"D1", "D2", "D3", "D4", "D5", "D6"}

        n_runs = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        n_ts = conn.execute("SELECT COUNT(*) FROM metrics_timeseries").fetchone()[0]
        n_orders = conn.execute("SELECT COUNT(*) FROM orders_log").fetchone()[0]
        n_events = conn.execute("SELECT COUNT(*) FROM decision_events").fetchone()[0]

        assert n_runs >= 10
        assert n_ts > 0
        assert n_orders > 0
        assert n_events > 0


def test_experiment_runner_is_deterministic(tmp_path: Path) -> None:
    db1 = tmp_path / "det1.db"
    db2 = tmp_path / "det2.db"
    run_experiments(suites=["D5"], db_path=db1, workers=1, fast_mode=True)
    run_experiments(suites=["D5"], db_path=db2, workers=1, fast_mode=True)

    query = """
        SELECT run_id, completed_orders, makespan, total_tardiness,
               wait_ratio, total_distance, total_energy_wh, jain_fairness_index
        FROM runs ORDER BY run_id
    """
    with sqlite3.connect(db1) as c1, sqlite3.connect(db2) as c2:
        rows1 = c1.execute(query).fetchall()
        rows2 = c2.execute(query).fetchall()
    assert len(rows1) == 3
    assert rows1 == rows2


def test_analyze_results_generates_summary_and_latex(tmp_path: Path) -> None:
    from scripts.analyze_results import build_summary_table, export_latex_tables, load_runs_df

    db_path = tmp_path / "ana.db"
    run_experiments(suites=["D5"], db_path=db_path, workers=1, fast_mode=True)
    df = load_runs_df(db_path)
    summary = build_summary_table(df)
    assert not summary.empty
    assert "throughput_per_1000_mean" in summary.columns
    assert "throughput_per_1000_ci95" in summary.columns

    tex_path = tmp_path / "tables.tex"
    export_latex_tables(summary, tex_path)
    assert tex_path.exists()
    assert r"\begin{table}" in tex_path.read_text(encoding="utf-8")


def test_mean_ci95_returns_nan_for_all_null_series() -> None:
    import math
    import pandas as pd
    from scripts.analyze_results import mean_ci95

    m, ci = mean_ci95(pd.Series([None, None, None], dtype=float))
    assert math.isnan(m) and math.isnan(ci)


