from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np


@dataclass
class MOOWeights:
    """YAML uzerinden okunan cok amacli optimizasyon agirliklari ve referans olcekleri."""
    w_makespan: float = 0.30
    w_tardiness: float = 0.30
    w_energy_per_order: float = 0.25
    w_fairness: float = 0.15
    ref_makespan: float = 200.0
    ref_tardiness: float = 100.0
    ref_energy_per_order: float = 25.0
    w_uncompleted: float = 1.0
    battery_capacity_wh: float = 500.0

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]] = None) -> "MOOWeights":
        if not cfg:
            return cls()
        moo_cfg = cfg.get("moo", cfg)
        engine_cfg = cfg.get("engine", {}) if isinstance(cfg, Mapping) else {}
        energy_cfg = cfg.get("energy", {}) if isinstance(cfg, Mapping) else {}
        cap_wh = moo_cfg.get(
            "battery_capacity_wh",
            energy_cfg.get("battery_capacity_wh", engine_cfg.get("battery_capacity_wh", 500.0)),
        )
        return cls(
            w_makespan=float(moo_cfg.get("w_makespan", 0.30)),
            w_tardiness=float(moo_cfg.get("w_tardiness", 0.30)),
            w_energy_per_order=float(moo_cfg.get("w_energy_per_order", 0.25)),
            w_fairness=float(moo_cfg.get("w_fairness", 0.15)),
            ref_makespan=float(moo_cfg.get("ref_makespan", 200.0)),
            ref_tardiness=float(moo_cfg.get("ref_tardiness", 100.0)),
            ref_energy_per_order=float(moo_cfg.get("ref_energy_per_order", 25.0)),
            w_uncompleted=float(moo_cfg.get("w_uncompleted", 1.0)),
            battery_capacity_wh=float(cap_wh),
        )


class MOOOptimizer:
    """Cok Amacli Optimizasyon (Agirlikli Skalerlestirme, Epsilon-Constraint ve NSGA-II Pareto)."""

    def __init__(self, weights: Optional[MOOWeights] = None) -> None:
        self.weights = weights or MOOWeights()

    @staticmethod
    def compute_jains_fairness(workloads: Sequence[float]) -> float:
        """Jain's Fairness Index: J(x) = (sum(x_i))^2 / (n * sum(x_i^2)) in [1/n, 1.0].

        Konvansiyon: Tum is yukleri sifirsa MOO adillik cezasi (1 - J) uretmemesi icin
        esitlik degeri ``1.0`` dondurulur (motor KPI ozetindeki ``0.0`` bos-filo degerinden
        bilincli olarak farklidir).
        """
        n = len(workloads)
        if n == 0:
            return 1.0
        arr = np.asarray(workloads, dtype=float)
        denom = n * float(np.sum(arr ** 2))
        if denom <= 1e-12:
            return 1.0
        return float((np.sum(arr) ** 2) / denom)

    def normalize_objectives(self, metrics: Mapping[str, float]) -> np.ndarray:
        """4 amaci minimize edilecek [0, 1+] bandina normalize eder:
        [makespan_norm, tardiness_norm, energy_per_order_norm, unfairness (1 - J)]

        ``energy_per_order`` / ``energy_per_order_pct`` (% SoC) veya
        ``energy_per_order_wh`` (Wh) alanlarinin her ikisini de destekler.
        """
        w = self.weights
        makespan = float(metrics.get("makespan", 0.0)) / max(1e-6, w.ref_makespan)
        total_tard = float(metrics.get("total_tardiness", metrics.get("tardiness", 0.0)))
        uncompleted_tard = max(0.0, float(metrics.get("uncompleted_tardiness", 0.0)))
        tardiness = (total_tard + uncompleted_tard) / max(1e-6, w.ref_tardiness)

        if "energy_per_order" in metrics and metrics["energy_per_order"] is not None:
            energy_pct = float(metrics["energy_per_order"])
        elif "energy_per_order_pct" in metrics and metrics["energy_per_order_pct"] is not None:
            energy_pct = float(metrics["energy_per_order_pct"])
        elif "energy_per_order_wh" in metrics and metrics["energy_per_order_wh"] is not None:
            energy_pct = (float(metrics["energy_per_order_wh"]) / max(1e-6, w.battery_capacity_wh)) * 100.0
        else:
            energy_pct = 0.0
        energy_per_order = energy_pct / max(1e-6, w.ref_energy_per_order)

        fairness = float(metrics.get("jain_fairness_index", metrics.get("fairness", 1.0)))
        unfairness = max(0.0, 1.0 - min(1.0, fairness))
        return np.array([makespan, tardiness, energy_per_order, unfairness], dtype=float)

    def compute_weighted_score(self, metrics: Mapping[str, float]) -> float:
        """Agirlikli dogrusal skalerlestirme skoru (dusuk deger daha iyi).

        Siparis tamamlama orani (``completed_orders`` / ``total_orders``) ve
        ``uncompleted_tardiness`` dikkate alinarak 0-siparis veya kilitli kosular
        cezalandirilir.
        """
        w = self.weights
        vec = self.normalize_objectives(metrics)
        weights_vec = np.array(
            [w.w_makespan, w.w_tardiness, w.w_energy_per_order, w.w_fairness],
            dtype=float,
        )
        base_score = float(np.dot(vec, weights_vec))

        uncompleted_ratio = 0.0
        if "total_orders" in metrics and metrics["total_orders"] is not None:
            total_orders = float(metrics["total_orders"])
            if total_orders > 0.0:
                completed_orders = max(0.0, float(metrics.get("completed_orders", 0.0)))
                uncompleted_ratio = max(0.0, 1.0 - min(1.0, completed_orders / total_orders))
        elif "completed_orders" in metrics and metrics["completed_orders"] is not None:
            if float(metrics["completed_orders"]) <= 0.0:
                uncompleted_ratio = 1.0

        return base_score + w.w_uncompleted * uncompleted_ratio

    @staticmethod
    def epsilon_constraint_filter(
        candidates: Sequence[Mapping[str, float]],
        primary_key: str = "makespan",
        epsilons: Optional[Mapping[str, float]] = None,
        min_bounds: Optional[Mapping[str, float]] = None,
        maximize_primary: bool = False,
    ) -> list[dict[str, float]]:
        """Epsilon-Constraint yontemi: ust (<=) ve alt (>=) sinir kisitlarini saglayan cozumleri siralar."""
        epsilons = epsilons or {}
        min_bounds = min_bounds or {}
        feasible: list[dict[str, float]] = []
        for item in candidates:
            ok = True
            for k, limit in epsilons.items():
                val = item.get(k)
                if val is None or not np.isfinite(float(val)) or float(val) > limit:
                    ok = False
                    break
            if not ok:
                continue
            for k, limit in min_bounds.items():
                val = item.get(k)
                if val is None or not np.isfinite(float(val)) or float(val) < limit:
                    ok = False
                    break
            if ok:
                feasible.append(dict(item))
        feasible.sort(
            key=lambda x: float(x.get(primary_key, float("-inf") if maximize_primary else float("inf"))),
            reverse=maximize_primary,
        )
        return feasible

    @staticmethod
    def extract_pareto_front(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Verilen (N, M) minimizasyon amac matrisinden baskin olmayan (non-dominated) cozumleri cikarir."""
        pts = np.asarray(points, dtype=float)
        if pts.size == 0:
            return pts, np.array([], dtype=int)

        n = pts.shape[0]
        is_efficient = np.ones(n, dtype=bool)
        for i in range(n):
            if not is_efficient[i]:
                continue
            # Herhangi bir baska nokta i'yi tum hedeflerde <= ve en az birinde < ile bastiriyor mu?
            dominated_by_other = np.any(
                np.all(pts <= pts[i], axis=1) & np.any(pts < pts[i], axis=1)
            )
            if dominated_by_other:
                is_efficient[i] = False

        indices = np.where(is_efficient)[0]
        return pts[indices], indices

    def run_nsga2(
        self,
        evaluate_fn: Callable[[np.ndarray], np.ndarray],
        n_var: int,
        n_obj: int,
        xl: Sequence[float],
        xu: Sequence[float],
        pop_size: int = 24,
        n_gen: int = 20,
        seed: int = 42,
    ) -> dict[str, np.ndarray]:
        """pymoo kullanarak NSGA-II cok amacli Pareto cephesi optimizasyonu calistirir."""
        from pymoo.algorithms.moo.nsga2 import NSGA2
        from pymoo.core.problem import ElementwiseProblem
        from pymoo.optimize import minimize

        class _FleetMOOProblem(ElementwiseProblem):
            def __init__(self) -> None:
                super().__init__(
                    n_var=n_var,
                    n_obj=n_obj,
                    xl=np.asarray(xl, dtype=float),
                    xu=np.asarray(xu, dtype=float),
                )

            def _evaluate(self, x: np.ndarray, out: dict[str, Any], *args: Any, **kwargs: Any) -> None:
                out["F"] = np.asarray(evaluate_fn(x), dtype=float)

        problem = _FleetMOOProblem()
        algorithm = NSGA2(pop_size=pop_size)
        res = minimize(
            problem,
            algorithm,
            ("n_gen", n_gen),
            seed=seed,
            verbose=False,
        )
        return {
            "pareto_X": np.asarray(res.X, dtype=float),
            "pareto_F": np.asarray(res.F, dtype=float),
        }