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

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]] = None) -> "MOOWeights":
        if not cfg:
            return cls()
        moo_cfg = cfg.get("moo", cfg)
        return cls(
            w_makespan=float(moo_cfg.get("w_makespan", 0.30)),
            w_tardiness=float(moo_cfg.get("w_tardiness", 0.30)),
            w_energy_per_order=float(moo_cfg.get("w_energy_per_order", 0.25)),
            w_fairness=float(moo_cfg.get("w_fairness", 0.15)),
            ref_makespan=float(moo_cfg.get("ref_makespan", 200.0)),
            ref_tardiness=float(moo_cfg.get("ref_tardiness", 100.0)),
            ref_energy_per_order=float(moo_cfg.get("ref_energy_per_order", 25.0)),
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
        """
        w = self.weights
        makespan = float(metrics.get("makespan", 0.0)) / max(1e-6, w.ref_makespan)
        tardiness = float(metrics.get("total_tardiness", metrics.get("tardiness", 0.0))) / max(1e-6, w.ref_tardiness)
        energy_per_order = float(metrics.get("energy_per_order", 0.0)) / max(1e-6, w.ref_energy_per_order)
        fairness = float(metrics.get("jain_fairness_index", metrics.get("fairness", 1.0)))
        unfairness = max(0.0, 1.0 - min(1.0, fairness))
        return np.array([makespan, tardiness, energy_per_order, unfairness], dtype=float)

    def compute_weighted_score(self, metrics: Mapping[str, float]) -> float:
        """Agirlikli dogrusal skalerlestirme skoru (dusuk deger daha iyi)."""
        w = self.weights
        vec = self.normalize_objectives(metrics)
        weights_vec = np.array(
            [w.w_makespan, w.w_tardiness, w.w_energy_per_order, w.w_fairness],
            dtype=float,
        )
        return float(np.dot(vec, weights_vec))

    @staticmethod
    def epsilon_constraint_filter(
        candidates: Sequence[Mapping[str, float]],
        primary_key: str = "makespan",
        epsilons: Optional[Mapping[str, float]] = None,
    ) -> list[dict[str, float]]:
        """Epsilon-Constraint yontemi: verilen ust sinirlari asmayan cozumleri siralar."""
        epsilons = epsilons or {}
        feasible: list[dict[str, float]] = []
        for item in candidates:
            if all(float(item.get(k, 0.0)) <= limit for k, limit in epsilons.items()):
                feasible.append(dict(item))
        feasible.sort(key=lambda x: float(x.get(primary_key, float("inf"))))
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