from __future__ import annotations

from typing import List, Tuple

import numpy as np

from models import McdaResult, PlanResult


class FuzzyMcdaSelector:
    """Багатокритеріальний вибір альтернатив на основі нечіткого відношення переваги (Q1, Q2)."""

    @staticmethod
    def _build_preference_matrix(norm_values: np.ndarray) -> np.ndarray:
        k = len(norm_values)
        mat = np.ones((k, k), dtype=float)
        for i in range(k):
            for j in range(k):
                if norm_values[i] < norm_values[j]:
                    mat[i, j] = 1.0 - float(norm_values[j] - norm_values[i])
        return mat

    @staticmethod
    def _non_dominated_degrees(q_mat: np.ndarray) -> np.ndarray:
        q_strict = np.maximum(0.0, q_mat - q_mat.T)
        return 1.0 - np.max(q_strict, axis=0)

    def evaluate(
        self,
        pareto_front: List[PlanResult],
        weights: Tuple[float, float] = (0.5, 0.5),
    ) -> McdaResult:
        k = len(pareto_front)
        if k == 1:
            return McdaResult(
                r1=[[1.0]],
                r2=[[1.0]],
                q1=[[1.0]],
                q2=[[1.0]],
                nd_q1=[1.0],
                nd_q2=[1.0],
                mu_nd=[1.0],
                best_indices=[0],
                selected_idx=0,
            )

        f1 = np.array([p.kits for p in pareto_front], dtype=float)
        f2 = np.array([p.total_value for p in pareto_front], dtype=float)

        f1_norm = (f1 - f1.min()) / (f1.max() - f1.min()) if f1.max() > f1.min() else np.ones(k)
        f2_norm = (f2 - f2.min()) / (f2.max() - f2.min()) if f2.max() > f2.min() else np.ones(k)

        r1 = self._build_preference_matrix(f1_norm)
        r2 = self._build_preference_matrix(f2_norm)

        q1 = np.minimum(r1, r2)
        q2 = weights[0] * r1 + weights[1] * r2

        nd1 = self._non_dominated_degrees(q1)
        nd2 = self._non_dominated_degrees(q2)
        mu_nd = np.minimum(nd1, nd2)

        max_nd = float(np.max(mu_nd))
        best_indices = [i for i, val in enumerate(mu_nd) if abs(float(val) - max_nd) <= 1e-6]

        # Якщо ч.н.д. альтернатив кілька (еквівалентний лінійний Парето-фронт),
        # обираємо компромісну точку з найбільшою зваженою нормованою корисністю
        weighted_score = weights[0] * f1_norm + weights[1] * f2_norm
        selected_idx = max(best_indices, key=lambda idx: (round(float(weighted_score[idx]), 6), pareto_front[idx].kits))

        return McdaResult(
            r1=np.round(r1, 4).tolist(),
            r2=np.round(r2, 4).tolist(),
            q1=np.round(q1, 4).tolist(),
            q2=np.round(q2, 4).tolist(),
            nd_q1=np.round(nd1, 4).tolist(),
            nd_q2=np.round(nd2, 4).tolist(),
            mu_nd=np.round(mu_nd, 4).tolist(),
            best_indices=best_indices,
            selected_idx=selected_idx,
        )