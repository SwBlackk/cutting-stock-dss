from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from models import CuttingPattern, CuttingProblemData, PlanResult, ScenarioResult


class CuttingStockSolver:
    """Обчислювальне ядро: генерація способів розкрою, ЦЛП, НМП та аналіз чутливості."""

    @staticmethod
    def generate_patterns(
        stock_length: float,
        part_lengths: List[float],
        part_values: List[float],
        batch_idx: int,
    ) -> List[CuttingPattern]:
        min_t = min(part_lengths)
        if stock_length < min_t - 1e-9:
            return []

        num_parts = len(part_lengths)
        raw: List[Tuple[int, ...]] = []

        def backtrack(idx: int, remaining: float, current: List[int]) -> None:
            if idx == num_parts - 1:
                cnt = int(math.floor(remaining / part_lengths[idx] + 1e-9))
                rem_after = remaining - cnt * part_lengths[idx]
                if rem_after < min_t - 1e-9:
                    raw.append(tuple(current + [cnt]))
                return
            max_cnt = int(math.floor(remaining / part_lengths[idx] + 1e-9))
            for cnt in range(max_cnt, -1, -1):
                backtrack(idx + 1, remaining - cnt * part_lengths[idx], current + [cnt])

        backtrack(0, stock_length, [])
        patterns: List[CuttingPattern] = []
        for j, counts in enumerate(raw, start=1):
            used = sum(c * t for c, t in zip(counts, part_lengths))
            waste = round(max(0.0, stock_length - used), 6)
            val = round(sum(c * v for c, v in zip(counts, part_values)), 6)
            patterns.append(
                CuttingPattern(batch_idx=batch_idx, pattern_idx=j, counts=counts, waste=waste, value=val)
            )
        return patterns

    @staticmethod
    def compute_alpha_cuts(
        data: CuttingProblemData,
        alpha_level: Optional[float] = None,
    ) -> Tuple[List[float], List[float], List[float], List[float]]:
        a0 = data.alpha_level if alpha_level is None else alpha_level
        rel_shift = math.sqrt((1.0 - a0) / a0)
        alpha_minus = [max(0.0, ab * (1.0 - rel_shift)) for ab in data.fuzzy_alpha_bar]
        alpha_plus = [ab * (1.0 + rel_shift) for ab in data.fuzzy_alpha_bar]

        c_shift = math.sqrt(2.0 * math.log(1.0 / a0))
        c_minus = [max(0.0, cb - s * c_shift) for cb, s in zip(data.fuzzy_c_bar, data.fuzzy_sigma)]
        c_plus = [cb + s * c_shift for cb, s in zip(data.fuzzy_c_bar, data.fuzzy_sigma)]
        return alpha_minus, alpha_plus, c_minus, c_plus

    @staticmethod
    def _unpack_plan(
        x_vec: np.ndarray,
        patterns: List[CuttingPattern],
        stock_counts: List[int],
        stock_lengths: List[float],
        kit_counts: List[int],
    ) -> PlanResult:
        l = len(kit_counts)
        x_int = [int(round(v)) for v in x_vec[:-1]]
        parts = [sum(p.counts[r] * x_int[idx] for idx, p in enumerate(patterns)) for r in range(l)]
        kits = min(parts[r] // kit_counts[r] for r in range(l)) if l > 0 else 0
        extra = [parts[r] - kit_counts[r] * kits for r in range(l)]
        total_value = round(sum(p.value * x_int[idx] for idx, p in enumerate(patterns)), 4)

        used_per_batch = [0] * len(stock_counts)
        for idx, p in enumerate(patterns):
            used_per_batch[p.batch_idx] += x_int[idx]
        unused_stock_waste = sum(
            (stock_counts[i] - used_per_batch[i]) * stock_lengths[i] for i in range(len(stock_counts))
        )
        cutting_waste = sum(p.waste * x_int[idx] for idx, p in enumerate(patterns))
        total_waste = round(cutting_waste + unused_stock_waste, 4)

        total_stock_len = sum(a * length for a, length in zip(stock_counts, stock_lengths))
        waste_pct = round(100.0 * total_waste / total_stock_len, 2) if total_stock_len > 0 else 0.0
        return PlanResult(
            x=x_int,
            kits=kits,
            parts=parts,
            extra_parts=extra,
            total_value=total_value,
            total_waste=total_waste,
            waste_percent=waste_pct,
        )

    def solve_scenario(
        self,
        name: str,
        stock_counts: List[int],
        stock_lengths: List[float],
        part_lengths: List[float],
        kit_counts: List[int],
        part_values: List[float],
        build_pareto: bool = True,
    ) -> ScenarioResult:
        m = len(stock_counts)
        l = len(part_lengths)
        patterns: List[CuttingPattern] = []
        for i in range(m):
            patterns.extend(self.generate_patterns(stock_lengths[i], part_lengths, part_values, i))

        total_len = sum(a * length for a, length in zip(stock_counts, stock_lengths))
        if not patterns:
            empty_plan = PlanResult(
                x=[],
                kits=0,
                parts=[0] * l,
                extra_parts=[0] * l,
                total_value=0.0,
                total_waste=round(total_len, 4),
                waste_percent=100.0 if total_len > 0 else 0.0,
            )
            return ScenarioResult(
                name=name,
                stock_lengths=stock_lengths,
                part_values=part_values,
                patterns=[],
                z_lp=0.0,
                x_lp=[],
                duals=[0.0] * (m + l),
                verified_optimal=True,
                criterion_kits=empty_plan,
                criterion_value=empty_plan,
                pareto_front=[empty_plan],
            )

        n_p = len(patterns)
        n_vars = n_p + 1
        a_mat = np.zeros((m + l, n_vars), dtype=float)
        b_vec = np.zeros(m + l, dtype=float)

        for idx, p in enumerate(patterns):
            a_mat[p.batch_idx, idx] = 1.0
            for r in range(l):
                a_mat[m + r, idx] = -p.counts[r]
        for i in range(m):
            b_vec[i] = float(stock_counts[i])
        for r in range(l):
            a_mat[m + r, -1] = float(kit_counts[r])

        lb = np.full(m + l, -np.inf)
        integrality = np.ones(n_vars)
        bounds = Bounds(0.0, np.inf)
        base_constraint = LinearConstraint(a_mat, lb, b_vec)

        # 1. Лінійна релаксація та двоїсті оцінки
        c_z = np.zeros(n_vars)
        c_z[-1] = -1.0
        res_lp = linprog(c_z, A_ub=a_mat, b_ub=b_vec, bounds=(0.0, None), method="highs")
        z_lp = float(-res_lp.fun) if res_lp.success else 0.0
        x_lp = [round(float(v), 4) for v in res_lp.x[:-1]] if res_lp.success else [0.0] * n_p
        duals = [round(float(-v), 6) for v in res_lp.ineqlin.marginals] if res_lp.success else [0.0] * (m + l)

        # 2. Критерій 1: максимум комплектів (двоетапна лексикографічна схема)
        res_z = milp(c=c_z, integrality=integrality, bounds=bounds, constraints=base_constraint)
        z_max = int(round(res_z.x[-1])) if res_z.success else 0

        a_z = np.zeros((1, n_vars))
        a_z[0, -1] = 1.0
        res_ver = milp(
            c=c_z,
            integrality=integrality,
            bounds=bounds,
            constraints=[base_constraint, LinearConstraint(a_z, [z_max + 1], [np.inf])],
        )
        verified_optimal = (not res_ver.success) and (z_max <= math.floor(z_lp + 1e-7))

        eps_waste = 1e-5
        c_val = np.array([-(p.value - eps_waste * p.waste) for p in patterns] + [0.0])
        res_k1 = milp(
            c=c_val,
            integrality=integrality,
            bounds=bounds,
            constraints=[base_constraint, LinearConstraint(a_z, [z_max], [z_max])],
        )
        sol_k1 = self._unpack_plan(res_k1.x, patterns, stock_counts, stock_lengths, kit_counts)

        # 3. Критерій 2: максимум сумарної вартості деталей
        c_val_k2 = np.array([-(p.value - eps_waste * p.waste) for p in patterns] + [-1e-4])
        res_k2 = milp(c=c_val_k2, integrality=integrality, bounds=bounds, constraints=base_constraint)
        sol_k2 = self._unpack_plan(res_k2.x, patterns, stock_counts, stock_lengths, kit_counts)

        # 4. Дискретний Парето-фронт (метод epsilon-обмежень)
        pareto: List[PlanResult] = []
        if build_pareto:
            candidates: List[PlanResult] = []
            for z_target in range(sol_k2.kits, sol_k1.kits + 1):
                res_p = milp(
                    c=c_val,
                    integrality=integrality,
                    bounds=bounds,
                    constraints=[base_constraint, LinearConstraint(a_z, [z_target], [np.inf])],
                )
                if res_p.success:
                    candidates.append(
                        self._unpack_plan(res_p.x, patterns, stock_counts, stock_lengths, kit_counts)
                    )

            seen = set()
            for cand in candidates:
                key = (cand.kits, round(cand.total_value, 4))
                if key in seen:
                    continue
                is_dominated = any(
                    (other.kits >= cand.kits and other.total_value >= cand.total_value - 1e-6)
                    and (other.kits > cand.kits or other.total_value > cand.total_value + 1e-6)
                    for other in candidates
                )
                if not is_dominated:
                    seen.add(key)
                    pareto.append(cand)
            pareto.sort(key=lambda item: item.kits)
        else:
            pareto = [sol_k1]

        return ScenarioResult(
            name=name,
            stock_lengths=stock_lengths,
            part_values=part_values,
            patterns=patterns,
            z_lp=round(z_lp, 4),
            x_lp=x_lp,
            duals=duals,
            verified_optimal=verified_optimal,
            criterion_kits=sol_k1,
            criterion_value=sol_k2,
            pareto_front=pareto,
        )

    def solve_all(self, data: CuttingProblemData) -> Dict[str, ScenarioResult]:
        data.validate()
        a_min, a_max, c_min, c_max = self.compute_alpha_cuts(data)
        return {
            "crisp": self.solve_scenario(
                "Детермінована (чітка) модель",
                data.stock_counts,
                data.crisp_lengths,
                data.part_lengths,
                data.kit_counts,
                data.fuzzy_c_bar,
            ),
            "pessimistic": self.solve_scenario(
                f"Песимістична стратегія (α₀ = {data.alpha_level:.2f})",
                data.stock_counts,
                a_min,
                data.part_lengths,
                data.kit_counts,
                c_min,
            ),
            "modal": self.solve_scenario(
                "Модальна ч.н.д. модель (α₀ = 1.00)",
                data.stock_counts,
                data.fuzzy_alpha_bar,
                data.part_lengths,
                data.kit_counts,
                data.fuzzy_c_bar,
            ),
            "optimistic": self.solve_scenario(
                f"Оптимістична стратегія (α₀ = {data.alpha_level:.2f})",
                data.stock_counts,
                a_max,
                data.part_lengths,
                data.kit_counts,
                c_max,
            ),
        }

    def solve_optimism_plan(self, data: CuttingProblemData, k: float) -> ScenarioResult:
        """Побудова реального плану розкрою для проміжного коефіцієнта оптимізму k ∈ [0; 1]."""
        a_min, a_max, c_min, c_max = self.compute_alpha_cuts(data)
        lengths_k = [(1.0 - k) * lo + k * hi for lo, hi in zip(a_min, a_max)]
        costs_k = [(1.0 - k) * lo + k * hi for lo, hi in zip(c_min, c_max)]
        return self.solve_scenario(
            f"Компромісний сценарій ОПР (k = {k:.2f}, α₀ = {data.alpha_level:.2f})",
            data.stock_counts,
            lengths_k,
            data.part_lengths,
            data.kit_counts,
            costs_k,
            build_pareto=False,
        )

    def run_alpha_sensitivity(
        self,
        data: CuttingProblemData,
        alpha_grid: Optional[List[float]] = None,
    ) -> List[Dict[str, float]]:
        grid = alpha_grid or [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]
        rows: List[Dict[str, float]] = []
        for a0 in grid:
            a_min, a_max, c_min, c_max = self.compute_alpha_cuts(data, a0)
            pess = self.solve_scenario(
                "pess", data.stock_counts, a_min, data.part_lengths, data.kit_counts, c_min, build_pareto=False
            )
            opt = self.solve_scenario(
                "opt", data.stock_counts, a_max, data.part_lengths, data.kit_counts, c_max, build_pareto=False
            )
            row: Dict[str, float] = {"alpha": a0}
            for i in range(len(data.stock_counts)):
                row[f"a{i+1}_min"] = round(a_min[i], 2)
                row[f"a{i+1}_max"] = round(a_max[i], 2)
            row.update(
                {
                    "z_pess": pess.criterion_kits.kits,
                    "z_opt": opt.criterion_kits.kits,
                    "f2_pess": pess.criterion_value.total_value,
                    "f2_opt": opt.criterion_value.total_value,
                    "f2_at_z_pess": pess.criterion_kits.total_value,
                    "f2_at_z_opt": opt.criterion_kits.total_value,
                }
            )
            rows.append(row)
        return rows

    def run_stock_sensitivity(
        self,
        data: CuttingProblemData,
        batch_idx: int,
        deltas: Optional[List[int]] = None,
    ) -> List[Dict[str, float]]:
        step_deltas = deltas or [-15, -10, -5, 0, 5, 10, 15]
        rows: List[Dict[str, float]] = []
        for delta in step_deltas:
            counts = list(data.stock_counts)
            counts[batch_idx] = max(1, counts[batch_idx] + delta)
            res = self.solve_scenario(
                "sens",
                counts,
                data.crisp_lengths,
                data.part_lengths,
                data.kit_counts,
                data.fuzzy_c_bar,
                build_pareto=False,
            )
            rows.append(
                {
                    "delta": delta,
                    "batch_count": counts[batch_idx],
                    "z_lp": res.z_lp,
                    "z_int": res.criterion_kits.kits,
                    "f2_at_z": res.criterion_kits.total_value,
                    "waste_at_z": res.criterion_kits.total_waste,
                }
            )
        return rows