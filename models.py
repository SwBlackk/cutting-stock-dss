from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple


@dataclass
class CuttingProblemData:
    """Модель вхідних даних задачі розкрою у детермінованій та нечіткій постановках."""

    stock_counts: List[int]
    crisp_lengths: List[float]
    part_lengths: List[float]
    kit_counts: List[int]
    fuzzy_alpha_bar: List[float]
    fuzzy_c_bar: List[float]
    fuzzy_sigma: List[float]
    alpha_level: float = 0.8
    weights: Tuple[float, float] = (0.5, 0.5)

    def validate(self) -> None:
        m = len(self.stock_counts)
        l = len(self.part_lengths)
        if m < 1 or l < 1:
            raise ValueError("Кількість партій і типорозмірів деталей має бути не меншою за 1.")
        if not (len(self.crisp_lengths) == m and len(self.fuzzy_alpha_bar) == m):
            raise ValueError("Довжини масивів розмірів напівфабрикатів не узгоджені з числом партій.")
        if not (len(self.kit_counts) == l and len(self.fuzzy_c_bar) == l and len(self.fuzzy_sigma) == l):
            raise ValueError("Довжини масивів параметрів деталей не узгоджені з числом типорозмірів.")
        if any(a <= 0 for a in self.stock_counts):
            raise ValueError("Обсяги партій напівфабрикатів мають бути додатними цілими числами.")
        if any(t <= 0 for t in self.part_lengths):
            raise ValueError("Довжини деталей мають бути додатними.")
        min_t = min(self.part_lengths)
        if any(length < min_t for length in self.crisp_lengths):
            raise ValueError("Довжина напівфабрикату не може бути меншою за мінімальну довжину деталі.")
        if any(ab < min_t for ab in self.fuzzy_alpha_bar):
            raise ValueError("Модальна довжина напівфабрикату не може бути меншою за мінімальну довжину деталі.")
        if any(k <= 0 for k in self.kit_counts):
            raise ValueError("Кількість деталей кожного типу в комплекті має бути додатною.")
        if any(s <= 0 for s in self.fuzzy_sigma):
            raise ValueError("Параметри розсіювання sigma мають бути додатними.")
        if not (0.0 < self.alpha_level <= 1.0):
            raise ValueError("Поріг ступеня недомінованості alpha_0 має належати (0; 1].")
        if len(self.weights) != 2 or any(w < 0 for w in self.weights) or abs(sum(self.weights) - 1.0) > 1e-6:
            raise ValueError("Вагові коефіцієнти критеріїв мають бути невід'ємними та в сумі давати 1.")

    def to_dict(self) -> Dict[str, Any]:
        raw = asdict(self)
        raw["weights"] = list(self.weights)
        return raw

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "CuttingProblemData":
        data = cls(
            stock_counts=[int(v) for v in payload["stock_counts"]],
            crisp_lengths=[float(v) for v in payload["crisp_lengths"]],
            part_lengths=[float(v) for v in payload["part_lengths"]],
            kit_counts=[int(v) for v in payload["kit_counts"]],
            fuzzy_alpha_bar=[float(v) for v in payload["fuzzy_alpha_bar"]],
            fuzzy_c_bar=[float(v) for v in payload["fuzzy_c_bar"]],
            fuzzy_sigma=[float(v) for v in payload["fuzzy_sigma"]],
            alpha_level=float(payload.get("alpha_level", 0.8)),
            weights=(float(payload.get("weights", [0.5, 0.5])[0]), float(payload.get("weights", [0.5, 0.5])[1])),
        )
        data.validate()
        return data


@dataclass
class CuttingPattern:
    """Один раціональний спосіб розкрою заготовки."""

    batch_idx: int
    pattern_idx: int
    counts: Tuple[int, ...]
    waste: float
    value: float

    @property
    def label(self) -> str:
        return f"x_{self.batch_idx + 1},{self.pattern_idx}"


@dataclass
class PlanResult:
    """Характеристики конкретного цілочисельного плану розкрою."""

    x: List[int]
    kits: int
    parts: List[int]
    extra_parts: List[int]
    total_value: float
    total_waste: float
    waste_percent: float


@dataclass
class ScenarioResult:
    """Повний результат розрахунків для одного сценарію."""

    name: str
    stock_lengths: List[float]
    part_values: List[float]
    patterns: List[CuttingPattern]
    z_lp: float
    x_lp: List[float]
    duals: List[float]
    verified_optimal: bool
    criterion_kits: PlanResult
    criterion_value: PlanResult
    pareto_front: List[PlanResult]


@dataclass
class McdaResult:
    """Результат багатокритеріального вибору на основі нечіткого відношення переваги."""

    r1: List[List[float]]
    r2: List[List[float]]
    q1: List[List[float]]
    q2: List[List[float]]
    nd_q1: List[float]
    nd_q2: List[float]
    mu_nd: List[float]
    best_indices: List[int]
    selected_idx: int


def load_problem_from_json(path: str | Path) -> CuttingProblemData:
    content = Path(path).read_text(encoding="utf-8")
    return CuttingProblemData.from_dict(json.loads(content))


def save_problem_to_json(data: CuttingProblemData, path: str | Path) -> None:
    Path(path).write_text(json.dumps(data.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")