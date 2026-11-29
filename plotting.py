from __future__ import annotations

import math
from typing import Dict, List

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from models import CuttingProblemData, McdaResult, PlanResult, ScenarioResult


def _apply_theme(fig: plt.Figure, axes, theme: str = "dark") -> Dict[str, str]:
    """Узгоджує палітру графіків із темною темою Streamlit або світлою темою для Word."""
    if not isinstance(axes, (list, tuple, np.ndarray)):
        axes = [axes]
    axes_list = list(np.ravel(axes))

    if theme == "dark":
        palette = {
            "bg": "#0e1117",
            "panel": "#161b22",
            "fg": "#e6edf3",
            "muted": "#94a3b8",
            "grid": "#30363d",
            "waste_bg": "#334155",
            "waste_edge": "#94a3b8",
        }
    else:
        palette = {
            "bg": "#ffffff",
            "panel": "#ffffff",
            "fg": "#111827",
            "muted": "#475569",
            "grid": "#cbd5e1",
            "waste_bg": "#e2e8f0",
            "waste_edge": "#64748b",
        }

    fig.patch.set_facecolor(palette["bg"])
    for ax in axes_list:
        ax.set_facecolor(palette["panel"])
        ax.tick_params(colors=palette["fg"], labelsize=9)
        ax.xaxis.label.set_color(palette["fg"])
        ax.yaxis.label.set_color(palette["fg"])
        ax.title.set_color(palette["fg"])
        for spine in ax.spines.values():
            spine.set_color(palette["grid"])
        ax.grid(True, color=palette["grid"], alpha=0.45, linestyle="--", linewidth=0.7)

    return palette


def _style_legend(ax: plt.Axes, palette: Dict[str, str], loc: str = "best", ncol: int = 1) -> None:
    leg = ax.legend(loc=loc, ncol=ncol, frameon=True, fontsize=8.5)
    if leg is not None:
        leg.get_frame().set_facecolor(palette["panel"])
        leg.get_frame().set_edgecolor(palette["grid"])
        for txt in leg.get_texts():
            txt.set_color(palette["fg"])


def plot_alpha_memberships(data: CuttingProblemData, theme: str = "dark") -> plt.Figure:
    """Графік функцій належності довжин напівфабрикатів mu_i(alpha_i)."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    palette = _apply_theme(fig, ax, theme)

    a0 = data.alpha_level
    max_x = max(data.fuzzy_alpha_bar) * 2.0
    xs = np.linspace(0.0, max_x, 500)
    colors = (
        ["#38bdf8", "#fb923c", "#34d399", "#f472b6", "#a78bfa"]
        if theme == "dark"
        else ["#1d4ed8", "#d95f02", "#15803d", "#be185d", "#6d28d9"]
    )

    for i, a_bar in enumerate(data.fuzzy_alpha_bar):
        mu = 1.0 / (1.0 + ((xs - a_bar) / a_bar) ** 2)
        col = colors[i % len(colors)]
        rel = math.sqrt((1.0 - a0) / a0)
        lo, hi = max(0.0, a_bar * (1.0 - rel)), a_bar * (1.0 + rel)
        ax.plot(
            xs,
            mu,
            color=col,
            lw=2.2,
            label=rf"Партія {i+1}: $\bar{{\alpha}}_{i+1}={a_bar:.0f}$ м ([{lo:.0f}; {hi:.0f}] м)",
        )
        ax.vlines([lo, hi], 0.0, a0, colors=col, linestyles=":", lw=1.4)
        ax.scatter([lo, hi], [a0, a0], color=col, zorder=5, s=30)

    ax.axhline(a0, color="#f43f5e", linestyle="--", lw=1.4, label=rf"Поріг недомінованості $\alpha_0 = {a0:.2f}$")
    ax.set_xlabel("Довжина напівфабрикату $\\alpha_i$, м")
    ax.set_ylabel("Ступінь належності $\\mu_i(\\alpha_i)$")
    ax.set_title("Функції належності нечітких довжин напівфабрикатів")
    ax.set_ylim(0.0, 1.08)
    _style_legend(ax, palette, loc="lower right")
    fig.tight_layout()
    return fig


def plot_cost_memberships(data: CuttingProblemData, theme: str = "dark") -> plt.Figure:
    """Графік функцій належності вартостей деталей nu_r(c_r)."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    palette = _apply_theme(fig, ax, theme)

    a0 = data.alpha_level
    max_c = max(c + 3.0 * s for c, s in zip(data.fuzzy_c_bar, data.fuzzy_sigma))
    xs = np.linspace(0.0, max_c, 500)
    colors = (
        ["#4ade80", "#c084fc", "#facc15", "#38bdf8", "#fb7185"]
        if theme == "dark"
        else ["#15803d", "#7e22ce", "#a16207", "#0369a1", "#be123c"]
    )

    for r, (c_bar, sigma) in enumerate(zip(data.fuzzy_c_bar, data.fuzzy_sigma)):
        nu = np.exp(-0.5 * ((xs - c_bar) / sigma) ** 2)
        col = colors[r % len(colors)]
        shift = sigma * math.sqrt(2.0 * math.log(1.0 / a0))
        lo, hi = max(0.0, c_bar - shift), c_bar + shift
        ax.plot(
            xs,
            nu,
            color=col,
            lw=2.2,
            label=rf"Деталь {r+1}: $\bar{{c}}_{r+1}={c_bar:.1f}, \sigma={sigma:.1f}$ ([{lo:.2f}; {hi:.2f}])",
        )
        ax.vlines([lo, hi], 0.0, a0, colors=col, linestyles=":", lw=1.4)
        ax.scatter([lo, hi], [a0, a0], color=col, zorder=5, s=30)

    ax.axhline(a0, color="#f43f5e", linestyle="--", lw=1.4, label=rf"Поріг недомінованості $\alpha_0 = {a0:.2f}$")
    ax.set_xlabel("Вартість деталі $c_r$, ум. од.")
    ax.set_ylabel("Ступінь належності $\\nu_r(c_r)$")
    ax.set_title("Функції належності нечітких вартостей деталей")
    ax.set_ylim(0.0, 1.08)
    _style_legend(ax, palette, loc="lower right")
    fig.tight_layout()
    return fig


def plot_cutting_plan(
    scenario: ScenarioResult,
    plan: PlanResult,
    part_lengths: List[float],
    title: str,
    theme: str = "dark",
) -> plt.Figure:
    """Візуальна карта активних способів розкрою для довільної кількості партій і деталей."""
    active = [(p, cnt) for p, cnt in zip(scenario.patterns, plan.x) if cnt > 0]
    fig, ax = plt.subplots(figsize=(8.0, max(3.0, 0.9 * len(active) + 1.5)))
    palette = _apply_theme(fig, ax, theme)

    part_colors = ["#3b82f6", "#f59e0b", "#10b981", "#ec4899", "#8b5cf6", "#14b8a6"]

    if not active:
        ax.text(0.5, 0.5, "Немає активних способів розкрою", ha="center", va="center", color=palette["muted"])
        fig.tight_layout()
        return fig

    max_stock = max(scenario.stock_lengths) if scenario.stock_lengths else 100.0
    for row, (p, cnt) in enumerate(active):
        left = 0.0
        for r, num in enumerate(p.counts):
            for _ in range(num):
                w = part_lengths[r]
                ax.barh(
                    row,
                    w,
                    left=left,
                    height=0.55,
                    color=part_colors[r % len(part_colors)],
                    edgecolor=palette["panel"],
                    lw=1.1,
                )
                if w >= max_stock * 0.075:
                    ax.text(
                        left + w / 2,
                        row,
                        f"t{r+1}",
                        ha="center",
                        va="center",
                        color="white",
                        fontsize=8,
                        fontweight="bold",
                    )
                left += w
        if p.waste > 1e-6:
            ax.barh(
                row,
                p.waste,
                left=left,
                height=0.55,
                color=palette["waste_bg"],
                edgecolor=palette["waste_edge"],
                hatch="//",
            )
            if p.waste >= max_stock * 0.03:
                ax.text(
                    left + p.waste / 2,
                    row,
                    f"{p.waste:.0f}",
                    ha="center",
                    va="center",
                    color=palette["fg"],
                    fontsize=7.5,
                    fontweight="bold",
                )

    labels = [f"Партія {p.batch_idx+1}, сп. {p.pattern_idx}\n(×{cnt} шт. · відх. {p.waste:.1f} м)" for p, cnt in active]
    ax.set_yticks(range(len(active)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Довжина заготовки, м")
    ax.set_title(title, pad=10)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)

    legend_handles = [
        Patch(facecolor=part_colors[r % len(part_colors)], label=f"Деталь {r+1} (t{r+1} = {t:.0f} м)")
        for r, t in enumerate(part_lengths)
    ]
    legend_handles.append(
        Patch(facecolor=palette["waste_bg"], edgecolor=palette["waste_edge"], hatch="//", label="Залишок (відхід)")
    )
    leg = ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=min(4, len(legend_handles)),
        frameon=True,
        fontsize=8.5,
    )
    leg.get_frame().set_facecolor(palette["panel"])
    leg.get_frame().set_edgecolor(palette["grid"])
    for txt in leg.get_texts():
        txt.set_color(palette["fg"])

    fig.tight_layout()
    return fig


def plot_pareto_front(scenario: ScenarioResult, mcda: McdaResult, theme: str = "dark") -> plt.Figure:
    """Графік Парето-фронту з виділенням обраного компромісу."""
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    palette = _apply_theme(fig, ax, theme)

    zs = [p.kits for p in scenario.pareto_front]
    f2s = [p.total_value for p in scenario.pareto_front]
    line_col = "#38bdf8" if theme == "dark" else "#2563eb"
    ax.plot(zs, f2s, "-o", color=line_col, lw=1.9, markersize=6, label="Парето-оптимальні плани")

    best = scenario.pareto_front[mcda.selected_idx]
    ax.scatter(
        [best.kits],
        [best.total_value],
        color="#f43f5e",
        s=130,
        zorder=6,
        label=f"Обраний компроміс u_{mcda.selected_idx+1} (z={best.kits}, F2={best.total_value:.2f}, μ={mcda.mu_nd[mcda.selected_idx]:.3f})",
    )
    ax.annotate(
        f"  u_{mcda.selected_idx+1} ({best.kits} компл.)",
        xy=(best.kits, best.total_value),
        color="#f43f5e",
        fontsize=8.5,
        fontweight="bold",
        va="bottom",
    )
    ax.set_xlabel("Кількість повних комплектів $F_1 = z$, шт.")
    ax.set_ylabel("Сумарна вартість деталей $F_2$, ум. од.")
    ax.set_title(f"Парето-фронт: {scenario.name}")
    _style_legend(ax, palette, loc="best")
    fig.tight_layout()
    return fig


def plot_scenario_comparison(results: Dict[str, ScenarioResult], theme: str = "dark") -> plt.Figure:
    """Порівняльна діаграма детермінованої, песимістичної, модальної та оптимістичної моделей."""
    keys = ["pessimistic", "modal", "crisp", "optimistic"]
    labels = ["Песимістична\n(нижня межа)", "Модальна\n(α₀ = 1.0)", "Детермінована\n(базова)", "Оптимістична\n(верхня межа)"]
    z_vals = [results[k].criterion_kits.kits for k in keys]
    f2_vals = [results[k].criterion_value.total_value for k in keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.2))
    palette = _apply_theme(fig, [ax1, ax2], theme)
    colors = ["#ef4444", "#3b82f6", "#10b981", "#f59e0b"]

    b1 = ax1.bar(labels, z_vals, color=colors, width=0.52)
    ax1.set_title("Критерій 1: максимум комплектів $z^*$")
    ax1.set_ylabel("Кількість комплектів, шт.")
    ax1.set_ylim(0, max(z_vals) * 1.18 + 1)
    ax1.grid(axis="x", visible=False)
    for bar, val in zip(b1, z_vals):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(z_vals) * 0.025,
            f"{val} шт.",
            ha="center",
            va="bottom",
            color=palette["fg"],
            fontweight="bold",
            fontsize=8.5,
        )

    b2 = ax2.bar(labels, f2_vals, color=colors, width=0.52)
    ax2.set_title("Критерій 2: макс. вартість деталей $F_2^*$")
    ax2.set_ylabel("Сумарна вартість, ум. од.")
    ax2.set_ylim(0, max(f2_vals) * 1.18 + 10)
    ax2.grid(axis="x", visible=False)
    for bar, val in zip(b2, f2_vals):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(f2_vals) * 0.025,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            color=palette["fg"],
            fontweight="bold",
            fontsize=8.5,
        )

    fig.tight_layout()
    return fig


def plot_alpha_sensitivity(sens_rows: List[Dict[str, float]], current_alpha: float = 0.8, theme: str = "dark") -> plt.Figure:
    """Залежність інтервалу оцінок песиміста й оптиміста від порогу alpha_0."""
    alphas = [r["alpha"] for r in sens_rows]
    z_p = [r["z_pess"] for r in sens_rows]
    z_o = [r["z_opt"] for r in sens_rows]
    f_p = [r["f2_pess"] for r in sens_rows]
    f_o = [r["f2_opt"] for r in sens_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.2))
    palette = _apply_theme(fig, [ax1, ax2], theme)

    ax1.plot(alphas, z_o, "-o", color="#22c55e", lw=2.0, label="Оптимістична стратегія")
    ax1.plot(alphas, z_p, "-s", color="#ef4444", lw=2.0, label="Песимістична стратегія")
    ax1.fill_between(alphas, z_p, z_o, color="#38bdf8", alpha=0.18)
    ax1.axvline(current_alpha, color=palette["muted"], linestyle="--", lw=1.2, label=f"Обране α₀ = {current_alpha:.2f}")
    ax1.set_xlabel("Рівень недомінованості $\\alpha_0$")
    ax1.set_ylabel("Кількість комплектів $z^*$, шт.")
    ax1.set_title("Чутливість випуску комплектів до $\\alpha_0$")
    _style_legend(ax1, palette, loc="upper right")

    ax2.plot(alphas, f_o, "-o", color="#22c55e", lw=2.0, label="Оптимістична стратегія")
    ax2.plot(alphas, f_p, "-s", color="#ef4444", lw=2.0, label="Песимістична стратегія")
    ax2.fill_between(alphas, f_p, f_o, color="#f59e0b", alpha=0.18)
    ax2.axvline(current_alpha, color=palette["muted"], linestyle="--", lw=1.2, label=f"Обране α₀ = {current_alpha:.2f}")
    ax2.set_xlabel("Рівень недомінованості $\\alpha_0$")
    ax2.set_ylabel("Макс. вартість деталей $F_2^*$, ум. од.")
    ax2.set_title("Чутливість сумарної вартості до $\\alpha_0$")
    _style_legend(ax2, palette, loc="upper right")

    fig.tight_layout()
    return fig


def plot_stock_sensitivity(
    sens_per_batch: List[List[Dict[str, float]]],
    base_counts: List[int],
    crisp_lengths: List[float],
    theme: str = "dark",
) -> plt.Figure:
    """Графік чутливості випуску комплектів (ЛП-межі та ЦЛП) до варіації запасів кожної партії."""
    m = len(sens_per_batch)
    fig, axes = plt.subplots(1, m, figsize=(max(6.2, 4.7 * m), 4.0), squeeze=False)
    axes_flat = axes[0]
    palette = _apply_theme(fig, axes_flat, theme)

    lp_color = "#38bdf8" if theme == "dark" else "#2563eb"
    int_color = "#f59e0b" if theme == "dark" else "#d97706"

    for i in range(m):
        ax = axes_flat[i]
        rows = sens_per_batch[i]
        xs = [r["delta"] for r in rows]
        z_lp = [r["z_lp"] for r in rows]
        z_int = [r["z_int"] for r in rows]

        ax.plot(xs, z_lp, "--o", color=lp_color, lw=1.7, markersize=5, label="ЛП-межа $z_{\\text{ЛП}}$")
        ax.plot(xs, z_int, "-s", color=int_color, lw=2.1, markersize=6, label="Цілочисельний оптимум $z^*$")
        ax.axvline(0, color=palette["muted"], linestyle=":", lw=1.2)
        ax.set_xlabel(f"Приріст запасу $\\Delta a_{i+1}$, шт.")
        ax.set_ylabel("Кількість комплектів, шт.")
        ax.set_title(f"Партія {i+1} ({crisp_lengths[i]:.0f} м, базово {base_counts[i]} шт.)")
        _style_legend(ax, palette, loc="upper left")

    fig.tight_layout()
    return fig