from __future__ import annotations

import json
from pathlib import Path
from typing import List

import pandas as pd
import streamlit as st

from fuzzy_mcda import FuzzyMcdaSelector
from models import CuttingProblemData, PlanResult, ScenarioResult, load_problem_from_json
from plotting import (
    plot_alpha_memberships,
    plot_alpha_sensitivity,
    plot_cost_memberships,
    plot_cutting_plan,
    plot_pareto_front,
    plot_scenario_comparison,
    plot_stock_sensitivity,
)
from solver import CuttingStockSolver

st.set_page_config(
    page_title="СППР — Оптимізація розкрою матеріалу",
    layout="wide",
    initial_sidebar_state="collapsed",
)

DEFAULT_JSON = Path(__file__).parent / "data_variant2.json"


def _patterns_df(
    sc: ScenarioResult,
    num_parts: int,
    x_counts: List[int] | None = None,
    only_active: bool = False,
) -> pd.DataFrame:
    rows = []
    for idx, p in enumerate(sc.patterns):
        qty = x_counts[idx] if (x_counts is not None and idx < len(x_counts)) else 0
        if only_active and qty == 0:
            continue
        row = {
            "Спосіб": f"П{p.batch_idx + 1} · №{p.pattern_idx} ({p.label})",
            "Партія": p.batch_idx + 1,
        }
        for r in range(num_parts):
            row[f"Деталь {r + 1} (шт.)"] = p.counts[r] if r < len(p.counts) else 0
        row["Відхід (м/шт.)"] = round(p.waste, 2)
        row["Вартість (ум. од.)"] = round(p.value, 2)
        if x_counts is not None:
            row["Заготовок у роботу"] = qty
            row["Сумарний відхід (м)"] = round(p.waste * qty, 2)
        rows.append(row)
    return pd.DataFrame(rows)


def _workshop_order_df(
    sc: ScenarioResult,
    plan: PlanResult,
    stock_lengths: List[float],
    part_lengths: List[float],
) -> pd.DataFrame:
    rows = []
    for p, qty in zip(sc.patterns, plan.x):
        if qty <= 0:
            continue
        row = {
            "Партія": f"Партія {p.batch_idx + 1} ({stock_lengths[p.batch_idx]:.1f} м)",
            "Спосіб розкрою": f"Спосіб №{p.pattern_idx} ({p.label})",
            "Заготовок, шт.": qty,
        }
        for r, t_len in enumerate(part_lengths):
            cnt_r = p.counts[r] if r < len(p.counts) else 0
            row[f"Д{r + 1} ({t_len:.0f}м) / шт."] = cnt_r
            row[f"Разом Д{r + 1}, шт."] = cnt_r * qty
        row["Сумарний відхід, м"] = round(p.waste * qty, 2)
        rows.append(row)
    return pd.DataFrame(rows)


def _format_parts_summary(parts: List[int], extra: List[int]) -> str:
    made_str = ", ".join(f"тип {r + 1}: {cnt} шт." for r, cnt in enumerate(parts))
    extra_str = ", ".join(f"тип {r + 1}: {cnt} шт." for r, cnt in enumerate(extra))
    return f"Виготовлено деталей ({made_str}). Позакомплектний резерв ({extra_str})."


def main() -> None:
    if "problem_data" not in st.session_state:
        st.session_state.problem_data = load_problem_from_json(DEFAULT_JSON)
    if "data_version" not in st.session_state:
        st.session_state.data_version = 0
    if "alpha_level" not in st.session_state:
        st.session_state.alpha_level = float(st.session_state.problem_data.alpha_level)
    if "optimism_k" not in st.session_state:
        st.session_state.optimism_k = 0.50
    if "w1_weight" not in st.session_state:
        st.session_state.w1_weight = float(st.session_state.problem_data.weights[0])
    if "chart_theme" not in st.session_state:
        st.session_state.chart_theme = "dark"

    base: CuttingProblemData = st.session_state.problem_data
    ver = st.session_state.data_version

    active_data = CuttingProblemData(
        stock_counts=base.stock_counts,
        crisp_lengths=base.crisp_lengths,
        part_lengths=base.part_lengths,
        kit_counts=base.kit_counts,
        fuzzy_alpha_bar=base.fuzzy_alpha_bar,
        fuzzy_c_bar=base.fuzzy_c_bar,
        fuzzy_sigma=base.fuzzy_sigma,
        alpha_level=float(st.session_state.alpha_level),
        weights=(float(st.session_state.w1_weight), round(1.0 - float(st.session_state.w1_weight), 4)),
    )

    # ---------- ШАПКА ТА КОМПАКТНА ПАНЕЛЬ СТАНУ (ПОСТІЙНИЙ КОНТЕКСТ) ----------
    hdr_l, hdr_r = st.columns([3.2, 1.0])
    with hdr_l:
        st.title("СППР планування лінійного розкрою напівфабрикатів")
        st.caption(
            "Інструмент підтримки прийняття рішень для технолога та планово-виробничого відділу підприємства"
        )
    with hdr_r:
        st.write("")
        chart_theme = st.radio(
            "Оформлення графіків",
            options=["dark", "light"],
            index=0 if st.session_state.chart_theme == "dark" else 1,
            format_func=lambda t: "Темна тема" if t == "dark" else "Світла тема",
            horizontal=True,
        )
        st.session_state.chart_theme = chart_theme

    total_len = sum(a * length for a, length in zip(active_data.stock_counts, active_data.crisp_lengths))
    kit_len = sum(k * t for k, t in zip(active_data.kit_counts, active_data.part_lengths))
    batches_summary = " · ".join(
        f"П{i + 1}: {a} шт. × {L:.0f} м"
        for i, (a, L) in enumerate(zip(active_data.stock_counts, active_data.crisp_lengths))
    )
    kit_summary = " + ".join(
        f"{k}×{t:.0f} м" for k, t in zip(active_data.kit_counts, active_data.part_lengths)
    )

    with st.container(border=True):
        st_c1, st_c2, st_c3, st_c4 = st.columns([2.2, 2.0, 1.3, 1.1])
        st_c1.markdown(f"**Партії на складі ({len(active_data.stock_counts)}):** {batches_summary}")
        st_c2.markdown(f"**Склад комплекту ({len(active_data.part_lengths)} типи):** {kit_summary} ({kit_len:.0f} м/компл.)")
        st_c3.markdown(f"**Загальний запас:** {total_len:.0f} м")
        st_c4.markdown(f"**Рівень НМП:** α₀ = {active_data.alpha_level:.2f}")

    solver = CuttingStockSolver()
    selector = FuzzyMcdaSelector()
    results = solver.solve_all(active_data)
    crisp = results["crisp"]
    m_batches = len(active_data.stock_counts)
    l_parts = len(active_data.part_lengths)

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        [
            "1. Базовий план (ЦЛП)",
            "2. Аналіз нечіткості (НМП)",
            "3. Вибір плану для цеху (НВП)",
            "4. Аналіз чутливості",
            "5. Вхідні дані та експорт",
            "6. Довідник та інструкція",
        ]
    )

    # ==================== ВКЛАДКА 1: ДЕТЕРМІНОВАНА ПОСТАНОВКА ====================
    with tab1:
        lengths_desc = ", ".join(f"Партія {i + 1}: {L:.0f} м" for i, L in enumerate(active_data.crisp_lengths))
        st.info(
            f"**Мета етапу:** знайти точні цілочисельні плани розкрою для фіксованих розмірів напівфабрикатів ({lengths_desc}) "
            "та порівняти два крайні критерії — максимізацію кількості комплектів і максимізацію сумарної вартості деталей."
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Максимум комплектів z*",
            f"{crisp.criterion_kits.kits} компл.",
            delta=f"ЛП-межа: {crisp.z_lp:.2f} компл.",
            delta_color="off",
        )
        m2.metric(
            "Вартість і відходи при z*",
            f"{crisp.criterion_kits.total_value:.2f} ум. од.",
            delta=f"Відходи: {crisp.criterion_kits.total_waste:.1f} м ({crisp.criterion_kits.waste_percent}%)",
            delta_color="off",
        )
        m3.metric(
            "Макс. вартість деталей F₂*",
            f"{crisp.criterion_value.total_value:.2f} ум. од.",
            delta=f"При цьому комплектів: {crisp.criterion_value.kits} шт.",
            delta_color="off",
        )
        m4.metric(
            "Верифікація глобального оптимуму",
            "Підтверджено" if crisp.verified_optimal else "Потребує перевірки",
            delta="Тест z ≥ z* + 1: несумісно" if crisp.verified_optimal else "",
            delta_color="off",
        )

        only_active = st.toggle(
            "Показувати в таблицях лише задіяні способи розкрою (де кількість заготовок > 0)",
            value=False,
        )

        col_l, col_r = st.columns(2)
        with col_l:
            st.subheader("Критерій 1: максимум комплектів (F₁ = z → max)")
            st.caption(_format_parts_summary(crisp.criterion_kits.parts, crisp.criterion_kits.extra_parts))
            st.dataframe(
                _patterns_df(crisp, l_parts, crisp.criterion_kits.x, only_active=only_active),
                use_container_width=True,
                hide_index=True,
            )
            st.pyplot(
                plot_cutting_plan(
                    crisp,
                    crisp.criterion_kits,
                    active_data.part_lengths,
                    "Карта розкрою · Критерій 1 (максимум комплектів)",
                    theme=chart_theme,
                )
            )

        with col_r:
            st.subheader("Критерій 2: максимум вартості (F₂ → max)")
            st.caption(_format_parts_summary(crisp.criterion_value.parts, crisp.criterion_value.extra_parts))
            st.dataframe(
                _patterns_df(crisp, l_parts, crisp.criterion_value.x, only_active=only_active),
                use_container_width=True,
                hide_index=True,
            )
            st.pyplot(
                plot_cutting_plan(
                    crisp,
                    crisp.criterion_value,
                    active_data.part_lengths,
                    "Карта розкрою · Критерій 2 (максимум вартості деталей)",
                    theme=chart_theme,
                )
            )

        with st.expander("Порівняння неперервної ЛП-релаксації та цілочисельного розв'язку (ЦЛП)", expanded=False):
            lp_gap = round(crisp.z_lp - crisp.criterion_kits.kits, 4)
            st.markdown(
                f"Неперервна ЛП-релаксація дає верхню теоретичну межу **$z_{{\\text{{ЛП}}}}^* = {crisp.z_lp:.4f}$ компл.**, "
                f"тоді як точний цілочисельний план дає **$z^* = {crisp.criterion_kits.kits}$ компл.** "
                f"(цілочисельний розрив становить $\\Delta z = {lp_gap:.4f}$ компл.). "
                "Просте округлення неперервних змінних може порушити баланс запасів партії або знизити кількість комплектів."
            )
            lp_cmp_rows = []
            for p, v_lp, v_int in zip(crisp.patterns, crisp.x_lp, crisp.criterion_kits.x):
                if v_lp > 1e-6 or v_int > 0:
                    lp_cmp_rows.append(
                        {
                            "Спосіб розкрою": f"Партія {p.batch_idx + 1} · спосіб №{p.pattern_idx} ({p.label})",
                            "Склад (деталі)": str(p.counts),
                            "ЛП-релаксація (неперервне)": round(v_lp, 4),
                            "Точне ЦЛП (ціле)": v_int,
                            "Відхилення": round(v_int - v_lp, 4),
                        }
                    )
            st.dataframe(pd.DataFrame(lp_cmp_rows), use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Економічний аналіз дефіцитності ресурсів (двоїсті оцінки ЛП-релаксації)")
        dual_rows = []
        max_batch_dual = max(crisp.duals[:m_batches]) if m_batches > 0 else 0.0
        for i in range(m_batches):
            val = crisp.duals[i]
            note = f"+1 заготовка {i + 1}-ї партії дає ≈ +{val:.2f} комплекту"
            if abs(val - max_batch_dual) < 1e-6 and val > 0:
                note += " (найвищий пріоритет закупівлі)"
            dual_rows.append(
                {
                    "Ресурс / обмеження": f"Партія {i + 1} (заготовки по {active_data.crisp_lengths[i]:.0f} м)",
                    "Двоїста змінна": f"y_{i + 1}*",
                    "Тіньова ціна": round(val, 4),
                    "Практичне значення для ОПР": note,
                }
            )
        for r in range(l_parts):
            val = crisp.duals[m_batches + r]
            dual_rows.append(
                {
                    "Ресурс / обмеження": f"Потреба в деталях {r + 1}-го типу ({active_data.part_lengths[r]:.0f} м)",
                    "Двоїста змінна": f"y_{m_batches + r + 1}*",
                    "Тіньова ціна": round(val, 4),
                    "Практичне значення для ОПР": f"Граничний внесок 1 додаткової деталі {r + 1}-го типу у випуск комплектів",
                }
            )
        st.dataframe(pd.DataFrame(dual_rows), use_container_width=True, hide_index=True)

    # ==================== ВКЛАДКА 2: НЕЧІТКА ПОСТАНОВКА ====================
    with tab2:
        st.info(
            "**Мета етапу:** врахувати неточність довжин напівфабрикатів та ринкових оцінок вартості деталей. "
            "Замість точкового прогнозу система формує гарантований діапазон між **песимістичною** "
            "(найбільш обережною) та **оптимістичною** стратегіями на заданому рівні недомінованості $\\alpha_0$."
        )

        ctrl1, ctrl2 = st.columns(2)
        with ctrl1:
            new_alpha = st.slider(
                "Поріг недомінованості α₀ (чим вищий, тим вужчий інтервал невизначеності)",
                min_value=0.55,
                max_value=1.00,
                value=float(st.session_state.alpha_level),
                step=0.05,
                help="Рівень α-зрізу функцій належності нечітких параметрів (базове значення — 0.80).",
            )
        with ctrl2:
            new_k = st.slider(
                "Коефіцієнт оптимізму ОПР k (0 — песиміст, 0.5 — модальна оцінка, 1 — оптиміст)",
                min_value=0.0,
                max_value=1.0,
                value=float(st.session_state.optimism_k),
                step=0.05,
                help="Формує проміжний компромісний сценарій α(k) = (1 − k)α⁻ + kα⁺, c(k) = (1 − k)c⁻ + kc⁺.",
            )

        if abs(new_alpha - st.session_state.alpha_level) > 1e-9 or abs(new_k - st.session_state.optimism_k) > 1e-9:
            st.session_state.alpha_level = new_alpha
            st.session_state.optimism_k = new_k
            st.rerun()

        g1, g2 = st.columns(2)
        with g1:
            st.pyplot(plot_alpha_memberships(active_data, theme=chart_theme))
        with g2:
            st.pyplot(plot_cost_memberships(active_data, theme=chart_theme))

        st.subheader(f"Порівняння стратегій на рівні недомінованості η_н.д. ≥ {active_data.alpha_level:.2f}")
        summary_rows = []
        for key in ["pessimistic", "modal", "optimistic", "crisp"]:
            sc = results[key]
            lengths_txt = "(" + "; ".join(f"{L:.1f}" for L in sc.stock_lengths) + ")"
            costs_txt = "(" + "; ".join(f"{c:.3f}" for c in sc.part_values) + ")"
            summary_rows.append(
                {
                    "Сценарій": sc.name,
                    "Довжини α, м": lengths_txt,
                    "Вартості c": costs_txt,
                    "Способів розкрою": len(sc.patterns),
                    "Макс. комплектів z*": sc.criterion_kits.kits,
                    "Вартість при z*, ум. од.": round(sc.criterion_kits.total_value, 2),
                    "Відходи при z*, м (%)": f"{sc.criterion_kits.total_waste:.1f} ({sc.criterion_kits.waste_percent}%)",
                    "Макс. вартість F₂*, ум. од.": round(sc.criterion_value.total_value, 2),
                    "Комплектів при F₂*": sc.criterion_value.kits,
                }
            )
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
        st.pyplot(plot_scenario_comparison(results, theme=chart_theme))

        st.divider()
        pess, opt = results["pessimistic"], results["optimistic"]
        k_val = st.session_state.optimism_k
        z_interp = (1.0 - k_val) * pess.criterion_kits.kits + k_val * opt.criterion_kits.kits
        f2_interp = (1.0 - k_val) * pess.criterion_value.total_value + k_val * opt.criterion_value.total_value
        opt_sc = solver.solve_optimism_plan(active_data, k_val)

        st.subheader(f"Узагальнене рішення ОПР при коефіцієнті оптимізму k = {k_val:.2f}")
        st.success(
            f"**Інтервал досяжних оцінок на рівні α₀ = {active_data.alpha_level:.2f}:**\n\n"
            f"- Випуск комплектів: **[{pess.criterion_kits.kits}; {opt.criterion_kits.kits}] шт.** "
            f"(лінійний орієнтир ОПР: **{z_interp:.1f} компл.**, фактичний план при $\\alpha(k)$: **{opt_sc.criterion_kits.kits} компл.**)\n"
            f"- Максимальна вартість деталей: **[{pess.criterion_value.total_value:.2f}; {opt.criterion_value.total_value:.2f}] ум. од.** "
            f"(лінійний орієнтир ОПР: **{f2_interp:.2f} ум. од.**, фактичний план при $c(k)$: **{opt_sc.criterion_value.total_value:.2f} ум. од.**)"
        )

        with st.expander(
            f"Переглянути фізичний план розкрою для проміжного сценарію k = {k_val:.2f} "
            f"(довжини: {', '.join(f'{L:.1f} м' for L in opt_sc.stock_lengths)})",
            expanded=False,
        ):
            kc1, kc2 = st.columns([1.05, 1.0])
            with kc1:
                st.dataframe(
                    _patterns_df(opt_sc, l_parts, opt_sc.criterion_kits.x, only_active=True),
                    use_container_width=True,
                    hide_index=True,
                )
            with kc2:
                st.pyplot(
                    plot_cutting_plan(
                        opt_sc,
                        opt_sc.criterion_kits,
                        active_data.part_lengths,
                        f"Карта розкрою · проміжний сценарій ОПР (k = {k_val:.2f})",
                        theme=chart_theme,
                    )
                )

    # ==================== ВКЛАДКА 3: БАГАТОКРИТЕРІАЛЬНИЙ ВИБІР І ЗАВДАННЯ ДЛЯ ЦЕХУ ====================
    with tab3:
        st.info(
            "**Мета етапу:** узгодити конфлікт між критерієм комплектності ($F_1$) та критерієм сумарної вартості деталей ($F_2$) "
            "на Парето-фронті за допомогою згорток нечітких відношень переваги ($Q_1 = R_1 \\cap R_2$, $Q_2 = \\omega_1 R_1 + \\omega_2 R_2$) "
            "та сформувати фінальне **виробниче завдання на розкрій для цеху**."
        )

        c_sc, c_pr, c_sl = st.columns([1.2, 1.1, 1.2])
        with c_sc:
            sc_choice = st.selectbox(
                "Сценарій для побудови фінального плану",
                options=["crisp", "pessimistic", "modal", "optimistic"],
                format_func=lambda k: results[k].name,
            )
        with c_pr:
            preset = st.selectbox(
                "Профіль пріоритетів ОПР",
                options=[
                    "Збалансований (0.50 / 0.50)",
                    "Пріоритет комплектності (0.75 / 0.25)",
                    "Пріоритет вартості (0.25 / 0.75)",
                    "Ручне налаштування ваг",
                ],
            )
        preset_map = {
            "Збалансований (0.50 / 0.50)": 0.50,
            "Пріоритет комплектності (0.75 / 0.25)": 0.75,
            "Пріоритет вартості (0.25 / 0.75)": 0.25,
        }
        with c_sl:
            if preset in preset_map:
                w1_active = preset_map[preset]
                st.metric("Обрані ваги критеріїв", f"ω₁ = {w1_active:.2f} · ω₂ = {1 - w1_active:.2f}")
            else:
                w1_active = st.slider(
                    "Вага комплектності ω₁ (ω₂ = 1 − ω₁)",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(st.session_state.w1_weight),
                    step=0.05,
                )
                if abs(w1_active - st.session_state.w1_weight) > 1e-9:
                    st.session_state.w1_weight = w1_active

        w2_active = round(1.0 - w1_active, 4)
        sc = results[sc_choice]
        mcda = selector.evaluate(sc.pareto_front, (w1_active, w2_active))
        best_plan = sc.pareto_front[mcda.selected_idx]

        pareto_df = pd.DataFrame(
            [
                {
                    "Альтернатива": f"u_{i + 1}" + (" ★" if i == mcda.selected_idx else ""),
                    "Комплекти z, шт.": p.kits,
                    "Вартість F₂, ум. од.": round(p.total_value, 2),
                    "Відходи W, м": round(p.total_waste, 2),
                    "μ(Q₁^н.д.)": mcda.nd_q1[i],
                    "μ(Q₂^н.д.)": mcda.nd_q2[i],
                    "μ_н.д. (перетин)": mcda.mu_nd[i],
                }
                for i, p in enumerate(sc.pareto_front)
            ]
        )

        col_p1, col_p2 = st.columns([1.15, 1.0])
        with col_p1:
            st.markdown("**Таблиця Парето-оптимальних альтернатив і ступенів недомінованості:**")
            st.dataframe(pareto_df, use_container_width=True, hide_index=True)
        with col_p2:
            st.pyplot(plot_pareto_front(sc, mcda, theme=chart_theme))

        with st.expander("Проміжні матриці нечітких відношень переваги (R₁, R₂, Q₁, Q₂)", expanded=False):
            alt_labels = [f"u_{i + 1}" for i in range(len(sc.pareto_front))]
            mt1, mt2, mt3, mt4 = st.tabs(
                ["Матриця R₁ (комплекти)", "Матриця R₂ (вартість)", "Згортка Q₁ = R₁ ∩ R₂", "Згортка Q₂ = ω₁R₁ + ω₂R₂"]
            )
            with mt1:
                st.dataframe(pd.DataFrame(mcda.r1, index=alt_labels, columns=alt_labels), use_container_width=True)
            with mt2:
                st.dataframe(pd.DataFrame(mcda.r2, index=alt_labels, columns=alt_labels), use_container_width=True)
            with mt3:
                st.dataframe(pd.DataFrame(mcda.q1, index=alt_labels, columns=alt_labels), use_container_width=True)
            with mt4:
                st.dataframe(pd.DataFrame(mcda.q2, index=alt_labels, columns=alt_labels), use_container_width=True)

        st.divider()
        st.subheader(f"Підсумкове завдання на розкрій для цеху (обрано альтернативу u_{mcda.selected_idx + 1})")

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Випуск комплектів", f"{best_plan.kits} шт.")
        r2.metric("Сумарна вартість деталей", f"{best_plan.total_value:.2f} ум. од.")
        r3.metric("Сумарні відходи", f"{best_plan.total_waste:.1f} м ({best_plan.waste_percent}%)")
        r4.metric("Ступінь недомінованості μ_н.д.", f"{mcda.mu_nd[mcda.selected_idx]:.4f}")

        order_df = _workshop_order_df(sc, best_plan, sc.stock_lengths, active_data.part_lengths)
        st.dataframe(order_df, use_container_width=True, hide_index=True)
        st.pyplot(
            plot_cutting_plan(
                sc,
                best_plan,
                active_data.part_lengths,
                f"Рекомендована карта розкрою для цеху · {sc.name} (u_{mcda.selected_idx + 1})",
                theme=chart_theme,
            )
        )

        csv_bytes = order_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "Завантажити виробничу карту розкрою (CSV для Excel)",
            data=csv_bytes,
            file_name=f"cutting_order_{sc_choice}.csv",
            mime="text/csv",
        )

    # ==================== ВКЛАДКА 4: АНАЛІЗ ЧУТЛИВОСТІ ====================
    with tab4:
        st.info(
            "**Мета етапу:** перевірити стійкість планів розкрою до зміни рівня недомінованості $\\alpha_0$ "
            "(динаміка інтервалу між песимістичним та оптимістичним сценаріями) та до варіації запасів напівфабрикатів на складі."
        )

        sens_alpha = solver.run_alpha_sensitivity(active_data)
        st.subheader("1. Вплив рівня недомінованості α₀ на межі оцінок НМП")
        st.pyplot(plot_alpha_sensitivity(sens_alpha, current_alpha=active_data.alpha_level, theme=chart_theme))

        rename_alpha = {
            "alpha": "Рівень α₀",
            "z_pess": "z* песиміст, шт.",
            "z_opt": "z* оптиміст, шт.",
            "f2_pess": "F₂* песиміст",
            "f2_opt": "F₂* оптиміст",
            "f2_at_z_pess": "F₂ при z* (пес.)",
            "f2_at_z_opt": "F₂ при z* (опт.)",
        }
        for i in range(m_batches):
            rename_alpha[f"a{i + 1}_min"] = f"α_{i + 1}⁻ (пес.), м"
            rename_alpha[f"a{i + 1}_max"] = f"α_{i + 1}⁺ (опт.), м"

        sens_alpha_df = pd.DataFrame(sens_alpha).rename(columns=rename_alpha)
        st.dataframe(sens_alpha_df, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("2. Чутливість детермінованого плану до варіації запасів партій (Δaᵢ)")
        stock_sens_list = [solver.run_stock_sensitivity(active_data, i) for i in range(m_batches)]
        st.pyplot(
            plot_stock_sensitivity(
                stock_sens_list,
                active_data.stock_counts,
                active_data.crisp_lengths,
                theme=chart_theme,
            )
        )

        cols_s = st.columns(min(3, m_batches))
        for i in range(m_batches):
            with cols_s[i % len(cols_s)]:
                st.markdown(f"**Зміна обсягу {i + 1}-ї партії** (поточно $a_{i + 1} = {active_data.stock_counts[i]}$ шт.)")
                df_si = pd.DataFrame(stock_sens_list[i]).rename(
                    columns={
                        "delta": f"Приріст Δa_{i + 1}, шт.",
                        "batch_count": f"Запас a_{i + 1}, шт.",
                        "z_lp": "ЛП-межа z_ЛП",
                        "z_int": "Комплекти z*, шт.",
                        "f2_at_z": "Вартість F₂ при z*",
                        "waste_at_z": "Відходи W, м",
                    }
                )
                st.dataframe(df_si, use_container_width=True, hide_index=True)

    # ==================== ВКЛАДКА 5: ЄДИНИЙ ЦЕНТР КЕРУВАННЯ ДАНИМИ ТА ЕКСПОРТ ====================
    with tab5:
        st.info(
            "**Мета етапу:** єдиний центр керування вхідними даними моделі. Тут можна завантажити власний `.json`-файл, "
            "відредагувати, додати або видалити партії та деталі у таблицях (довільна розмірність $m \\times l$), "
            "або вивантажити повний звіт розрахунків."
        )

        top_io1, top_io2 = st.columns([2.2, 1.0])
        with top_io1:
            uploaded = st.file_uploader(
                "Імпортувати файл конфігурації (.json)",
                type=["json"],
                help="Завантажте JSON-файл із параметрами партій, деталей і нечітких допусків.",
            )
            if uploaded is not None:
                file_sig = f"{uploaded.name}:{uploaded.size}"
                if st.session_state.get("last_uploaded_sig") != file_sig:
                    try:
                        payload = json.loads(uploaded.read().decode("utf-8"))
                        loaded = CuttingProblemData.from_dict(payload)
                        st.session_state.problem_data = loaded
                        st.session_state.alpha_level = float(loaded.alpha_level)
                        st.session_state.w1_weight = float(loaded.weights[0])
                        st.session_state.data_version += 1
                        st.session_state.last_uploaded_sig = file_sig
                        st.success("Конфігурацію успішно завантажено та застосовано.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Некоректна структура JSON: {exc}")
        with top_io2:
            st.write("")
            st.write("")
            if st.button("Відновити базовий набір даних", use_container_width=True):
                default_data = load_problem_from_json(DEFAULT_JSON)
                st.session_state.problem_data = default_data
                st.session_state.alpha_level = float(default_data.alpha_level)
                st.session_state.w1_weight = float(default_data.weights[0])
                st.session_state.optimism_k = 0.50
                st.session_state.data_version += 1
                st.session_state.last_uploaded_sig = None
                st.rerun()

        st.divider()
        ed1, ed2 = st.columns(2)
        with ed1:
            st.markdown("**Партії напівфабрикатів** *(можна додавати / видаляти рядки)*")
            batches_df = pd.DataFrame(
                {
                    "К-сть aᵢ (шт.)": active_data.stock_counts,
                    "Довжина αᵢ (м)": active_data.crisp_lengths,
                    "Мода ᾱᵢ (м)": active_data.fuzzy_alpha_bar,
                }
            )
            edited_batches = st.data_editor(
                batches_df,
                num_rows="dynamic",
                use_container_width=True,
                key=f"ed_batches_v{ver}",
            )

        with ed2:
            st.markdown("**Типорозміри деталей і комплект** *(можна додавати / видаляти рядки)*")
            parts_df = pd.DataFrame(
                {
                    "Довжина tᵣ (м)": active_data.part_lengths,
                    "У компл. kᵣ": active_data.kit_counts,
                    "Ціна c̄ᵣ": active_data.fuzzy_c_bar,
                    "Розсіювання σᵣ": active_data.fuzzy_sigma,
                }
            )
            edited_parts = st.data_editor(
                parts_df,
                num_rows="dynamic",
                use_container_width=True,
                key=f"ed_parts_v{ver}",
            )

        if st.button("Застосувати відредаговані параметри", type="primary"):
            try:
                clean_b = edited_batches.dropna(how="all")
                clean_p = edited_parts.dropna(how="all")
                if clean_b.isna().any().any() or clean_p.isna().any().any():
                    raise ValueError("Заповніть усі комірки у доданих рядках перед застосуванням.")
                updated = CuttingProblemData(
                    stock_counts=[int(v) for v in clean_b["К-сть aᵢ (шт.)"].tolist()],
                    crisp_lengths=[float(v) for v in clean_b["Довжина αᵢ (м)"].tolist()],
                    part_lengths=[float(v) for v in clean_p["Довжина tᵣ (м)"].tolist()],
                    kit_counts=[int(v) for v in clean_p["У компл. kᵣ"].tolist()],
                    fuzzy_alpha_bar=[float(v) for v in clean_b["Мода ᾱᵢ (м)"].tolist()],
                    fuzzy_c_bar=[float(v) for v in clean_p["Ціна c̄ᵣ"].tolist()],
                    fuzzy_sigma=[float(v) for v in clean_p["Розсіювання σᵣ"].tolist()],
                    alpha_level=active_data.alpha_level,
                    weights=active_data.weights,
                )
                updated.validate()
                st.session_state.problem_data = updated
                st.session_state.data_version += 1
                st.success("Параметри оновлено. Усі вкладки перераховано.")
                st.rerun()
            except Exception as exc:
                st.error(f"Помилка валідації: {exc}")

        st.divider()
        with st.expander("Переглянути технічну JSON-конфігурацію", expanded=False):
            st.code(json.dumps(active_data.to_dict(), indent=2, ensure_ascii=False), language="json")

        export_payload = {
            "input": active_data.to_dict(),
            "scenarios": {
                k: {
                    "name": v.name,
                    "z_lp": v.z_lp,
                    "x_lp": v.x_lp,
                    "duals": v.duals,
                    "verified_optimal": v.verified_optimal,
                    "criterion_kits": v.criterion_kits.__dict__,
                    "criterion_value": v.criterion_value.__dict__,
                }
                for k, v in results.items()
            },
        }
        col_ex1, col_ex2 = st.columns(2)
        with col_ex1:
            st.download_button(
                "Завантажити поточні вхідні дані (JSON)",
                data=json.dumps(active_data.to_dict(), indent=2, ensure_ascii=False),
                file_name="cutting_stock_input.json",
                mime="application/json",
                use_container_width=True,
            )
        with col_ex2:
            st.download_button(
                "Завантажити повний звіт розрахунків (JSON)",
                data=json.dumps(export_payload, indent=2, ensure_ascii=False),
                file_name="cutting_stock_results.json",
                mime="application/json",
                use_container_width=True,
            )

    # ==================== ВКЛАДКА 6: ДОВІДНИК, ПОСТАНОВКА, ІНСТРУКЦІЯ ТА ПРО ПРОГРАМУ ====================
    with tab6:
        sub1, sub2, sub3, sub4 = st.tabs(
            [
                "Керівництво користувача",
                "Постановка задачі (Варіант №2)",
                "Математичний довідник",
                "Про програму та розробника",
            ]
        )

        with sub1:
            st.subheader("Як користуватися системою підтримки прийняття рішень")
            st.markdown(
                """
                **Цільова аудиторія:** інженери-технологи, планувальники виробництва та керівники цехів, які вирішують
                задачу раціонального розкрою лінійних напівфабрикатів (труб, прокату, профілю, брусів) на комплекти деталей.

                **Покроковий маршрут роботи:**
                1. **Вхідні дані (вкладка 5):** перевірте активний набір параметрів у верхній панелі стану або змініть
                   кількість партій, довжини заготовок і склад комплекту в табличному редакторі (чи завантажте `.json`-файл).
                2. **Базовий план (вкладка 1):** проаналізуйте точні цілочисельні плани за двома крайніми критеріями —
                   максимумом комплектів ($F_1 = z$) та максимумом сумарної вартості деталей ($F_2$). За потреби відкрийте
                   порівняння з неперервною ЛП-релаксацією та оцініть дефіцитність кожної партії за тіньовими цінами $y_i^*$.
                3. **Аналіз нечіткості (вкладка 2):** задайте рівень недомінованості $\\alpha_0$ (типово $0{,}80$) і коефіцієнт
                   оптимізму ОПР $k \\in [0; 1]$. Система побудує межі для песимістичної та оптимістичної стратегій і сформує
                   реальний фізичний план розкрою для проміжного рівня оптимізму $k$.
                4. **Вибір фінального плану для цеху (вкладка 3):** оберіть сценарій та профіль пріоритетів ОПР ($\\omega_1, \\omega_2$).
                   Система обере найкращий компроміс на Парето-фронті за методом нечіткого відношення переваги, покаже проміжні
                   матриці $R_1, R_2, Q_1, Q_2$ та сформує готову **виробничу карту розкрою** з експортом у CSV для Excel.
                5. **Аналіз чутливості (вкладка 4):** оцініть, як звужується інтервал невизначеності зі зростанням $\\alpha_0$
                   та наскільки зросте випуск комплектів при докупці заготовок кожної партії.
                """
            )

        with sub2:
            st.subheader("Змістовна постановка задачі курсової роботи (Тема №6, Варіант №2)")
            st.markdown(
                """
                **Умова задачі:** на підприємство надходять напівфабрикати у вигляді $m$ партій, що містять
                $a_1, \\dots, a_m$ одиниць однакового розміру $\\alpha_1, \\dots, \\alpha_m$ відповідно. Із них виготовляють
                комплекти деталей, до кожного з яких входить $k_1$ деталей розміру $t_1$, $k_2$ деталей розміру $t_2$, ...,
                $k_l$ деталей розміру $t_l$. Потрібно скласти цілочисельний план розкрою, що забезпечує:
                1. Максимізацію сумарного числа виготовлених комплектів ($F_1 = z \\to \\max$);
                2. Максимізацію сумарної вартості випуску деталей ($F_2 \\to \\max$);
                3. Побудову моделі задачі нечіткого математичного програмування (НМП) та знаходження підмножини альтернатив,
                   недомінованих зі ступенем $\\eta_{\\text{н.д.}} \\ge 0{,}8$, зокрема розв'язків для **песимістичної**
                   та **оптимістичної** стратегій ОПР.
                """
            )

            col_t1, col_t2 = st.columns(2)
            with col_t1:
                st.markdown("**Таблиця вихідних даних чіткої постановки (Табл. 17, Варіант №2):**")
                t17_df = pd.DataFrame(
                    {
                        "Параметр": [
                            "Кількість партій (m)",
                            "Обсяг 1-ї партії (a₁)",
                            "Обсяг 2-ї партії (a₂)",
                            "Довжина 1-ї партії (α₁)",
                            "Довжина 2-ї партії (α₂)",
                            "Типорозмірів деталей (l)",
                            "Деталей 1-го типу в комплекті (k₁)",
                            "Деталей 2-го типу в комплекті (k₂)",
                            "Довжина деталі 1-го типу (t₁)",
                            "Довжина деталі 2-го типу (t₂)",
                        ],
                        "Значення": ["2 шт.", "45 шт.", "38 шт.", "130 м", "89 м", "2 шт.", "9 шт.", "7 шт.", "15 м", "24 м"],
                    }
                )
                st.dataframe(t17_df, use_container_width=True, hide_index=True)

            with col_t2:
                st.markdown("**Параметри нечітких чисел (Табл. 18, Варіант №2):**")
                t18_df = pd.DataFrame(
                    {
                        "Нечіткий параметр": [
                            "Модальна довжина 1-ї партії (ᾱ₁)",
                            "Модальна довжина 2-ї партії (ᾱ₂)",
                            "Модальна вартість деталі 1 (c̄₁)",
                            "Модальна вартість деталі 2 (c̄₂)",
                            "Розсіювання вартості деталі 1 (σ₁)",
                            "Розсіювання вартості деталі 2 (σ₂)",
                        ],
                        "Значення": ["120 м", "90 м", "2 ум. од.", "3 ум. од.", "1 ум. од.", "1 ум. од."],
                    }
                )
                st.dataframe(t18_df, use_container_width=True, hide_index=True)

                st.info(
                    "**Як дані таблиць відображено в системі:** у базовій конфігурації (`data_variant2.json`) "
                    "розміри з Табл. 17 ($130$ м і $89$ м) використовуються на **Вкладці 1 (Детермінована модель)**, "
                    "а модальні значення та параметри функцій належності з Табл. 18 ($120$ м і $90$ м, $\\bar{c} = (2; 3)$, "
                    "$\\sigma = (1; 1)$) — на **Вкладці 2 (Нечітка модель НМП)** для побудови песимістичної, модальної "
                    "та оптимістичної стратегій."
                )

        with sub3:
            st.subheader("Теоретичний довідник (математичний апарат)")
            ref_c1, ref_c2 = st.columns(2)
            with ref_c1:
                st.markdown("**1. Раціональні способи розкрою та модель ЦЛП**")
                st.markdown(
                    "Спосіб розкрою $d_{ij} = (d_{ij}^{(1)}, \\dots, d_{ij}^{(l)})$ заготовки довжиною $\\alpha_i$ "
                    "вважається раціональним, якщо залишок (відхід) менший за мінімальну довжину деталі:"
                )
                st.latex(r"0 \le w_{ij} = \alpha_i - \sum_{r=1}^{l} d_{ij}^{(r)} t_r < \min_{r} t_r")
                st.markdown(
                    "Цільові функції — кількість повних комплектів $F_1 = z$ та сумарна вартість деталей "
                    "$F_2 = \\sum_{i,j} v_{ij} x_{ij}$ за обмежень:"
                )
                st.latex(
                    r"\sum_{j=1}^{n_i} x_{ij} \le a_i, \quad "
                    r"\sum_{i,j} d_{ij}^{(r)} x_{ij} - k_r z \ge 0, \quad "
                    r"x_{ij}, z \in \mathbb{Z}_+"
                )
                st.markdown(
                    "Оптимізація виконується методом гілок та відсічень (*Branch-and-Cut*, солвер HiGHS), "
                    "а двоїсті оцінки $y_i^*$ неперервної ЛП-релаксації характеризують дефіцитність партій і деталей."
                )

            with ref_c2:
                st.markdown("**2. Нечітке математичне програмування (НМП) та НВП**")
                st.markdown(
                    "Нечіткі довжини $\\tilde{\\alpha}_i$ та вартості $\\tilde{c}_r$ описуються функціями належності:"
                )
                st.latex(
                    r"\mu_i(\alpha_i) = \frac{1}{1 + \left(\frac{\alpha_i - \bar{\alpha}_i}{\bar{\alpha}_i}\right)^2}, \quad "
                    r"\nu_r(c_r) = \exp\!\left(-\frac{(c_r - \bar{c}_r)^2}{2\sigma_r^2}\right)"
                )
                st.markdown(
                    "Множини рівня $\\alpha_0$ (для альтернатив зі ступенем недомінованості $\\eta_{\\text{н.д.}} \\ge \\alpha_0$) "
                    "задають межі **песимістичної** ($\\alpha^-, c^-$) та **оптимістичної** ($\\alpha^+, c^+$) стратегій:"
                )
                st.latex(
                    r"\alpha_i^{\mp} = \bar{\alpha}_i\!\left(1 \mp \sqrt{\frac{1-\alpha_0}{\alpha_0}}\right), \quad "
                    r"c_r^{\mp} = \bar{c}_r \mp \sigma_r\sqrt{2\ln\frac{1}{\alpha_0}}"
                )
                st.markdown(
                    "Узгодження двох критеріїв на Парето-фронті виконується через згортки нечітких відношень переваги "
                    "$Q_1 = R_1 \\cap R_2$ та $Q_2 = \\omega_1 R_1 + \\omega_2 R_2$ із вибором альтернативи, що максимізує "
                    "$\\mu_{\\text{н.д.}}(u) = \\min\\{\\mu_{Q_1}^{\\text{н.д.}}(u),\\, \\mu_{Q_2}^{\\text{н.д.}}(u)\\}$."
                )

        with sub4:
            st.subheader("Про програму та розробника")
            with st.container(border=True):
                st.markdown(
                    """
                    **Назва програмного продукту:** Система підтримки прийняття рішень для оптимізації лінійного розкрою напівфабрикатів.

                    **Розробник:** Качковська В. О., студентка 4 курсу групи КІ-32 спеціальності 122 «Комп’ютерні науки»
                    Навчально-наукового інституту прикладного системного аналізу КПІ ім. Ігоря Сікорського.

                    **Академічний контекст:** Програмний продукт розроблено в межах виконання курсової роботи з дисципліни
                    «Теорія прийняття рішень» за **темою №6 «Дослідження завдання мінімізації відходів при розкрої матеріалу»**.

                    **Базова конфігурація:** Попередньо завантажений набір даних (`data_variant2.json`), що відновлюється
                    кнопкою «Відновити базовий набір даних» на вкладці «5. Вхідні дані та експорт», відповідає умовам
                    **варіанта №2** індивідуального завдання. Водночас система є універсальною та підтримує довільну
                    кількість партій і типорозмірів деталей через інтерактивний табличний редактор або завантаження JSON-файлів.

                    **Технологічний стек:** Python 3, SciPy (солвер HiGHS), NumPy, Pandas, Matplotlib, Streamlit.
                    """
                )


if __name__ == "__main__":
    main()