#!/usr/bin/env python3
"""Genera figuras SVG y PNG de acuerdo SHAP vs Permutation (estilo Reu.md) y desempeño nested CV."""

from __future__ import annotations

import html
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
NESTED_ROOT = ROOT / "Data" / "resultados" / "nested_cv"
FIG_DIR = NESTED_ROOT / "figuras"

TASKS = [
    ("clasificacion_fuente", None, "clasificacion_fuente", "Fuente (DFB vs USPL)"),
    ("distancia_multiclase", None, "distancia_multiclase", "Distancia multiclase (0, 2, 20, 40 km)"),
    ("distancia_one_vs_all", "0", "ova_0km", "One-vs-all: 0 km vs resto"),
    ("distancia_one_vs_all", "2", "ova_2km", "One-vs-all: 2 km vs resto"),
    ("distancia_one_vs_all", "20", "ova_20km", "One-vs-all: 20 km vs resto"),
    ("distancia_one_vs_all", "40", "ova_40km", "One-vs-all: 40 km vs resto"),
]
WINDOWS = [1024, 4096, 16384, 65536, 131072, 262144, 327680]
FS_HZ = 937500
WINDOW_LABELS = ["1K", "4K", "16K", "64K", "131K", "262K", "328K"]
MODEL_COLORS = {
    "XGBoost": "#0d9488",
    "SVM": "#2563eb",
    "KNN": "#d97706",
    "DT": "#7c3aed",
    "MLP": "#dc2626",
}
SELECTOR_LABELS = {
    "correlation": "Filtro de correlación",
    "anova": "ANOVA F",
    "chi2": "chi²",
    "mutual_info": "Información mutua",
}


def esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def fmt_int(n: int) -> str:
    return f"{int(n):,}".replace(",", " ")


def fmt_num(x: float, dec: int = 3) -> str:
    return f"{x:.{dec}f}".replace(".", ",")


def task_dir(t_name: str, target: str | None, w: int, selector: str = "anova") -> Path:
    d = NESTED_ROOT / f"selector_{selector}" / t_name
    if target is not None:
        d = d / f"clase_{target}_vs_resto"
    return d / f"n{w}_fs{FS_HZ}_wpc4"


def render_png(svg_path: Path, width: int = 2200) -> None:
    rsvg = shutil.which("rsvg-convert")
    if rsvg is None:
        return
    png_path = svg_path.with_suffix(".png")
    subprocess.run(
        [rsvg, "-w", str(width), str(svg_path), "-o", str(png_path)],
        check=True,
    )


def draw_slope_panel(
    lines: list[str],
    x0: float,
    y0: float,
    panel_title: str,
    perm_top: list[str],
    shap_top: list[str],
    jaccard_mean: float,
) -> None:
    """Dibuja un panel estilo Reu.md/image.png: Permutation (izq.) vs SHAP (der.) top-10."""
    panel_w = 780.0
    panel_h = 370.0
    axis_x = x0 + 46.0
    plot_top = y0 + 42.0
    plot_bottom = y0 + panel_h - 62.0
    axis_bottom = plot_bottom + 24.0
    x_perm = x0 + 322.0
    x_shap = x0 + 492.0
    x_right = x0 + panel_w - 14.0

    # Subtle panel frame
    lines.append(
        f'<rect x="{x0}" y="{y0}" width="{panel_w}" height="{panel_h}" rx="8" '
        f'fill="#ffffff" stroke="#e5e7eb" stroke-width="1"/>'
    )
    # Panel title
    lines.append(
        f'<text x="{x0 + panel_w / 2:.1f}" y="{y0 + 25:.1f}" text-anchor="middle" '
        f'font-family="DejaVu Sans, sans-serif" font-size="14" font-weight="bold" fill="#111827">'
        f'{esc(panel_title)}</text>'
    )

    # Axes spines (left y-axis & bottom x-axis, just like image.png)
    lines.append(
        f'<line x1="{axis_x}" y1="{plot_top - 6}" x2="{axis_x}" y2="{axis_bottom}" '
        f'stroke="#1f2937" stroke-width="1.3"/>'
    )
    lines.append(
        f'<line x1="{axis_x}" y1="{axis_bottom}" x2="{x_right}" y2="{axis_bottom}" '
        f'stroke="#1f2937" stroke-width="1.3"/>'
    )

    # Y-axis label
    mid_y = (plot_top + plot_bottom) / 2.0
    lines.append(
        f'<text x="{x0 + 16:.1f}" y="{mid_y:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 {x0 + 16:.1f} {mid_y:.1f})" '
        f'font-family="DejaVu Sans, sans-serif" font-size="11.5" fill="#374151">'
        f'Rango (1 = más importante)</text>'
    )

    # X-axis labels & ticks
    for x_tick, lbl in ((x_perm, "Permutation"), (x_shap, "SHAP")):
        lines.append(
            f'<line x1="{x_tick}" y1="{axis_bottom}" x2="{x_tick}" y2="{axis_bottom + 6}" '
            f'stroke="#1f2937" stroke-width="1.2"/>'
        )
        lines.append(
            f'<text x="{x_tick}" y="{axis_bottom + 21}" text-anchor="middle" '
            f'font-family="DejaVu Sans, sans-serif" font-size="12.5" font-weight="bold" fill="#1f2937">'
            f'{lbl}</text>'
        )

    # Rank y-positions (1 at top, 10 at bottom)
    y_step = (plot_bottom - plot_top) / 9.0
    y_pos = [plot_top + i * y_step for i in range(10)]

    for idx, y in enumerate(y_pos):
        lines.append(
            f'<line x1="{axis_x - 4}" y1="{y:.1f}" x2="{axis_x}" y2="{y:.1f}" '
            f'stroke="#1f2937" stroke-width="1.1"/>'
        )
        lines.append(
            f'<text x="{axis_x - 8}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-family="DejaVu Sans, sans-serif" font-size="11" fill="#374151">{idx + 1}</text>'
        )

    shared = set(perm_top) & set(shap_top)
    perm_rank = {f: i for i, f in enumerate(perm_top)}
    shap_rank = {f: i for i, f in enumerate(shap_top)}

    teal = "#0d9488"
    muted = "#9ca3af"
    muted_dot = "#b8c0cc"

    # Draw connecting lines first for shared features
    for feat in shared:
        yp = y_pos[perm_rank[feat]]
        ys = y_pos[shap_rank[feat]]
        lines.append(
            f'<line x1="{x_perm:.1f}" y1="{yp:.1f}" x2="{x_shap:.1f}" y2="{ys:.1f}" '
            f'stroke="{teal}" stroke-width="2.4" stroke-linecap="round"/>'
        )

    # Draw left (Permutation) dots & labels
    for i, feat in enumerate(perm_top):
        y = y_pos[i]
        is_shared = feat in shared
        color = teal if is_shared else muted
        dot_color = teal if is_shared else muted_dot
        weight = "bold" if is_shared else "normal"
        r = "4.4" if is_shared else "3.8"
        lines.append(f'<circle cx="{x_perm:.1f}" cy="{y:.1f}" r="{r}" fill="{dot_color}"/>')
        lines.append(
            f'<text x="{x_perm - 9:.1f}" y="{y + 3.5:.1f}" text-anchor="end" '
            f'font-family="DejaVu Sans, sans-serif" font-size="10.2" font-weight="{weight}" fill="{color}">'
            f'{esc(feat)}</text>'
        )

    # Draw right (SHAP) dots & labels
    for i, feat in enumerate(shap_top):
        y = y_pos[i]
        is_shared = feat in shared
        color = teal if is_shared else muted
        dot_color = teal if is_shared else muted_dot
        weight = "bold" if is_shared else "normal"
        r = "4.4" if is_shared else "3.8"
        lines.append(f'<circle cx="{x_shap:.1f}" cy="{y:.1f}" r="{r}" fill="{dot_color}"/>')
        lines.append(
            f'<text x="{x_shap + 9:.1f}" y="{y + 3.5:.1f}" text-anchor="start" '
            f'font-family="DejaVu Sans, sans-serif" font-size="10.2" font-weight="{weight}" fill="{color}">'
            f'{esc(feat)}</text>'
        )

    # Shared count summary at bottom center
    summary_color = teal if len(shared) >= 5 else "#374151"
    lines.append(
        f'<text x="{(x_perm + x_shap) / 2:.1f}" y="{axis_bottom - 6:.1f}" text-anchor="middle" '
        f'font-family="DejaVu Sans, sans-serif" font-size="11.5" font-weight="bold" fill="{summary_color}">'
        f'{len(shared)}/10 compartidas (J={fmt_num(jaccard_mean, 2)})</text>'
    )


def draw_summary_bar_panel(
    lines: list[str],
    x0: float,
    y0: float,
    panel_title: str,
    model_rows: list[dict],
) -> None:
    """Sexto panel de cada tarea: compara F1 macro y Jaccard@10 por modelo."""
    panel_w = 780.0
    panel_h = 370.0
    lines.append(
        f'<rect x="{x0}" y="{y0}" width="{panel_w}" height="{panel_h}" rx="8" '
        f'fill="#ffffff" stroke="#e5e7eb" stroke-width="1"/>'
    )
    lines.append(
        f'<text x="{x0 + panel_w / 2:.1f}" y="{y0 + 25:.1f}" text-anchor="middle" '
        f'font-family="DejaVu Sans, sans-serif" font-size="14" font-weight="bold" fill="#111827">'
        f'{esc(panel_title)}</text>'
    )

    gx0 = x0 + 135.0
    gx1 = x0 + panel_w - 60.0
    gw = gx1 - gx0
    gy0 = y0 + 68.0
    row_h = 48.0

    # Grid lines 0.0 to 1.0
    for tick in (0.0, 0.25, 0.50, 0.75, 1.0):
        tx = gx0 + tick * gw
        lines.append(
            f'<line x1="{tx:.1f}" y1="{gy0 - 8:.1f}" x2="{tx:.1f}" y2="{gy0 + 5 * row_h - 6:.1f}" '
            f'stroke="#e5e7eb" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{tx:.1f}" y="{gy0 + 5 * row_h + 12:.1f}" text-anchor="middle" '
            f'font-family="DejaVu Sans, sans-serif" font-size="10.5" fill="#4b5563">{fmt_num(tick, 2)}</text>'
        )

    # Legend
    lines.append(f'<rect x="{gx0}" y="{y0 + 41}" width="12" height="10" rx="2" fill="#1e3a5f"/>')
    lines.append(
        f'<text x="{gx0 + 17}" y="{y0 + 50}" font-family="DejaVu Sans, sans-serif" font-size="11" fill="#374151">'
        f'F1 macro (5-fold nested CV)</text>'
    )
    lines.append(f'<rect x="{gx0 + 220}" y="{y0 + 41}" width="12" height="10" rx="2" fill="#0d9488"/>')
    lines.append(
        f'<text x="{gx0 + 237}" y="{y0 + 50}" font-family="DejaVu Sans, sans-serif" font-size="11" fill="#374151">'
        f'Acuerdo Jaccard@10 (SHAP vs Permutation)</text>'
    )

    for i, r in enumerate(model_rows):
        ry = gy0 + i * row_h
        lines.append(
            f'<text x="{gx0 - 12:.1f}" y="{ry + 14:.1f}" text-anchor="end" '
            f'font-family="DejaVu Sans, sans-serif" font-size="12" font-weight="bold" fill="#111827">'
            f'{esc(r["modelo"])}</text>'
        )
        lines.append(
            f'<text x="{gx0 - 12:.1f}" y="{ry + 28:.1f}" text-anchor="end" '
            f'font-family="DejaVu Sans, sans-serif" font-size="10" fill="#6b7280">'
            f'n={fmt_int(r["window"])}</text>'
        )
        w_f1 = max(2.0, r["f1"] * gw)
        w_jc = max(2.0, r["jaccard"] * gw)
        lines.append(f'<rect x="{gx0:.1f}" y="{ry + 2:.1f}" width="{w_f1:.1f}" height="14" rx="2" fill="#1e3a5f"/>')
        lines.append(
            f'<text x="{gx0 + w_f1 + 6:.1f}" y="{ry + 13:.1f}" '
            f'font-family="DejaVu Sans, sans-serif" font-size="10.5" fill="#1e3a5f" font-weight="bold">'
            f'{fmt_num(r["f1"], 3)}</text>'
        )
        lines.append(f'<rect x="{gx0:.1f}" y="{ry + 19:.1f}" width="{w_jc:.1f}" height="14" rx="2" fill="#0d9488"/>')
        lines.append(
            f'<text x="{gx0 + w_jc + 6:.1f}" y="{ry + 30:.1f}" '
            f'font-family="DejaVu Sans, sans-serif" font-size="10.5" fill="#0d9488" font-weight="bold">'
            f'{fmt_num(r["jaccard"], 3)} ({r["shared"]}/10)</text>'
        )


def build_agreement_figures(res_df: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Figura resumen: mejores modelos por tarea (6 paneles, 3x2)
    margin_x = 32.0
    gap_x = 28.0
    panel_w = 780.0
    panel_h = 370.0
    gap_y = 26.0
    top_header = 82.0
    total_w = margin_x * 2 + panel_w * 2 + gap_x
    total_h = top_header + panel_h * 3 + gap_y * 2 + 28.0

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(total_w)}" height="{int(total_h)}" '
        f'viewBox="0 0 {int(total_w)} {int(total_h)}">',
        '<rect width="100%" height="100%" fill="#f8fafc"/>',
        f'<text x="{total_w / 2:.1f}" y="36" text-anchor="middle" font-family="DejaVu Sans, sans-serif" '
        f'font-size="21" font-weight="bold" fill="#0f172a">'
        f'Acuerdo top-10 entre Permutation y SHAP — Mejor modelo por tarea (Nested CV)</text>',
        f'<text x="{total_w / 2:.1f}" y="60" text-anchor="middle" font-family="DejaVu Sans, sans-serif" '
        f'font-size="13" fill="#475569">'
        f'Líneas verdes conectan variables presentes en ambos Top 10 (promedios de 5 folds externos); '
        f'J indica Jaccard@10 medio por fold</text>',
    ]

    for idx, (t_name, target, slug, label) in enumerate(TASKS):
        sub = res_df[res_df["task_slug"] == slug].sort_values("f1_macro_mean", ascending=False)
        best = sub.iloc[0]
        m = best["modelo"]
        w = int(best["window"])
        d = task_dir(t_name, target, w)
        sh_df = pd.read_csv(d / "shap_permutation_resumen.csv")
        jc_df = pd.read_csv(d / "jaccard_topk_resumen.csv")
        m_sh = sh_df[sh_df["modelo"] == m]
        perm_top = m_sh.sort_values("permutation_f1_drop_mean", ascending=False).head(10)["feature"].tolist()
        shap_top = m_sh.sort_values("shap_mean_abs_mean", ascending=False).head(10)["feature"].tolist()
        j10 = float(jc_df[(jc_df["modelo"] == m) & (jc_df["k"] == 10)]["jaccard_mean"].iloc[0])

        col = idx % 2
        row = idx // 2
        x0 = margin_x + col * (panel_w + gap_x)
        y0 = top_header + row * (panel_h + gap_y)
        title = f"{label} — {m} (n={fmt_int(w)}, F1={fmt_num(best['f1_macro_mean'])})"
        draw_slope_panel(lines, x0, y0, title, perm_top, shap_top, j10)

    lines.append("</svg>")
    out_best = FIG_DIR / "acuerdo_top10_mejores_por_tarea.svg"
    out_best.write_text("\n".join(lines), encoding="utf-8")
    render_png(out_best, width=2200)

    # 2. Una figura por tarea (5 modelos + 1 panel resumen, 3x2)
    for t_name, target, slug, label in TASKS:
        sub_t = res_df[res_df["task_slug"] == slug]
        idx_best = sub_t.groupby("modelo")["f1_macro_mean"].idxmax()
        best_models = sub_t.loc[idx_best].sort_values("f1_macro_mean", ascending=False)

        t_lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(total_w)}" height="{int(total_h)}" '
            f'viewBox="0 0 {int(total_w)} {int(total_h)}">',
            '<rect width="100%" height="100%" fill="#f8fafc"/>',
            f'<text x="{total_w / 2:.1f}" y="36" text-anchor="middle" font-family="DejaVu Sans, sans-serif" '
            f'font-size="21" font-weight="bold" fill="#0f172a">'
            f'{esc(label)}: acuerdo top-10 entre Permutation y SHAP por modelo</text>',
            f'<text x="{total_w / 2:.1f}" y="60" text-anchor="middle" font-family="DejaVu Sans, sans-serif" '
            f'font-size="13" fill="#475569">'
            f'Cada panel muestra la ventana óptima del modelo en esta tarea; '
            f'líneas verdes = variables compartidas en ambos Top 10</text>',
        ]

        summary_rows = []
        for idx, (_, mr) in enumerate(best_models.iterrows()):
            m = mr["modelo"]
            w = int(mr["window"])
            d = task_dir(t_name, target, w)
            sh_df = pd.read_csv(d / "shap_permutation_resumen.csv")
            jc_df = pd.read_csv(d / "jaccard_topk_resumen.csv")
            m_sh = sh_df[sh_df["modelo"] == m]
            perm_top = m_sh.sort_values("permutation_f1_drop_mean", ascending=False).head(10)["feature"].tolist()
            shap_top = m_sh.sort_values("shap_mean_abs_mean", ascending=False).head(10)["feature"].tolist()
            j10 = float(jc_df[(jc_df["modelo"] == m) & (jc_df["k"] == 10)]["jaccard_mean"].iloc[0])

            col = idx % 2
            row = idx // 2
            x0 = margin_x + col * (panel_w + gap_x)
            y0 = top_header + row * (panel_h + gap_y)
            title = f"{m} (ventana óptima: {fmt_int(w)} muestras; F1={fmt_num(mr['f1_macro_mean'])})"
            draw_slope_panel(t_lines, x0, y0, title, perm_top, shap_top, j10)
            summary_rows.append(
                {
                    "modelo": m,
                    "window": w,
                    "f1": float(mr["f1_macro_mean"]),
                    "jaccard": j10,
                    "shared": len(set(perm_top) & set(shap_top)),
                }
            )

        # 6th panel: summary bar comparison
        x0 = margin_x + 1 * (panel_w + gap_x)
        y0 = top_header + 2 * (panel_h + gap_y)
        draw_summary_bar_panel(
            t_lines,
            x0,
            y0,
            f"Resumen de desempeño y acuerdo ({label})",
            summary_rows,
        )
        t_lines.append("</svg>")
        out_t = FIG_DIR / f"acuerdo_top10_{slug}.svg"
        out_t.write_text("\n".join(t_lines), encoding="utf-8")
        render_png(out_t, width=2200)


def build_window_sweep_figure(res_df: pd.DataFrame, selector: str = "anova") -> None:
    """Figura 3x2 con curvas de F1 macro vs longitud de ventana para las 6 tareas y 5 modelos."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    margin_x = 40.0
    gap_x = 46.0
    panel_w = 540.0
    panel_h = 300.0
    gap_y = 42.0
    top_header = 96.0
    total_w = margin_x * 2 + panel_w * 2 + gap_x
    total_h = top_header + panel_h * 3 + gap_y * 2 + 30.0

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(total_w)}" height="{int(total_h)}" '
        f'viewBox="0 0 {int(total_w)} {int(total_h)}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{total_w / 2:.1f}" y="36" text-anchor="middle" font-family="DejaVu Sans, sans-serif" '
        f'font-size="20" font-weight="bold" fill="#0f172a">'
        f'Desempeño Nested CV — {esc(SELECTOR_LABELS[selector])} (F1 macro) por ventana, tarea y modelo</text>',
    ]

    # Top legend
    models_order = ["XGBoost", "SVM", "KNN", "DT", "MLP"]
    leg_x0 = total_w / 2.0 - 250.0
    for i, m in enumerate(models_order):
        lx = leg_x0 + i * 105.0
        c = MODEL_COLORS[m]
        lines.append(f'<line x1="{lx}" y1="64" x2="{lx + 20}" y2="64" stroke="{c}" stroke-width="3"/>')
        lines.append(f'<circle cx="{lx + 10}" cy="64" r="4" fill="{c}"/>')
        lines.append(
            f'<text x="{lx + 26}" y="68" font-family="DejaVu Sans, sans-serif" font-size="12" '
            f'font-weight="bold" fill="#1f2937">{m}</text>'
        )

    for idx, (_, _, slug, label) in enumerate(TASKS):
        col = idx % 2
        row = idx // 2
        x0 = margin_x + col * (panel_w + gap_x)
        y0 = top_header + row * (panel_h + gap_y)

        lines.append(
            f'<rect x="{x0}" y="{y0}" width="{panel_w}" height="{panel_h}" rx="6" '
            f'fill="#fafafa" stroke="#e5e7eb" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{x0 + panel_w / 2:.1f}" y="{y0 + 22}" text-anchor="middle" '
            f'font-family="DejaVu Sans, sans-serif" font-size="13.5" font-weight="bold" fill="#111827">'
            f'{esc(label)}</text>'
        )

        gx0 = x0 + 56.0
        gx1 = x0 + panel_w - 22.0
        gy0 = y0 + 38.0
        gy1 = y0 + panel_h - 42.0
        gw = gx1 - gx0
        gh = gy1 - gy0

        y_min, y_max = 0.25, 1.02
        for tick in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
            ty = gy1 - ((tick - y_min) / (y_max - y_min)) * gh
            lines.append(f'<line x1="{gx0}" y1="{ty:.1f}" x2="{gx1}" y2="{ty:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
            lines.append(
                f'<text x="{gx0 - 7}" y="{ty + 4:.1f}" text-anchor="end" '
                f'font-family="DejaVu Sans, sans-serif" font-size="10" fill="#4b5563">{fmt_num(tick, 1)}</text>'
            )

        x_step = gw / (len(WINDOWS) - 1)
        for wi, wlbl in enumerate(WINDOW_LABELS):
            tx = gx0 + wi * x_step
            lines.append(f'<line x1="{tx:.1f}" y1="{gy0}" x2="{tx:.1f}" y2="{gy1}" stroke="#f1f5f9" stroke-width="1"/>')
            lines.append(
                f'<text x="{tx:.1f}" y="{gy1 + 16:.1f}" text-anchor="middle" '
                f'font-family="DejaVu Sans, sans-serif" font-size="10" fill="#374151">{wlbl}</text>'
            )

        lines.append(f'<line x1="{gx0}" y1="{gy0}" x2="{gx0}" y2="{gy1}" stroke="#334155" stroke-width="1.2"/>')
        lines.append(f'<line x1="{gx0}" y1="{gy1}" x2="{gx1}" y2="{gy1}" stroke="#334155" stroke-width="1.2"/>')
        lines.append(
            f'<text x="{(gx0 + gx1) / 2:.1f}" y="{gy1 + 33:.1f}" text-anchor="middle" '
            f'font-family="DejaVu Sans, sans-serif" font-size="10.5" fill="#475569">Tamaño de ventana (muestras)</text>'
        )

        sub_t = res_df[res_df["task_slug"] == slug]
        for m in models_order:
            m_df = sub_t[sub_t["modelo"] == m].set_index("window").reindex(WINDOWS)
            pts = []
            for wi, w in enumerate(WINDOWS):
                val = float(m_df.loc[w, "f1_macro_mean"])
                px = gx0 + wi * x_step
                py = gy1 - ((val - y_min) / (y_max - y_min)) * gh
                pts.append((px, py))
            path_d = " ".join(
                f"{'M' if i == 0 else 'L'} {px:.1f} {py:.1f}" for i, (px, py) in enumerate(pts)
            )
            c = MODEL_COLORS[m]
            lines.append(f'<path d="{path_d}" fill="none" stroke="{c}" stroke-width="2.2"/>')
            for px, py in pts:
                lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.4" fill="{c}" stroke="#ffffff" stroke-width="0.8"/>')

    lines.append("</svg>")
    suffix = "" if selector == "anova" else f"_{selector}"
    out_perf = FIG_DIR / f"desempeno_nested_cv_ventanas{suffix}.svg"
    out_perf.write_text("\n".join(lines), encoding="utf-8")
    render_png(out_perf, width=2000)


def build_xgboost_task_window_figure(res_df: pd.DataFrame, selector: str = "anova") -> None:
    """Curvas de F1 de XGBoost: una por tarea para comparar ventanas eficientes."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    width, height = 1120.0, 650.0
    left, right, top, bottom = 110.0, 1060.0, 92.0, 535.0
    colors = ["#0d9488", "#2563eb", "#d97706", "#7c3aed", "#dc2626", "#0891b2"]
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(width)}" height="{int(height)}" viewBox="0 0 {int(width)} {int(height)}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2:.1f}" y="38" text-anchor="middle" font-family="DejaVu Sans, sans-serif" font-size="21" font-weight="bold" fill="#0f172a">XGBoost — {esc(SELECTOR_LABELS[selector])}: desempeño por ventana</text>',
        f'<text x="{width/2:.1f}" y="63" text-anchor="middle" font-family="DejaVu Sans, sans-serif" font-size="13" fill="#475569">F1 macro medio en 5 folds externos; una curva por tarea; círculo grande = ventana de mayor F1</text>',
    ]
    ymin, ymax = 0.25, 1.0
    for tick in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        y = bottom - (tick-ymin)/(ymax-ymin)*(bottom-top)
        lines.extend([
            f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" stroke="#e5e7eb"/>',
            f'<text x="{left-12}" y="{y+4:.1f}" text-anchor="end" font-family="DejaVu Sans, sans-serif" font-size="11" fill="#475569">{fmt_num(tick,1)}</text>',
        ])
    xcoords = [left+i*(right-left)/(len(WINDOWS)-1) for i in range(len(WINDOWS))]
    for x, label in zip(xcoords, WINDOW_LABELS):
        lines.extend([
            f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{bottom}" stroke="#f1f5f9"/>',
            f'<text x="{x:.1f}" y="{bottom+22}" text-anchor="middle" font-family="DejaVu Sans, sans-serif" font-size="11" fill="#374151">{label}</text>',
        ])
    lines.extend([
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#334155"/>',
        f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#334155"/>',
        f'<text x="{(left+right)/2:.1f}" y="{bottom+50}" text-anchor="middle" font-family="DejaVu Sans, sans-serif" font-size="12" fill="#475569">Tamaño de ventana (muestras)</text>',
        f'<text x="28" y="{(top+bottom)/2:.1f}" text-anchor="middle" transform="rotate(-90 28 {(top+bottom)/2:.1f})" font-family="DejaVu Sans, sans-serif" font-size="12" fill="#475569">F1 macro medio</text>',
    ])
    legend_y = 590.0
    for i, (task, _, slug, label) in enumerate(TASKS):
        sub = res_df[(res_df["task_slug"] == slug) & (res_df["modelo"] == "XGBoost")].set_index("window").reindex(WINDOWS)
        vals = sub["f1_macro_mean"].astype(float).to_numpy()
        points = [(xcoords[j], bottom-(v-ymin)/(ymax-ymin)*(bottom-top)) for j, v in enumerate(vals)]
        d = " ".join(f"{'M' if j == 0 else 'L'} {x:.1f} {y:.1f}" for j, (x,y) in enumerate(points))
        color = colors[i]
        lines.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.6"/>')
        best_idx = int(np.nanargmax(vals))
        for point_idx, (x,y) in enumerate(points):
            radius = 6.0 if point_idx == best_idx else 4.0
            stroke = "#111827" if point_idx == best_idx else "#ffffff"
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius}" fill="{color}" stroke="{stroke}" stroke-width="1.5"/>')
        lx = 70.0 + (i%3)*350.0
        ly = legend_y + (i//3)*28.0
        lines.extend([
            f'<line x1="{lx}" y1="{ly}" x2="{lx+23}" y2="{ly}" stroke="{color}" stroke-width="3"/>',
            f'<text x="{lx+31}" y="{ly+4}" font-family="DejaVu Sans, sans-serif" font-size="11" fill="#1f2937">{esc(label)}</text>',
        ])
    lines.append("</svg>")
    suffix = "" if selector == "anova" else f"_{selector}"
    out = FIG_DIR / f"desempeno_xgboost_tareas_por_ventana{suffix}.svg"
    out.write_text("\n".join(lines), encoding="utf-8")
    render_png(out, width=2200)


def main() -> None:
    results = {}
    for selector in ("correlation", "anova", "chi2", "mutual_info"):
        rows = []
        for t_name, target, slug, label in TASKS:
            for w in WINDOWS:
                d = task_dir(t_name, target, w, selector)
                df = pd.read_csv(d / "resumen_modelos.csv")
                df["task_slug"] = slug
                df["task_label"] = label
                df["window"] = w
                rows.append(df)
        results[selector] = pd.concat(rows, ignore_index=True)

    build_agreement_figures(results["anova"])
    for selector, res_df in results.items():
        build_window_sweep_figure(res_df, selector)
        build_xgboost_task_window_figure(res_df, selector)
    print(f"Figuras generadas en {FIG_DIR}")


if __name__ == "__main__":
    main()
