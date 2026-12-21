#!/usr/bin/env python3
"""Generate publication-ready SVG and PNG figures for the Nested CV report.

Figures are generated without titles, completely in English, and with real
physical variable names for feature importance plots.
"""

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

WINDOWS = [1024, 4096, 16384, 65536, 131072, 262144, 327680]
WINDOW_LABELS = ["1K", "4K", "16K", "64K", "131K", "262K", "328K"]
FS_HZ = 937500

TASKS_EN = [
    ("clasificacion_fuente", None, "Source (DFB vs. USPL)"),
    ("distancia_multiclase", None, "Distance multiclass (0, 2, 20, 40 km)"),
    ("distancia_one_vs_all", 0.0, "One-vs-all: 0 km vs. rest"),
    ("distancia_one_vs_all", 2.0, "One-vs-all: 2 km vs. rest"),
    ("distancia_one_vs_all", 20.0, "One-vs-all: 20 km vs. rest"),
    ("distancia_one_vs_all", 40.0, "One-vs-all: 40 km vs. rest"),
]

TASK_COLORS = ["#0d9488", "#2563eb", "#d97706", "#7c3aed", "#dc2626", "#0891b2"]

PHYSICAL_FEATURE_NAMES = {
    "spectral__I_Fundamental frequency": "In-phase fundamental frequency",
    "spectral__Q_Fundamental frequency": "Quadrature fundamental frequency",
    "spectral__I_Max power spectrum": "In-phase peak spectral power",
    "spectral__Q_Max power spectrum": "Quadrature peak spectral power",
    "spectral__I_Power bandwidth": "In-phase power bandwidth",
    "spectral__Q_Power bandwidth": "Quadrature power bandwidth",
    "spectral__I_Spectral roll-on": "In-phase spectral roll-on",
    "spectral__Q_Spectral roll-on": "Quadrature spectral roll-on",
    "spectral__I_Spectral spread": "In-phase spectral spread",
    "spectral__Q_Spectral spread": "Quadrature spectral spread",
    "spectral__I_Spectral distance": "In-phase spectral distance",
    "spectral__Q_Spectral distance": "Quadrature spectral distance",
    "spectral__I_Median frequency": "In-phase median frequency",
    "spectral__Q_Median frequency": "Quadrature median frequency",
    "temporal__I_Negative turning points": "In-phase negative turning points",
    "temporal__Q_Negative turning points": "Quadrature negative turning points",
    "temporal__I_Positive turning points": "In-phase positive turning points",
    "temporal__Q_Positive turning points": "Quadrature positive turning points",
    "temporal__I_Zero crossing rate": "In-phase zero-crossing rate",
    "temporal__Q_Zero crossing rate": "Quadrature zero-crossing rate",
    "temporal__I_Mean absolute diff": "In-phase mean abs. difference",
    "temporal__Q_Mean absolute diff": "Quadrature mean abs. difference",
}


def to_physical_name(feat: str) -> str:
    """Map a TSFEL feature identifier to a human-readable physical variable name."""
    if feat in PHYSICAL_FEATURE_NAMES:
        return PHYSICAL_FEATURE_NAMES[feat]
    if "_LPCC_" in feat:
        channel = "In-phase" if "__I_" in feat else "Quadrature"
        order = feat.split("_LPCC_")[-1]
        return f"{channel} LPCC-{order}"
    if "_MFCC_" in feat:
        channel = "In-phase" if "__I_" in feat else "Quadrature"
        order = feat.split("_MFCC_")[-1]
        return f"{channel} MFCC-{order}"
    cleaned = feat.split("__", 1)[-1]
    if cleaned.startswith("I_"):
        return f"In-phase {cleaned[2:].lower()}"
    if cleaned.startswith("Q_"):
        return f"Quadrature {cleaned[2:].lower()}"
    return cleaned


def esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def render_png(svg_path: Path, width: int = 2200) -> None:
    rsvg = shutil.which("rsvg-convert")
    if rsvg is None:
        return
    png_path = svg_path.with_suffix(".png")
    subprocess.run(
        [rsvg, "-w", str(width), str(svg_path), "-o", str(png_path)],
        check=True,
    )


def task_dir(sel: str, task: str, target: float | None, w: int) -> Path:
    base = NESTED_ROOT / f"selector_{sel}" / task
    if target is not None and pd.notna(target):
        base = base / f"clase_{int(target)}_vs_resto"
    return base / f"n{w}_fs{FS_HZ}_wpc4"


def build_xgboost_window_vs_f1(perf_df: pd.DataFrame, selector: str = "mutual_info") -> Path:
    """Generate title-free English window-size vs F1-macro plot for XGBoost."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    width, height = 1080.0, 580.0
    left, right, top, bottom = 92.0, 1035.0, 28.0, 445.0

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(width)}" height="{int(height)}" '
        f'viewBox="0 0 {int(width)} {int(height)}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]

    ymin, ymax = 0.30, 1.02
    for tick in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        y = bottom - (tick - ymin) / (ymax - ymin) * (bottom - top)
        lines.extend([
            f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" stroke="#e5e7eb" stroke-width="1"/>',
            f'<text x="{left - 12}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-family="DejaVu Sans, sans-serif" font-size="12" fill="#475569">{tick:.1f}</text>',
        ])

    xcoords = [left + i * (right - left) / (len(WINDOWS) - 1) for i in range(len(WINDOWS))]
    for x, label in zip(xcoords, WINDOW_LABELS):
        lines.extend([
            f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{bottom}" stroke="#f1f5f9" stroke-width="1"/>',
            f'<text x="{x:.1f}" y="{bottom + 24}" text-anchor="middle" '
            f'font-family="DejaVu Sans, sans-serif" font-size="12" fill="#374151">{label}</text>',
        ])

    lines.extend([
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#334155" stroke-width="1.4"/>',
        f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#334155" stroke-width="1.4"/>',
        f'<text x="{(left + right) / 2:.1f}" y="{bottom + 54}" text-anchor="middle" '
        f'font-family="DejaVu Sans, sans-serif" font-size="13.5" font-weight="bold" fill="#1e293b">'
        f'Window size (samples)</text>',
        f'<text x="28" y="{(top + bottom) / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 28 {(top + bottom) / 2:.1f})" '
        f'font-family="DejaVu Sans, sans-serif" font-size="13.5" font-weight="bold" fill="#1e293b">'
        f'Mean macro F1-score</text>',
    ])

    sub_sel = perf_df[(perf_df["selector"] == selector) & (perf_df["modelo"] == "XGBoost")]
    legend_y = 524.0
    for i, (task, target, label) in enumerate(TASKS_EN):
        if target is None:
            t_df = sub_sel[(sub_sel["tarea"] == task) & (sub_sel["clase_objetivo_ova"].isna())]
        else:
            t_df = sub_sel[(sub_sel["tarea"] == task) & (sub_sel["clase_objetivo_ova"] == target)]
        t_df = t_df.set_index("window_samples").reindex(WINDOWS)
        vals = t_df["f1_macro_mean"].astype(float).to_numpy()
        pts = [(xcoords[j], bottom - (v - ymin) / (ymax - ymin) * (bottom - top)) for j, v in enumerate(vals)]
        d = " ".join(f"{'M' if j == 0 else 'L'} {x:.1f} {y:.1f}" for j, (x, y) in enumerate(pts))
        color = TASK_COLORS[i]
        lines.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.8"/>')
        best_idx = int(np.nanargmax(vals))
        for j, (x, y) in enumerate(pts):
            radius = 6.5 if j == best_idx else 4.2
            stroke = "#111827" if j == best_idx else "#ffffff"
            sw = "1.8" if j == best_idx else "1.0"
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius}" fill="{color}" stroke="{stroke}" stroke-width="{sw}"/>')

        lx = 92.0 + (i % 3) * 320.0
        ly = legend_y + (i // 3) * 28.0
        lines.extend([
            f'<line x1="{lx}" y1="{ly}" x2="{lx + 24}" y2="{ly}" stroke="{color}" stroke-width="3"/>',
            f'<circle cx="{lx + 12}" cy="{ly}" r="4" fill="{color}"/>',
            f'<text x="{lx + 32}" y="{ly + 4}" font-family="DejaVu Sans, sans-serif" font-size="12" fill="#1f2937">{esc(label)}</text>',
        ])

    lines.append("</svg>")
    out = FIG_DIR / "xgboost_window_vs_f1_by_task.svg"
    out.write_text("\n".join(lines), encoding="utf-8")
    render_png(out, width=2200)
    return out


def build_global_shap_vs_permutation(perf_df: pd.DataFrame) -> tuple[Path, pd.DataFrame]:
    """Generate title-free English SHAP vs Permutation slope chart averaged across all tasks, models, and selectors."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for sel in ("anova", "chi2", "correlation", "mutual_info"):
        sel_df = perf_df[perf_df["selector"] == sel]
        for (task, target, model), g in sel_df.groupby(["tarea", "clase_objetivo_ova", "modelo"], dropna=False):
            best_w = int(g.loc[g["f1_macro_mean"].idxmax(), "window_samples"])
            sp_path = task_dir(sel, task, target, best_w) / "shap_permutation_resumen.csv"
            sp = pd.read_csv(sp_path)
            sp = sp[sp["modelo"] == model].copy()
            sp["rank_shap"] = sp["shap_mean_abs_mean"].rank(method="min", ascending=False)
            sp["rank_perm"] = sp["permutation_f1_drop_mean"].rank(method="min", ascending=False)
            rows.append(sp[["feature", "shap_mean_abs_mean", "permutation_f1_drop_mean", "rank_shap", "rank_perm"]])

    all_imp = pd.concat(rows, ignore_index=True)
    agg = all_imp.groupby("feature", as_index=False).agg(
        rank_shap=("rank_shap", "mean"),
        rank_perm=("rank_perm", "mean"),
        shap_val=("shap_mean_abs_mean", "mean"),
        perm_val=("permutation_f1_drop_mean", "mean"),
    )
    agg["physical_name"] = agg["feature"].map(to_physical_name)

    perm_top = agg.sort_values("rank_perm").head(10)["feature"].tolist()
    shap_top = agg.sort_values("rank_shap").head(10)["feature"].tolist()
    shared = set(perm_top) & set(shap_top)
    jaccard = len(shared) / len(set(perm_top) | set(shap_top))

    width, height = 920.0, 440.0
    axis_x = 68.0
    plot_top = 34.0
    plot_bottom = 345.0
    axis_bottom = 374.0
    x_perm = 360.0
    x_shap = 570.0
    x_right = 890.0

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(width)}" height="{int(height)}" '
        f'viewBox="0 0 {int(width)} {int(height)}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<line x1="{axis_x}" y1="{plot_top - 8}" x2="{axis_x}" y2="{axis_bottom}" stroke="#1f2937" stroke-width="1.4"/>',
        f'<line x1="{axis_x}" y1="{axis_bottom}" x2="{x_right}" y2="{axis_bottom}" stroke="#1f2937" stroke-width="1.4"/>',
    ]

    mid_y = (plot_top + plot_bottom) / 2.0
    lines.append(
        f'<text x="24" y="{mid_y:.1f}" text-anchor="middle" transform="rotate(-90 24 {mid_y:.1f})" '
        f'font-family="DejaVu Sans, sans-serif" font-size="13" font-weight="bold" fill="#374151">'
        f'Rank (1 = most important)</text>'
    )

    for x_tick, lbl in ((x_perm, "Permutation"), (x_shap, "SHAP")):
        lines.append(f'<line x1="{x_tick}" y1="{axis_bottom}" x2="{x_tick}" y2="{axis_bottom + 6}" stroke="#1f2937" stroke-width="1.3"/>')
        lines.append(
            f'<text x="{x_tick}" y="{axis_bottom + 24}" text-anchor="middle" '
            f'font-family="DejaVu Sans, sans-serif" font-size="13.5" font-weight="bold" fill="#1f2937">{lbl}</text>'
        )

    y_step = (plot_bottom - plot_top) / 9.0
    y_pos = [plot_top + i * y_step for i in range(10)]
    for idx, y in enumerate(y_pos):
        lines.append(f'<line x1="{axis_x - 5}" y1="{y:.1f}" x2="{axis_x}" y2="{y:.1f}" stroke="#1f2937" stroke-width="1.2"/>')
        lines.append(
            f'<text x="{axis_x - 10}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-family="DejaVu Sans, sans-serif" font-size="11.5" fill="#374151">{idx + 1}</text>'
        )

    perm_rank = {f: i for i, f in enumerate(perm_top)}
    shap_rank = {f: i for i, f in enumerate(shap_top)}

    teal = "#0d9488"
    muted = "#6b7280"
    muted_dot = "#9ca3af"

    for feat in shared:
        yp = y_pos[perm_rank[feat]]
        ys = y_pos[shap_rank[feat]]
        lines.append(
            f'<line x1="{x_perm:.1f}" y1="{yp:.1f}" x2="{x_shap:.1f}" y2="{ys:.1f}" '
            f'stroke="{teal}" stroke-width="2.6" stroke-linecap="round"/>'
        )

    for i, feat in enumerate(perm_top):
        y = y_pos[i]
        is_shared = feat in shared
        color = teal if is_shared else muted
        dot_color = teal if is_shared else muted_dot
        weight = "bold" if is_shared else "normal"
        r = "4.8" if is_shared else "4.0"
        lines.append(f'<circle cx="{x_perm:.1f}" cy="{y:.1f}" r="{r}" fill="{dot_color}"/>')
        lines.append(
            f'<text x="{x_perm - 10:.1f}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-family="DejaVu Sans, sans-serif" font-size="11.5" font-weight="{weight}" fill="{color}">'
            f'{esc(to_physical_name(feat))}</text>'
        )

    for i, feat in enumerate(shap_top):
        y = y_pos[i]
        is_shared = feat in shared
        color = teal if is_shared else muted
        dot_color = teal if is_shared else muted_dot
        weight = "bold" if is_shared else "normal"
        r = "4.8" if is_shared else "4.0"
        lines.append(f'<circle cx="{x_shap:.1f}" cy="{y:.1f}" r="{r}" fill="{dot_color}"/>')
        lines.append(
            f'<text x="{x_shap + 10:.1f}" y="{y + 4:.1f}" text-anchor="start" '
            f'font-family="DejaVu Sans, sans-serif" font-size="11.5" font-weight="{weight}" fill="{color}">'
            f'{esc(to_physical_name(feat))}</text>'
        )

    lines.append(
        f'<text x="{(x_perm + x_shap) / 2:.1f}" y="{axis_bottom - 8:.1f}" text-anchor="middle" '
        f'font-family="DejaVu Sans, sans-serif" font-size="12" font-weight="bold" fill="{teal}">'
        f'{len(shared)}/10 shared (J = {jaccard:.2f})</text>'
    )

    lines.append("</svg>")
    out = FIG_DIR / "global_shap_vs_permutation.svg"
    out.write_text("\n".join(lines), encoding="utf-8")
    render_png(out, width=2200)
    return out, agg


def main() -> None:
    perf_df = pd.read_csv(NESTED_ROOT / "comparacion_selectores_desempeno.csv")
    out1 = build_xgboost_window_vs_f1(perf_df, selector="mutual_info")
    out2, _ = build_global_shap_vs_permutation(perf_df)
    print(f"Generated:\n  - {out1}\n  - {out2}")


if __name__ == "__main__":
    main()
