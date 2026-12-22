"""Generate compact, title-free English vector PDF figures for the Optica LaTeX manuscript."""

from __future__ import annotations

import argparse
import html
import shutil
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
NESTED_ROOT = ROOT / "results" / "nested_cv"
OUT_DIR = ROOT / "paper" / "figs"

WINDOWS = [1024, 4096, 16384, 65536, 131072, 262144, 327680]
WIN_LABELS = ["1k", "4k", "16k", "65k", "131k", "262k", "328k"]
CORR_THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9]
CORR_LABELS = ["0.5", "0.6", "0.7", "0.8", "0.9"]

PHYSICAL_NAMES = {
    "spectral__I_Fundamental frequency": "I Fundamental frequency",
    "spectral__Q_Fundamental frequency": "Q Fundamental frequency",
    "spectral__I_Max power spectrum": "I Peak spectral power",
    "spectral__Q_Max power spectrum": "Q Peak spectral power",
    "spectral__I_LPCC_1": "I LPCC-1",
    "spectral__Q_LPCC_1": "Q LPCC-1",
    "spectral__I_LPCC_3": "I LPCC-3",
    "spectral__Q_LPCC_3": "Q LPCC-3",
    "spectral__I_LPCC_10": "I LPCC-10",
    "spectral__Q_LPCC_10": "Q LPCC-10",
    "spectral__Q_LPCC_11": "Q LPCC-11",
    "temporal__I_Negative turning points": "I Negative turning points",
    "temporal__I_Zero crossing rate": "I Zero-crossing rate",
}


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def to_physical_name(feat: str) -> str:
    if feat in PHYSICAL_NAMES:
        return PHYSICAL_NAMES[feat]
    clean = feat.split("__", 1)[-1]
    if clean.startswith("I_"):
        return "I " + clean[2:].replace("_", " ")
    if clean.startswith("Q_"):
        return "Q " + clean[2:].replace("_", " ")
    return clean.replace("_", " ")


def task_dir(selector: str, task: str, target: float | str | None, window: int) -> Path:
    win_dir = f"n{window}_fs937500_wpc4"
    if task == "distancia_one_vs_all":
        t_int = int(float(target))
        return NESTED_ROOT / f"selector_{selector}" / task / f"clase_{t_int}_vs_resto" / win_dir
    return NESTED_ROOT / f"selector_{selector}" / task / win_dir


def svg_to_pdf_and_png(svg_path: Path, pdf_path: Path, png_preview: Path) -> None:
    if shutil.which("rsvg-convert") is None:
        raise FileNotFoundError("Se requiere 'rsvg-convert' en PATH para exportar PDF/PNG.")
    subprocess.run(["rsvg-convert", "-f", "pdf", "-o", str(pdf_path), str(svg_path)], check=True)
    subprocess.run(["rsvg-convert", "-w", "1400", "-o", str(png_preview), str(svg_path)], check=True)


def build_line_chart_svg(
    series: list[tuple[str, list[float], str, str, str]],
    y_min: float,
    y_max: float,
    y_ticks: list[float],
    y_label: str,
    legend_cols: int,
    x_labels: list[str] | None = None,
    x_label: str = "Window size (samples)",
    width: float = 420.0,
    height: float = 265.0,
) -> str:
    labels_x = x_labels if x_labels is not None else WIN_LABELS
    ml, mr, mt, mb = 52.0, 14.0, 12.0, 44.0
    pw = width - ml - mr
    ph = height - mt - mb

    def x_pos(idx: int) -> float:
        return ml + (idx / max(1, len(labels_x) - 1)) * pw

    def y_pos(val: float) -> float:
        return mt + (1.0 - (val - y_min) / (y_max - y_min)) * ph

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(width)}" height="{int(height)}" '
        f'viewBox="0 0 {int(width)} {int(height)}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]

    for yt in y_ticks:
        yp = y_pos(yt)
        lines.append(f'<line x1="{ml}" y1="{yp:.1f}" x2="{ml + pw}" y2="{yp:.1f}" stroke="#e5e7eb" stroke-width="0.9" stroke-dasharray="3,3"/>')
        lines.append(f'<line x1="{ml - 4}" y1="{yp:.1f}" x2="{ml}" y2="{yp:.1f}" stroke="#1f2937" stroke-width="1.0"/>')
        lines.append(
            f'<text x="{ml - 7}" y="{yp + 3.2:.1f}" text-anchor="end" '
            f'font-family="DejaVu Sans, sans-serif" font-size="9.5" fill="#374151">{yt:.2f}</text>'
        )

    lines.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" stroke="#1f2937" stroke-width="1.1"/>')
    lines.append(f'<line x1="{ml}" y1="{mt + ph}" x2="{ml + pw}" y2="{mt + ph}" stroke="#1f2937" stroke-width="1.1"/>')

    for i, lbl in enumerate(labels_x):
        xp = x_pos(i)
        lines.append(f'<line x1="{xp:.1f}" y1="{mt + ph}" x2="{xp:.1f}" y2="{mt + ph + 4}" stroke="#1f2937" stroke-width="1.0"/>')
        lines.append(
            f'<text x="{xp:.1f}" y="{mt + ph + 15}" text-anchor="middle" '
            f'font-family="DejaVu Sans, sans-serif" font-size="9.5" fill="#374151">{esc(lbl)}</text>'
        )

    lines.append(
        f'<text x="{ml + pw / 2:.1f}" y="{height - 6:.1f}" text-anchor="middle" '
        f'font-family="DejaVu Sans, sans-serif" font-size="10" font-weight="bold" fill="#1f2937">{esc(x_label)}</text>'
    )
    mid_y = mt + ph / 2.0
    lines.append(
        f'<text x="14" y="{mid_y:.1f}" text-anchor="middle" transform="rotate(-90 14 {mid_y:.1f})" '
        f'font-family="DejaVu Sans, sans-serif" font-size="10" font-weight="bold" fill="#1f2937">{esc(y_label)}</text>'
    )

    for label, vals, color, dash, marker in series:
        pts = " ".join(f"{x_pos(i):.1f},{y_pos(v):.1f}" for i, v in enumerate(vals))
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="1.9"{dash_attr} points="{pts}"/>')
        for i, v in enumerate(vals):
            xp, yp = x_pos(i), y_pos(v)
            if marker == "circle":
                lines.append(f'<circle cx="{xp:.1f}" cy="{yp:.1f}" r="3.1" fill="{color}" stroke="#ffffff" stroke-width="0.7"/>')
            elif marker == "square":
                lines.append(f'<rect x="{xp - 2.7:.1f}" y="{yp - 2.7:.1f}" width="5.4" height="5.4" fill="{color}" stroke="#ffffff" stroke-width="0.6"/>')
            else:
                lines.append(f'<polygon points="{xp:.1f},{yp - 3.3:.1f} {xp + 3.1:.1f},{yp + 2.5:.1f} {xp - 3.1:.1f},{yp + 2.5:.1f}" fill="{color}" stroke="#ffffff" stroke-width="0.6"/>')

    # Compact legend in lower-right inside plot
    n_rows = (len(series) + legend_cols - 1) // legend_cols
    col_w = 112.0 if legend_cols == 2 else 95.0
    leg_w = legend_cols * col_w + 10.0
    leg_h = n_rows * 15.0 + 8.0
    leg_x = ml + pw - leg_w - 4.0
    leg_y = mt + ph - leg_h - 6.0
    lines.append(f'<rect x="{leg_x:.1f}" y="{leg_y:.1f}" width="{leg_w:.1f}" height="{leg_h:.1f}" rx="3" fill="#ffffff" fill-opacity="0.90" stroke="#e5e7eb" stroke-width="0.8"/>')

    for idx, (label, _, color, dash, _) in enumerate(series):
        c = idx % legend_cols
        r = idx // legend_cols
        lx = leg_x + 8.0 + c * col_w
        ly = leg_y + 13.0 + r * 15.0
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<line x1="{lx:.1f}" y1="{ly - 3:.1f}" x2="{lx + 14:.1f}" y2="{ly - 3:.1f}" stroke="{color}" stroke-width="1.9"{dash_attr}/>')
        lines.append(
            f'<text x="{lx + 18:.1f}" y="{ly:.1f}" font-family="DejaVu Sans, sans-serif" font-size="8.6" fill="#1f2937">{esc(label)}</text>'
        )

    lines.append("</svg>")
    return "\n".join(lines)


def generate_window_correlation_models(perf_df: pd.DataFrame) -> Path:
    sub = perf_df[perf_df["selector"] == "correlation"]
    piv = sub.pivot_table(index="window_samples", columns="modelo", values="f1_macro_mean", aggfunc="mean")
    specs = [
        ("XGBoost", "#0f766e", "", "circle"),
        ("DT", "#2563eb", "5,3", "square"),
        ("SVM", "#d97706", "3,2", "triangle"),
        ("KNN", "#7c3aed", "2,2", "circle"),
        ("MLP", "#6b7280", "1,2", "square"),
    ]
    series = [(m, [float(piv.loc[w, m]) for w in WINDOWS], c, d, mk) for m, c, d, mk in specs]
    svg = build_line_chart_svg(
        series=series,
        y_min=0.45,
        y_max=0.90,
        y_ticks=[0.50, 0.60, 0.70, 0.80, 0.90],
        y_label="Mean macro F1-score",
        legend_cols=2,
    )
    svg_tmp = Path("/tmp/fig_window_correlation_models.svg")
    svg_tmp.write_text(svg, encoding="utf-8")
    pdf_out = OUT_DIR / "fig_window_correlation_models.pdf"
    svg_to_pdf_and_png(svg_tmp, pdf_out, Path("/tmp/fig_window_correlation_models.png"))
    return pdf_out


def generate_window_correlation_tasks(perf_df: pd.DataFrame) -> Path:
    sub = perf_df[(perf_df["selector"] == "correlation") & (perf_df["modelo"] == "XGBoost")].copy()
    sub["task_key"] = sub["tarea"] + sub["clase_objetivo_ova"].fillna(-1).astype(int).astype(str)
    specs = [
        ("clasificacion_fuente-1", "Source (DFB/USPL)", "#0f766e", "", "circle"),
        ("distancia_one_vs_all2", "OvA 2 km", "#2563eb", "5,3", "square"),
        ("distancia_one_vs_all0", "OvA 0 km", "#7c3aed", "3,2", "triangle"),
        ("distancia_one_vs_all40", "OvA 40 km", "#d97706", "", "square"),
        ("distancia_multiclase-1", "Multiclass dist.", "#dc2626", "4,2", "triangle"),
        ("distancia_one_vs_all20", "OvA 20 km", "#6b7280", "2,2", "circle"),
    ]
    series = []
    for key, label, c, d, mk in specs:
        t_df = sub[sub["task_key"] == key].set_index("window_samples")
        series.append((label, [float(t_df.loc[w, "f1_macro_mean"]) for w in WINDOWS], c, d, mk))

    svg = build_line_chart_svg(
        series=series,
        y_min=0.22,
        y_max=1.03,
        y_ticks=[0.25, 0.40, 0.55, 0.70, 0.85, 1.00],
        y_label="XGBoost macro F1-score",
        legend_cols=2,
    )
    svg_tmp = Path("/tmp/fig_window_correlation_tasks.svg")
    svg_tmp.write_text(svg, encoding="utf-8")
    pdf_out = OUT_DIR / "fig_window_correlation_tasks.pdf"
    svg_to_pdf_and_png(svg_tmp, pdf_out, Path("/tmp/fig_window_correlation_tasks.png"))
    return pdf_out


def generate_xai_shap_vs_permutation(perf_df: pd.DataFrame) -> Path:
    rows = []
    for sel in ("anova", "chi2", "correlation", "mutual_info"):
        sel_df = perf_df[perf_df["selector"] == sel]
        for (task, target, model), g in sel_df.groupby(["tarea", "clase_objetivo_ova", "modelo"], dropna=False):
            best_w = int(g.loc[g["f1_macro_mean"].idxmax(), "window_samples"])
            sp = pd.read_csv(task_dir(sel, task, target, best_w) / "shap_permutation_resumen.csv")
            sp = sp[sp["modelo"] == model].copy()
            sp["rank_shap"] = sp["shap_mean_abs_mean"].rank(method="min", ascending=False)
            sp["rank_perm"] = sp["permutation_f1_drop_mean"].rank(method="min", ascending=False)
            rows.append(sp[["feature", "rank_shap", "rank_perm"]])

    all_imp = pd.concat(rows, ignore_index=True)
    agg = all_imp.groupby("feature", as_index=False).agg(
        rank_shap=("rank_shap", "mean"),
        rank_perm=("rank_perm", "mean"),
    )

    perm_top = agg.sort_values("rank_perm").head(10)["feature"].tolist()
    shap_top = agg.sort_values("rank_shap").head(10)["feature"].tolist()
    shared = set(perm_top) & set(shap_top)
    jaccard = len(shared) / len(set(perm_top) | set(shap_top))

    width, height = 560.0, 290.0
    axis_x, plot_top, plot_bottom, axis_bottom = 46.0, 18.0, 224.0, 246.0
    x_perm, x_shap, x_right = 215.0, 355.0, 548.0

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(width)}" height="{int(height)}" '
        f'viewBox="0 0 {int(width)} {int(height)}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<line x1="{axis_x}" y1="{plot_top - 6}" x2="{axis_x}" y2="{axis_bottom}" stroke="#1f2937" stroke-width="1.1"/>',
        f'<line x1="{axis_x}" y1="{axis_bottom}" x2="{x_right}" y2="{axis_bottom}" stroke="#1f2937" stroke-width="1.1"/>',
    ]

    mid_y = (plot_top + plot_bottom) / 2.0
    lines.append(
        f'<text x="15" y="{mid_y:.1f}" text-anchor="middle" transform="rotate(-90 15 {mid_y:.1f})" '
        f'font-family="DejaVu Sans, sans-serif" font-size="10" font-weight="bold" fill="#1f2937">Rank (1 = highest)</text>'
    )

    for xt, lbl in ((x_perm, "Permutation (PFI)"), (x_shap, "SHAP")):
        lines.append(f'<line x1="{xt}" y1="{axis_bottom}" x2="{xt}" y2="{axis_bottom + 4}" stroke="#1f2937" stroke-width="1.0"/>')
        lines.append(
            f'<text x="{xt}" y="{axis_bottom + 18}" text-anchor="middle" '
            f'font-family="DejaVu Sans, sans-serif" font-size="10.5" font-weight="bold" fill="#1f2937">{lbl}</text>'
        )

    y_step = (plot_bottom - plot_top) / 9.0
    y_pos = [plot_top + i * y_step for i in range(10)]
    for idx, y in enumerate(y_pos):
        lines.append(f'<line x1="{axis_x - 4}" y1="{y:.1f}" x2="{axis_x}" y2="{y:.1f}" stroke="#1f2937" stroke-width="1.0"/>')
        lines.append(
            f'<text x="{axis_x - 7}" y="{y + 3.5:.1f}" text-anchor="end" '
            f'font-family="DejaVu Sans, sans-serif" font-size="9.2" fill="#374151">{idx + 1}</text>'
        )

    perm_rank = {f: i for i, f in enumerate(perm_top)}
    shap_rank = {f: i for i, f in enumerate(shap_top)}
    teal, muted = "#0d9488", "#6b7280"

    for feat in shared:
        yp, ys = y_pos[perm_rank[feat]], y_pos[shap_rank[feat]]
        lines.append(f'<line x1="{x_perm}" y1="{yp:.1f}" x2="{x_shap}" y2="{ys:.1f}" stroke="{teal}" stroke-width="1.8" opacity="0.9"/>')

    for idx, feat in enumerate(perm_top):
        y = y_pos[idx]
        is_s = feat in shared
        c, w = (teal, "bold") if is_s else (muted, "normal")
        lines.append(f'<circle cx="{x_perm}" cy="{y:.1f}" r="3.4" fill="{c}"/>')
        lines.append(f'<text x="{x_perm - 7}" y="{y + 3.2:.1f}" text-anchor="end" font-family="DejaVu Sans, sans-serif" font-size="8.8" font-weight="{w}" fill="{c}">{esc(to_physical_name(feat))}</text>')

    for idx, feat in enumerate(shap_top):
        y = y_pos[idx]
        is_s = feat in shared
        c, w = (teal, "bold") if is_s else (muted, "normal")
        lines.append(f'<circle cx="{x_shap}" cy="{y:.1f}" r="3.4" fill="{c}"/>')
        lines.append(f'<text x="{x_shap + 7}" y="{y + 3.2:.1f}" text-anchor="start" font-family="DejaVu Sans, sans-serif" font-size="8.8" font-weight="{w}" fill="{c}">{esc(to_physical_name(feat))}</text>')

    lines.append(
        f'<text x="{(x_perm + x_shap) / 2:.1f}" y="{axis_bottom - 6:.1f}" text-anchor="middle" '
        f'font-family="DejaVu Sans, sans-serif" font-size="9.5" font-weight="bold" fill="{teal}">'
        f'{len(shared)}/10 shared (J = {jaccard:.2f})</text>'
    )
    lines.append("</svg>")

    svg_tmp = Path("/tmp/fig_xai_shap_vs_permutation.svg")
    svg_tmp.write_text("\n".join(lines), encoding="utf-8")
    pdf_out = OUT_DIR / "fig_xai_shap_vs_permutation.pdf"
    svg_to_pdf_and_png(svg_tmp, pdf_out, Path("/tmp/fig_xai_shap_vs_permutation.png"))
    return pdf_out


def generate_correlation_threshold_performance(corr_df: pd.DataFrame) -> Path:
    piv = corr_df.pivot_table(
        index="correlation_threshold",
        columns="modelo",
        values="f1_macro_mean",
        aggfunc="mean",
    )
    specs = [
        ("XGBoost", "#0f766e", "", "circle"),
        ("DT", "#2563eb", "5,3", "square"),
        ("SVM", "#d97706", "3,2", "triangle"),
        ("KNN", "#7c3aed", "2,2", "circle"),
        ("MLP", "#6b7280", "1,2", "square"),
    ]
    series = []
    all_vals: list[float] = []
    for model_name, color, dash, marker in specs:
        if model_name not in piv.columns:
            continue
        vals = [float(piv.loc[thr, model_name]) for thr in CORR_THRESHOLDS]
        all_vals.extend(vals)
        series.append((model_name, vals, color, dash, marker))
    if not series:
        raise ValueError("No hay columnas de modelos válidas en correlacion_umbrales_resumen.csv.")

    raw_min = min(all_vals)
    raw_max = max(all_vals)
    y_min = max(0.0, round(raw_min - 0.08, 2))
    y_max = min(1.02, round(raw_max + 0.05, 2))
    if y_max - y_min < 0.2:
        y_min = max(0.0, y_max - 0.25)
    step = (y_max - y_min) / 4.0
    y_ticks = [round(y_min + i * step, 2) for i in range(5)]

    svg = build_line_chart_svg(
        series=series,
        y_min=y_min,
        y_max=y_max,
        y_ticks=y_ticks,
        y_label="Mean inner-CV macro F1-score",
        legend_cols=2,
        x_labels=CORR_LABELS,
        x_label="Correlation threshold (|r|)",
    )
    svg_tmp = Path("/tmp/fig_correlation_threshold_performance.svg")
    svg_tmp.write_text(svg, encoding="utf-8")
    pdf_out = OUT_DIR / "fig_correlation_threshold_performance.pdf"
    svg_to_pdf_and_png(svg_tmp, pdf_out, Path("/tmp/fig_correlation_threshold_performance.png"))
    return pdf_out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only-correlation-threshold",
        action="store_true",
        help="Genera únicamente fig_correlation_threshold_performance.pdf sin sobrescribir las figuras existentes.",
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    if not args.only_correlation_threshold:
        perf_df = pd.read_csv(NESTED_ROOT / "comparacion_selectores_desempeno.csv")
        generated.extend([
            generate_window_correlation_models(perf_df),
            generate_window_correlation_tasks(perf_df),
            generate_xai_shap_vs_permutation(perf_df),
        ])

    corr_summary_path = NESTED_ROOT / "correlacion_umbrales_resumen.csv"
    if corr_summary_path.is_file():
        corr_df = pd.read_csv(corr_summary_path)
        generated.append(generate_correlation_threshold_performance(corr_df))
    elif args.only_correlation_threshold:
        raise FileNotFoundError(
            f"Falta {corr_summary_path}. Ejecuta primero la barrida con --selector correlation ([C-2])."
        )

    print("Generated:\n" + "\n".join(f"  - {path}" for path in generated))


if __name__ == "__main__":
    main()
