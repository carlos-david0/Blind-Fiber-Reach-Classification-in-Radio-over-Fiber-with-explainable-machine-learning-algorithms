#!/usr/bin/env python3
"""Compara métricas nested-CV y persistencia de features de cuatro selectores."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from entrenamiento import feature_pipeline as pipeline

WINDOWS = [1024, 4096, 16384, 65536, 131072, 262144, 327680]
TASKS = [
    ("clasificacion_fuente", None), ("distancia_multiclase", None),
    ("distancia_one_vs_all", "0"), ("distancia_one_vs_all", "2"),
    ("distancia_one_vs_all", "20"), ("distancia_one_vs_all", "40"),
]
SELECTORS = pipeline.SELECTORS
SELECTOR_LABELS = {
    "correlation": "Correlación",
    "anova": "ANOVA F",
    "chi2": "Chi²",
    "mutual_info": "Información mutua",
}
FS_HZ = 937500


def output_dir(selector: str, task: str, target: str | None, window: int) -> Path:
    base = pipeline.RESULTS_ROOT / "nested_cv" / f"selector_{selector}"
    base /= task
    if target is not None:
        base /= f"clase_{target}_vs_resto"
    return base / f"n{window}_fs{FS_HZ}_wpc4"


def performance_report_block(performance: pd.DataFrame) -> str:
    return (
        "Los resultados se resumen como media ± desviación estándar de los cinco folds externos. "
        "La tabla de mejores resultados por tarea, las curvas de los cuatro selectores y el detalle "
        "completo por tarea, ventana y modelo se presentan en la sección **Comparación de selectores** "
        "y en `results/nested_cv/comparacion_selectores_desempeno.csv`."
    )


def main():
    root = pipeline.RESULTS_ROOT / "nested_cv"
    metric_frames = []
    expected_models = {"XGBoost", "SVM", "DT", "MLP", "KNN"}
    for selector in SELECTORS:
        for task, target in TASKS:
            for window in WINDOWS:
                metrics_path = output_dir(selector, task, target, window) / "metricas_outer_fold.csv"
                if not metrics_path.is_file():
                    raise FileNotFoundError(
                        f"Faltan métricas de {selector}/{task}/{target or 'todas'} "
                        f"para N={window}: {metrics_path}"
                    )
                metrics = pd.read_csv(metrics_path)
                expected_pairs = {
                    (fold, model) for fold in range(1, 6) for model in expected_models
                }
                actual_pairs = set(
                    zip(metrics["fold"].astype(int), metrics["modelo"].astype(str))
                )
                if actual_pairs != expected_pairs or len(metrics) != len(expected_pairs):
                    raise ValueError(
                        f"Métricas incompletas o duplicadas en {metrics_path}: "
                        f"se requieren 5 folds × 5 modelos."
                    )
                metrics["selector"], metrics["tarea"] = selector, task
                metrics["clase_objetivo_ova"], metrics["window_samples"] = target or "", window
                metric_frames.append(metrics)
    if not metric_frames:
        raise RuntimeError("No hay métricas nested-CV disponibles para comparar.")
    metrics = pd.concat(metric_frames, ignore_index=True)
    performance = metrics.groupby(
        ["selector", "tarea", "clase_objetivo_ova", "window_samples", "modelo"], as_index=False
    ).agg(
        f1_macro_mean=("f1_macro", "mean"), f1_macro_std=("f1_macro", "std"),
        accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
        precision_macro_mean=("precision_macro", "mean"), precision_macro_std=("precision_macro", "std"),
        recall_macro_mean=("recall_macro", "mean"), recall_macro_std=("recall_macro", "std"),
    )
    performance.to_csv(root / "comparacion_selectores_desempeno.csv", index=False)
    correlation_metrics = metrics[metrics["selector"] == "correlation"].copy()
    correlation_metrics["umbral_correlacion"] = correlation_metrics["best_params"].map(
        lambda value: float(json.loads(value)["select__threshold"])
    )
    threshold_counts = correlation_metrics.groupby(
        ["tarea", "clase_objetivo_ova", "umbral_correlacion"]
    ).size().unstack("umbral_correlacion", fill_value=0)
    threshold_counts = threshold_counts.reindex(
        columns=pipeline.CORRELATION_THRESHOLDS, fill_value=0
    )
    threshold_counts.to_csv(root / "comparacion_correlacion_umbrales.csv")

    selected_rows = []
    available_windows = sorted(metrics["window_samples"].unique().tolist())
    for window in available_windows:
        for task, target in TASKS:
            for selector in SELECTORS:
                selected_path = output_dir(selector, task, target, window) / "features_seleccionadas_outer_fold.csv"
                if not selected_path.is_file():
                    raise FileNotFoundError(f"Faltan features seleccionadas: {selected_path}")
                selected = pd.read_csv(selected_path)
                expected_pairs = {
                    (fold, model) for fold in range(1, 6)
                    for model in ("XGBoost", "SVM", "DT", "MLP", "KNN")
                }
                actual_pairs = set(zip(selected["fold"].astype(int), selected["modelo"].astype(str)))
                if actual_pairs != expected_pairs:
                    raise ValueError(f"Features seleccionadas incompletas en {selected_path}.")
                selected["selector"] = selector
                selected_rows.extend(selected.to_dict("records"))
        print(f"Features comparadas para ventana {window}.", flush=True)
    selected = pd.DataFrame(selected_rows)
    selected.to_csv(root / "comparacion_selectores_features_outer_fold.csv", index=False)
    stability = selected.groupby(
        ["selector", "tarea", "clase_objetivo_ova", "window_samples", "feature"], as_index=False
    ).agg(folds_selected=("fold", "nunique"), selection_score_mean=("selection_score", "mean"),
          rank_mean=("rank_within_fold", "mean"))
    stability["folds_selected_pct"] = 100 * stability["folds_selected"] / 5
    stability.to_csv(root / "comparacion_selectores_estabilidad.csv", index=False)

    overlaps = []
    for (task, target, window, fold, model), frame in selected.groupby(
        ["tarea", "clase_objetivo_ova", "window_samples", "fold", "modelo"]
    ):
        sets = {m: set(g["feature"]) for m, g in frame.groupby("selector")}
        for i, left in enumerate(SELECTORS):
            for right in SELECTORS[i + 1:]:
                inter, union = sets[left] & sets[right], sets[left] | sets[right]
                overlaps.append({
                    "tarea": task, "clase_objetivo_ova": target, "window_samples": window,
                    "fold": fold, "modelo": model, "selector_1": left, "selector_2": right,
                    "features_shared": len(inter), "jaccard": len(inter) / len(union) if union else 0,
                })
    overlap = pd.DataFrame(overlaps)
    overlap.to_csv(root / "comparacion_selectores_solapamiento_outer_fold.csv", index=False)
    overlap.groupby(
        ["tarea", "clase_objetivo_ova", "window_samples", "selector_1", "selector_2"], as_index=False
    ).agg(jaccard_mean=("jaccard", "mean"), jaccard_std=("jaccard", "std"),
          shared_features_mean=("features_shared", "mean")).to_csv(
        root / "comparacion_selectores_solapamiento.csv", index=False
    )
    common_rows = []
    for (task, target, window, fold, model), frame in selected.groupby(
        ["tarea", "clase_objetivo_ova", "window_samples", "fold", "modelo"]
    ):
        method_sets = [set(group["feature"]) for _, group in frame.groupby("selector")]
        common = set.intersection(*method_sets) if len(method_sets) == len(SELECTORS) else set()
        for feature in common:
            common_rows.append({"tarea": task, "clase_objetivo_ova": target,
                                "window_samples": window, "fold": fold,
                                "modelo": model, "feature": feature})
    common_columns = ["tarea", "clase_objetivo_ova", "window_samples", "fold", "modelo", "feature"]
    common = pd.DataFrame(common_rows, columns=common_columns)
    common.to_csv(root / "comparacion_selectores_interseccion_outer_fold.csv", index=False)
    common.groupby(
        ["tarea", "clase_objetivo_ova", "window_samples", "feature"], as_index=False
    ).agg(folds_common=("fold", "nunique"), model_fold_pairs=("modelo", "size")).to_csv(
        root / "comparacion_selectores_interseccion.csv", index=False
    )
    # Rank aggregation across models at each model's own best window for that task.
    rank_rows = []
    for task, target in TASKS:
        task_slug = task if target is None else f"clase_{target}_vs_resto"
        task_root = root / task
        if target is not None:
            task_root /= task_slug
        model_rows = []
        for model in ("XGBoost", "SVM", "DT", "MLP", "KNN"):
            candidate_rows = []
            for window in WINDOWS:
                summary_path = output_dir("anova", task, target, window) / "resumen_modelos.csv"
                if not summary_path.is_file():
                    continue
                summary = pd.read_csv(summary_path)
                match = summary[summary["modelo"] == model]
                if not match.empty:
                    candidate_rows.append((float(match.iloc[0]["f1_macro_mean"]), window))
            if not candidate_rows:
                continue
            _, best_window = max(candidate_rows)
            shap_path = output_dir("anova", task, target, best_window) / "shap_permutation_resumen.csv"
            if not shap_path.is_file():
                continue
            summary = pd.read_csv(shap_path)
            summary = summary[summary["modelo"] == model].copy()
            summary["rank_shap"] = summary["shap_mean_abs_mean"].rank(method="min", ascending=False)
            summary["rank_permutation"] = summary["permutation_f1_drop_mean"].rank(method="min", ascending=False)
            for _, row in summary.iterrows():
                model_rows.append({
                    "tarea": task, "clase_objetivo_ova": target or "", "modelo": model,
                    "ventana_optima": best_window, "feature": row["feature"],
                    "rank_shap": row["rank_shap"], "rank_permutation": row["rank_permutation"],
                })
        rank_rows.extend(model_rows)
    ranks = pd.DataFrame(rank_rows)
    if ranks.empty:
        consensus = pd.DataFrame(columns=[
            "tarea", "clase_objetivo_ova", "feature", "modelos",
            "rank_shap_sum", "rank_shap_mean", "rank_permutation_sum",
            "rank_permutation_mean", "top10_shap", "top10_permutation",
        ])
    else:
        consensus = ranks.groupby(["tarea", "clase_objetivo_ova", "feature"], as_index=False).agg(
            modelos=("modelo", "nunique"), rank_shap_sum=("rank_shap", "sum"),
            rank_shap_mean=("rank_shap", "mean"), rank_permutation_sum=("rank_permutation", "sum"),
            rank_permutation_mean=("rank_permutation", "mean"),
        )
        top_shap = ranks.assign(top10_shap=ranks["rank_shap"] <= 10).groupby(
            ["tarea", "clase_objetivo_ova", "feature"], as_index=False
        )["top10_shap"].sum()
        top_perm = ranks.assign(top10_permutation=ranks["rank_permutation"] <= 10).groupby(
            ["tarea", "clase_objetivo_ova", "feature"], as_index=False
        )["top10_permutation"].sum()
        consensus = consensus.merge(top_shap, on=["tarea", "clase_objetivo_ova", "feature"]).merge(
            top_perm, on=["tarea", "clase_objetivo_ova", "feature"]
        )
        consensus.to_csv(root / "ranking_consenso_importancias_modelos.csv", index=False)
    task_labels = {
        "clasificacion_fuente": "Fuente (DFB vs USPL)",
        "distancia_multiclase": "Distancia multiclase (0, 2, 20, 40 km)",
        "distancia_one_vs_all": None,
    }
    report_path = ROOT / "Docs" / "RESUMEN_RESULTADOS_NESTED_CV.md"
    report = report_path.read_text(encoding="utf-8")
    marker_start = "<!-- SELECTOR_COMPARISON_START -->"
    marker_end = "<!-- SELECTOR_COMPARISON_END -->"
    block = [
        marker_start,
        "### Comparación de selectores",
        "",
        "Se comparan cuatro métodos en los mismos folds externos. El CSV contiene todas las métricas por tarea, ventana y modelo; aquí se resumen los mejores resultados observados por tarea.",
        "",
        "| Tarea | Selector | Modelo | Ventana (muestras) | F1 macro (media ± DE) |",
        "|---|---|---|---:|---:|",
    ]
    for task, target in TASKS:
        label = task_labels[task] or f"One-vs-all: {target} km vs resto"
        subset = performance[
            (performance["tarea"] == task)
            & (performance["clase_objetivo_ova"] == (target or ""))
        ]
        best = subset.loc[subset["f1_macro_mean"].idxmax()]
        window_label = f"{int(best.window_samples):,}".replace(",", " ")
        score = f"{best.f1_macro_mean:.3f} ± {best.f1_macro_std:.3f}".replace(".", ",")
        block.append(
            f"| {label} | {SELECTOR_LABELS[best.selector]} | {best.modelo} | {window_label} | {score} |"
        )
    block.extend([
        "",
        "#### Umbrales de correlación elegidos por la CV interna",
        "",
        "Cada fila suma 175 combinaciones de modelo, fold externo y ventana. El umbral se elige solo dentro de la búsqueda interna.",
        "",
        "| Tarea | 0,5 | 0,6 | 0,7 | 0,8 | 0,9 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for task, target in TASKS:
        label = task_labels[task] or f"One-vs-all: {target} km vs resto"
        counts = threshold_counts.loc[(task, target or "")]
        block.append(
            f"| {label} | " + " | ".join(str(int(counts[value])) for value in pipeline.CORRELATION_THRESHOLDS) + " |"
        )
    block.extend([
        "",
        "#### Desempeño según tamaño de ventana",
        "",
        "Las curvas completas están disponibles por selector:",
        "",
        "![Nested CV con filtro de correlación](../results/nested_cv/figuras/desempeno_nested_cv_ventanas_correlation.svg)",
        "",
        "![Nested CV con ANOVA F](../results/nested_cv/figuras/desempeno_nested_cv_ventanas.svg)",
        "",
        "![Nested CV con chi²](../results/nested_cv/figuras/desempeno_nested_cv_ventanas_chi2.svg)",
        "",
        "![Nested CV con información mutua](../results/nested_cv/figuras/desempeno_nested_cv_ventanas_mutual_info.svg)",
        "",
        "Las métricas por tarea, ventana y modelo; la estabilidad de selección; y el solapamiento Jaccard entre selectores están en [los CSV comparativos](../results/nested_cv/).",
        "",
        "#### Similitud entre SHAP y Permutation Importance",
        "",
        "La figura resume la coincidencia entre las características de mayor ranking de ambos métodos de explicabilidad para el mejor modelo de cada tarea (ANOVA). Los gráficos por tarea están enlazados debajo.",
        "",
        "![Concordancia top-10 entre SHAP y Permutation Importance](../results/nested_cv/figuras/acuerdo_top10_mejores_por_tarea.png)",
        "",
        "Gráficos por tarea: [Fuente](../results/nested_cv/figuras/acuerdo_top10_clasificacion_fuente.svg) · [Distancia multiclase](../results/nested_cv/figuras/acuerdo_top10_distancia_multiclase.svg) · [0 km](../results/nested_cv/figuras/acuerdo_top10_ova_0km.svg) · [2 km](../results/nested_cv/figuras/acuerdo_top10_ova_2km.svg) · [20 km](../results/nested_cv/figuras/acuerdo_top10_ova_20km.svg) · [40 km](../results/nested_cv/figuras/acuerdo_top10_ova_40km.svg)",
        "",
        marker_end,
        "",
    ])
    importance_block = [
        "## 6. Importancia de características (ANOVA)",
        "",
        "Para cada tarea y modelo se muestran las diez características con mayor |SHAP| y las diez con mayor permutation importance en la ventana de mejor F1 macro de ese modelo. Los valores agregados provienen de los cinco folds externos. El ranking completo se conserva en los CSV por tarea y ventana.",
        "",
    ]
    for task, target in TASKS:
        label = task_labels[task] or f"One-vs-all: {target} km vs resto"
        importance_block.extend([f"### {label}", ""])
        task_performance = performance[
            (performance["selector"] == "anova")
            & (performance["tarea"] == task)
            & (performance["clase_objetivo_ova"] == (target or ""))
        ]
        for model in ("XGBoost", "SVM", "DT", "MLP", "KNN"):
            best = task_performance[task_performance["modelo"] == model].sort_values(
                "f1_macro_mean", ascending=False
            ).iloc[0]
            window = int(best["window_samples"])
            folder = output_dir("anova", task, target, window)
            importance = pd.read_csv(folder / "shap_permutation_resumen.csv")
            importance = importance[importance["modelo"] == model]
            shap_rows = importance.sort_values(
                "shap_mean_abs_mean", ascending=False
            ).head(10).reset_index(drop=True)
            permutation_rows = importance.sort_values(
                "permutation_f1_drop_mean", ascending=False
            ).head(10).reset_index(drop=True)
            jaccard_path = folder / "jaccard_topk_resumen.csv"
            jaccard = pd.read_csv(jaccard_path)
            jaccard = jaccard[(jaccard["modelo"] == model) & (jaccard["k"] == 10)]
            jaccard_mean = float(jaccard.iloc[0]["jaccard_mean"])
            jaccard_std = float(jaccard.iloc[0]["jaccard_std"])
            importance_block.extend([
                f"#### {model} — ventana óptima: {window:,} muestras; "
                f"F1 macro = {best['f1_macro_mean']:.3f}; "
                f"Jaccard@10 = {jaccard_mean:.3f} ± {jaccard_std:.3f}".replace(",", " "),
                "",
                "| # | Feature SHAP | SHAP absoluto medio | Feature Permutation | Caída media de F1 |",
                "|---:|---|---:|---|---:|",
            ])
            for rank, (shap_row, permutation_row) in enumerate(
                zip(shap_rows.itertuples(), permutation_rows.itertuples()), start=1
            ):
                importance_block.append(
                    f"| {rank} | `{shap_row.feature}` | {shap_row.shap_mean_abs_mean:.4g} | "
                    f"`{permutation_row.feature}` | {permutation_row.permutation_f1_drop_mean:.4g} |"
                )
            importance_block.append("")

    start = report.index("## 5. Desempeño")
    end = report.index("## 7. Lectura general y archivos fuente")
    report_heading = "## 5. Desempeño comparativo de los selectores"
    report = (
        report[:start]
        + report_heading
        + "\n\n"
        + performance_report_block(performance)
        + "\n\n"
        + "\n".join(importance_block)
        + "\n\n"
        + "\n".join(block)
        + "\n\n"
        + report[end:]
    )
    report_path.write_text(report, encoding="utf-8")
    print(f"Comparación guardada en {root}.", flush=True)


if __name__ == "__main__":
    main()
