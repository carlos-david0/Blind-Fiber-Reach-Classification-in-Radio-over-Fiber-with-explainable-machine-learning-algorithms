#!/usr/bin/env python3
"""Compara métricas nested-CV y persistencia de features de tres selectores."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectPercentile, VarianceThreshold, chi2, f_classif, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import feature_pipeline as pipeline

WINDOWS = [1024, 4096, 16384, 65536, 131072, 262144, 327680]
TASKS = [
    ("clasificacion_fuente", None), ("distancia_multiclase", None),
    ("distancia_one_vs_all", "0"), ("distancia_one_vs_all", "2"),
    ("distancia_one_vs_all", "20"), ("distancia_one_vs_all", "40"),
]
SELECTORS = ("anova", "chi2", "mutual_info")
FS_HZ = 937500


def output_dir(selector: str, task: str, target: str | None, window: int) -> Path:
    base = pipeline.RESULTS_ROOT / "nested_cv" / f"selector_{selector}"
    base /= task
    if target is not None:
        base /= f"clase_{target}_vs_resto"
    return base / f"n{window}_fs{FS_HZ}_wpc4"


def selected_features(X, labels, groups, task, target, window):
    rows = []
    names = np.asarray(X.columns)
    folds = pipeline.grouped_cv(labels, groups, 5, seed=pipeline.SEED)
    for fold, (train, _) in enumerate(folds, start=1):
        data = SimpleImputer(strategy="median").fit_transform(X.iloc[train])
        variance = VarianceThreshold(threshold=1e-12).fit(data)
        data = variance.transform(data)
        reduced_names = names[variance.get_support()]
        for selector in SELECTORS:
            values, score_func = data, f_classif
            if selector == "chi2":
                scaler = MinMaxScaler().fit(values)
                values, score_func = scaler.transform(values), chi2
            elif selector == "mutual_info":
                score_func = lambda a, b: mutual_info_classif(
                    a, b, discrete_features=False, random_state=pipeline.SEED + fold
                )
            fitted = SelectPercentile(score_func=score_func, percentile=50).fit(values, labels[train])
            scores = fitted.scores_
            order = np.argsort(-np.nan_to_num(scores, nan=-np.inf), kind="stable")
            ranks = np.empty(len(order), dtype=int)
            ranks[order] = np.arange(1, len(order) + 1)
            for idx in np.flatnonzero(fitted.get_support()):
                rows.append({
                    "tarea": task, "clase_objetivo_ova": target or "", "window_samples": window,
                    "fold": fold, "selector": selector, "feature": reduced_names[idx],
                    "selection_score": float(scores[idx]) if np.isfinite(scores[idx]) else np.nan,
                    "rank_within_fold": int(ranks[idx]),
                })
    return rows


def performance_report_block(performance: pd.DataFrame) -> str:
    available_windows = sorted(performance["window_samples"].unique().tolist())
    labels = {
        ("clasificacion_fuente", ""): "Fuente (DFB vs USPL)",
        ("distancia_multiclase", ""): "Distancia multiclase (0, 2, 20, 40 km)",
        ("distancia_one_vs_all", "0"): "One-vs-all: 0 km vs resto",
        ("distancia_one_vs_all", "2"): "One-vs-all: 2 km vs resto",
        ("distancia_one_vs_all", "20"): "One-vs-all: 20 km vs resto",
        ("distancia_one_vs_all", "40"): "One-vs-all: 40 km vs resto",
    }
    base = performance[performance["selector"] == "anova"].copy()
    def fmt(mean, std):
        return f"{mean:.3f} ± {std:.3f}".replace(".", ",")
    def fmt_int(value):
        return f"{int(value):,}".replace(",", " ")
    def metrics_row(row):
        return [fmt(row.f1_macro_mean, row.f1_macro_std), fmt(row.accuracy_mean, row.accuracy_std),
                fmt(row.precision_macro_mean, row.precision_macro_std), fmt(row.recall_macro_mean, row.recall_macro_std)]

    out = ["### 5.1 Mejor resultado global por tarea", "",
           "| Tarea | Mejor modelo | Ventana óptima (muestras) | F1 macro (media ± DE) | Exactitud (media ± DE) | Precisión macro (media ± DE) | Recall macro (media ± DE) |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for task, target in TASKS:
        sub = base[(base["tarea"] == task) & (base["clase_objetivo_ova"] == (target or ""))]
        row = sub.loc[sub["f1_macro_mean"].idxmax()]
        a,b,c,d = metrics_row(row)
        out.append(f"| {labels[(task,target or '')]} | **{row.modelo}** | {fmt_int(row.window_samples)} | {a} | {b} | {c} | {d} |")

    out.extend(["", "### 5.2 Mejor desempeño por modelo en cada tarea", "",
                "| Tarea | Modelo | Ventana óptima (muestras) | F1 macro (media ± DE) | Exactitud (media ± DE) | Precisión macro (media ± DE) | Recall macro (media ± DE) |",
                "|---|---|---:|---:|---:|---:|---:|"])
    for task, target in TASKS:
        sub = base[(base["tarea"] == task) & (base["clase_objetivo_ova"] == (target or ""))]
        for model in ("XGBoost", "SVM", "DT", "MLP", "KNN"):
            row = sub[sub["modelo"] == model].sort_values("f1_macro_mean", ascending=False).iloc[0]
            vals = " | ".join(metrics_row(row))
            out.append(f"| {labels[(task,target or '')]} | {model} | {fmt_int(row.window_samples)} | {vals} |")

    out.extend(["", "### 5.3 Desempeño completo del barrido de ventanas (7 ventanas × 5 modelos)", "",
                "Los valores son media ± desviación estándar de los cinco folds externos.", "",
                "![Desempeño en Nested CV según tamaño de ventana por tarea y modelo](../Data/resultados/nested_cv/figuras/desempeno_nested_cv_ventanas.png)", "",
                "La gráfica complementaria presenta solo XGBoost, con una curva por tarea. El marcador grande identifica la ventana con mayor F1 macro medio de esa tarea.", "",
                "![Desempeño de XGBoost por tarea y tamaño de ventana](../Data/resultados/nested_cv/figuras/desempeno_xgboost_tareas_por_ventana.png)", "",
                "**Ventana de mayor F1 macro medio para XGBoost (ANOVA):**", "",
                "| Tarea | Ventana (muestras) | F1 macro (media ± DE) | Exactitud (media ± DE) |",
                "|---|---:|---:|---:|"])
    for task, target in TASKS:
        sub = base[(base["tarea"] == task) & (base["clase_objetivo_ova"] == (target or "")) & (base["modelo"] == "XGBoost")]
        row = sub.loc[sub["f1_macro_mean"].idxmax()]
        out.append(f"| {labels[(task,target or '')]} | {fmt_int(row.window_samples)} | {fmt(row.f1_macro_mean,row.f1_macro_std)} | {fmt(row.accuracy_mean,row.accuracy_std)} |")
    for task, target in TASKS:
        out.extend(["", f"#### {labels[(task,target or '')]}", "",
                    "| Ventana (muestras) | Modelo | F1 macro (media ± DE) | Exactitud (media ± DE) | Precisión macro (media ± DE) | Recall macro (media ± DE) |",
                    "|---:|---|---:|---:|---:|---:|"])
        sub = base[(base["tarea"] == task) & (base["clase_objetivo_ova"] == (target or ""))]
        for window in available_windows:
            for model in ("XGBoost", "SVM", "KNN", "DT", "MLP"):
                matches = sub[(sub["window_samples"] == window) & (sub["modelo"] == model)]
                if matches.empty:
                    continue
                row = matches.iloc[0]
                out.append(f"| {fmt_int(window)} | {model} | " + " | ".join(metrics_row(row)) + " |")
    return "\n".join(out)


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

    selected_rows = []
    available_windows = sorted(metrics["window_samples"].unique().tolist())
    for window in available_windows:
        frame, _ = pipeline.load_or_extract_features(window)
        X = frame[pipeline.feature_columns(frame)].replace([np.inf, -np.inf], np.nan)
        dist = frame[pipeline.DISTANCE_COL].astype(str).to_numpy()
        groups = frame[pipeline.GROUP_COL].astype(str).to_numpy()
        for task, target in TASKS:
            if task == "clasificacion_fuente":
                labels = frame[pipeline.SOURCE_COL].astype(str).to_numpy()
            elif task == "distancia_multiclase":
                labels = dist
            else:
                labels = np.where(dist == target, target, f"no_{target}")
            selected_rows.extend(selected_features(X, labels, groups, task, target, window))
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
    for (task, target, window, fold), frame in selected.groupby(
        ["tarea", "clase_objetivo_ova", "window_samples", "fold"]
    ):
        sets = {m: set(g["feature"]) for m, g in frame.groupby("selector")}
        for i, left in enumerate(SELECTORS):
            for right in SELECTORS[i + 1:]:
                inter, union = sets[left] & sets[right], sets[left] | sets[right]
                overlaps.append({
                    "tarea": task, "clase_objetivo_ova": target, "window_samples": window,
                    "fold": fold, "selector_1": left, "selector_2": right,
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
    for (task, target, window, fold), frame in selected.groupby(
        ["tarea", "clase_objetivo_ova", "window_samples", "fold"]
    ):
        method_sets = [set(group["feature"]) for _, group in frame.groupby("selector")]
        common = set.intersection(*method_sets) if len(method_sets) == len(SELECTORS) else set()
        for feature in common:
            common_rows.append({"tarea": task, "clase_objetivo_ova": target,
                                "window_samples": window, "fold": fold, "feature": feature})
    common = pd.DataFrame(common_rows, columns=["tarea", "clase_objetivo_ova", "window_samples", "fold", "feature"])
    common.to_csv(root / "comparacion_selectores_interseccion_tres_outer_fold.csv", index=False)
    common.groupby(["tarea", "clase_objetivo_ova", "window_samples", "feature"], as_index=False).agg(
        folds_common=("fold", "nunique")
    ).to_csv(root / "comparacion_selectores_interseccion_tres.csv", index=False)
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
    xgb_table = [
        "<!-- XGBOOST_WINDOW_SUMMARY_START -->",
        "**Ventana de mayor F1 macro medio para XGBoost (ANOVA):**",
        "",
        "| Tarea | Ventana (muestras) | F1 macro (media ± DE) | Exactitud (media ± DE) |",
        "|---|---:|---:|---:|",
    ]
    for task, target in TASKS:
        label = task_labels[task] or f"One-vs-all: {target} km vs resto"
        sub = performance[(performance["selector"] == "anova") & (performance["tarea"] == task)
                          & (performance["clase_objetivo_ova"] == (target or ""))
                          & (performance["modelo"] == "XGBoost")]
        best = sub.loc[sub["f1_macro_mean"].idxmax()]
        window_label = f"{int(best.window_samples):,}".replace(",", " ")
        f1_score = f"{best.f1_macro_mean:.3f} ± {best.f1_macro_std:.3f}".replace(".", ",")
        accuracy = f"{best.accuracy_mean:.3f} ± {best.accuracy_std:.3f}".replace(".", ",")
        xgb_table.append(
            f"| {label} | {window_label} | {f1_score} | {accuracy} |"
        )
    xgb_table.append("<!-- XGBOOST_WINDOW_SUMMARY_END -->")
    xs, xe = "<!-- XGBOOST_WINDOW_SUMMARY_START -->", "<!-- XGBOOST_WINDOW_SUMMARY_END -->"
    if xs in report and xe in report:
        report = report.split(xs)[0] + "\n".join(xgb_table) + report.split(xe, 1)[1]
    else:
        anchor = "![Desempeño de XGBoost por tarea y tamaño de ventana](../Data/resultados/nested_cv/figuras/desempeno_xgboost_tareas_por_ventana.png)"
        report = report.replace(anchor, anchor + "\n\n" + "\n".join(xgb_table))
    marker_start, marker_end = "<!-- RANKING_CONSENSO_START -->", "<!-- RANKING_CONSENSO_END -->"
    block = [
        marker_start,
        "### Consenso de importancia entre modelos",
        "",
        "Para cada tarea, se tomó la ventana con mayor F1 de cada modelo. Se ordenaron por separado SHAP y Permutation Importance dentro de cada modelo; luego se sumaron y promediaron los rangos entre los cinco modelos. Un rango medio menor indica mayor importancia compartida. La columna `Top 10` cuenta en cuántos modelos aparece cada feature entre las diez primeras.",
        "",
    ]
    for task, target in TASKS:
        label = task_labels[task] or f"One-vs-all: {target} km vs resto"
        subset = consensus[(consensus["tarea"] == task) & (consensus["clase_objetivo_ova"] == (target or ""))]
        if subset.empty:
            block.extend([f"#### {label}", "", "Sin resultados SHAP/permutation disponibles para el consenso de modelos.", ""])
            continue
        block.extend([f"#### {label}", "", "| # | Feature (SHAP) | Rango medio SHAP | Top 10 modelos | Feature (Permutation) | Rango medio Permutation | Top 10 modelos |", "|---:|---|---:|---:|---|---:|---:|"])
        shap = subset.sort_values(["rank_shap_mean", "feature"]).head(10).reset_index(drop=True)
        perm = subset.sort_values(["rank_permutation_mean", "feature"]).head(10).reset_index(drop=True)
        for i in range(10):
            a, b = shap.iloc[i], perm.iloc[i]
            block.append(
                f"| {i+1} | `{a.feature}` | {a.rank_shap_mean:.1f} | {int(a.top10_shap)}/5 | "
                f"`{b.feature}` | {b.rank_permutation_mean:.1f} | {int(b.top10_permutation)}/5 |"
            )
        block.append("")
    block.extend([
        "### Comparación de los selectores",
        "",
        "El F1 se resume como media ± desviación estándar de los cinco folds externos. Para la tabla compacta se toma, por tarea, modelo y selector, su mejor ventana; la tabla completa por selector, tarea, ventana y modelo está en `Data/resultados/nested_cv/comparacion_selectores_desempeno.csv`.",
        "",
        "#### Mejor resultado observado en la ablación por tarea",
        "",
        "Se muestra el máximo F1 macro medio del barrido para cada tarea, junto con su selector, modelo y ventana. Es una comparación exploratoria sobre las ventanas y modelos evaluados.",
        "",
        "| Tarea | Selector | Modelo | Ventana (muestras) | F1 macro (media ± DE) |",
        "|---|---|---|---:|---:|",
    ])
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
            f"| {label} | {best.selector} | {best.modelo} | {window_label} | {score} |"
        )
    block.extend([
        "",
        "Las curvas completas de todos los modelos y tamaños de ventana se muestran por separado para cada selector:",
        "",
        "![Nested CV con ANOVA F](../Data/resultados/nested_cv/figuras/desempeno_nested_cv_ventanas.svg)",
        "",
        "![Nested CV con chi²](../Data/resultados/nested_cv/figuras/desempeno_nested_cv_ventanas_chi2.svg)",
        "",
        "![Nested CV con información mutua](../Data/resultados/nested_cv/figuras/desempeno_nested_cv_ventanas_mutual_info.svg)",
        "",
        "La frecuencia y rango de selección por feature están en [`comparacion_selectores_estabilidad.csv`](../Data/resultados/nested_cv/comparacion_selectores_estabilidad.csv); los solapamientos Jaccard por fold, en [`comparacion_selectores_solapamiento.csv`](../Data/resultados/nested_cv/comparacion_selectores_solapamiento.csv); y el detalle de cada fold y feature seleccionada, en [`comparacion_selectores_features_outer_fold.csv`](../Data/resultados/nested_cv/comparacion_selectores_features_outer_fold.csv). La selección se calcula en los mismos folds externos y usa el pipeline de imputación, varianza y función de puntuación configurado para cada método.",
        "",
    ])
    def metric_cell(row, mean_column, std_column):
        mean, std = row[mean_column], row[std_column]
        if pd.isna(mean) or pd.isna(std):
            return "n/d"
        return f"{mean:.3f} ± {std:.3f}".replace(".", ",")

    for task, target in TASKS:
        label = task_labels[task] or f"One-vs-all: {target} km vs resto"
        block.extend([f"#### {label}", "", "| Modelo | ANOVA F: F1 ± DE; exactitud ± DE (ventana) | Chi²: F1 ± DE; exactitud ± DE (ventana) | Información mutua: F1 ± DE; exactitud ± DE (ventana) |", "|---|---|---|---|"])
        for model in ("XGBoost", "SVM", "DT", "MLP", "KNN"):
            cells = []
            for selector in SELECTORS:
                sub = performance[(performance["selector"] == selector) & (performance["tarea"] == task)
                                  & (performance["clase_objetivo_ova"] == (target or ""))
                                  & (performance["modelo"] == model)]
                best = sub.loc[sub["f1_macro_mean"].idxmax()]
                cells.append(
                    f"{best.f1_macro_mean:.3f} ± {best.f1_macro_std:.3f}; "
                    f"{best.accuracy_mean:.3f} ± {best.accuracy_std:.3f} "
                    f"(N={int(best.window_samples):,})".replace(",", " ").replace(".", ",")
                )
            block.append(f"| {model} | " + " | ".join(cells) + " |")
        block.extend([
            "",
            f"Desempeño completo por ventana y modelo para {label} (F1 macro medio ± DE; exactitud media ± DE):",
            "",
            "| Ventana (muestras) | Modelo | ANOVA F1 | ANOVA exactitud | Chi² F1 | Chi² exactitud | Información mutua F1 | Información mutua exactitud |",
            "|---:|---|---:|---:|---:|---:|---:|---:|",
        ])
        for window in WINDOWS:
            for model in ("XGBoost", "SVM", "DT", "MLP", "KNN"):
                row_cells = []
                for selector in SELECTORS:
                    match = performance[
                        (performance["selector"] == selector)
                        & (performance["tarea"] == task)
                        & (performance["clase_objetivo_ova"] == (target or ""))
                        & (performance["window_samples"] == window)
                        & (performance["modelo"] == model)
                    ]
                    row = match.iloc[0]
                    row_cells.extend([
                        metric_cell(row, "f1_macro_mean", "f1_macro_std"),
                        metric_cell(row, "accuracy_mean", "accuracy_std"),
                    ])
                block.append(
                    f"| {window:,} | {model} | ".replace(",", " ")
                    + " | ".join(row_cells)
                    + " |"
                )
        # At the baseline XGBoost-optimal window, compare the three selected sets.
        base = performance[(performance["selector"] == "anova") & (performance["tarea"] == task)
                           & (performance["clase_objetivo_ova"] == (target or ""))
                           & (performance["modelo"] == "XGBoost")]
        reference_window = int(base.loc[base["f1_macro_mean"].idxmax(), "window_samples"])
        pairs = overlap[(overlap["tarea"] == task) & (overlap["clase_objetivo_ova"] == (target or ""))
                        & (overlap["window_samples"] == reference_window)]
        block.extend(["", f"Solapamiento de features en la ventana de referencia de XGBoost con ANOVA ({reference_window:,} muestras):".replace(",", " "), "",
                      "| Par de selectores | Jaccard medio ± DE | Features compartidas (media) |", "|---|---:|---:|"])
        for (left, right), pair in pairs.groupby(["selector_1", "selector_2"]):
            block.append(f"| {left} vs {right} | {pair.jaccard.mean():.3f} ± {pair.jaccard.std():.3f} | {pair.features_shared.mean():.1f} |")
        shared_three = common[(common["tarea"] == task) & (common["clase_objetivo_ova"] == (target or ""))
                              & (common["window_samples"] == reference_window)]
        per_fold_counts = shared_three.groupby("fold").size().reindex(range(1, 6), fill_value=0)
        persistent_three = shared_three.groupby("feature")["fold"].nunique()
        persistent_three = persistent_three[persistent_three == 5].index.tolist()
        block.extend(["", f"Features seleccionadas por los tres métodos: {per_fold_counts.mean():.1f} ± {per_fold_counts.std():.1f} por fold externo; presentes en los cinco folds: "
                      + (", ".join(f"`{feature}`" for feature in persistent_three) or "ninguna"), ""])
        block.extend(["", "Features más persistentes entre folds externos en esa misma ventana (seleccionadas en al menos 4/5 folds):"])
        for selector in SELECTORS:
            stable = stability[(stability["selector"] == selector) & (stability["tarea"] == task)
                               & (stability["clase_objetivo_ova"] == (target or ""))
                               & (stability["window_samples"] == reference_window)
                               & (stability["folds_selected"] >= 4)].sort_values(
                                   ["folds_selected", "rank_mean"], ascending=[False, True]).head(5)
            names = ", ".join(f"`{row.feature}` ({int(row.folds_selected)}/5)" for row in stable.itertuples())
            block.append(f"- **{selector}:** {names or 'ninguna feature alcanzó 4/5 folds'}")
        block.append("")
    block.append(marker_end)
    if marker_start in report and marker_end in report:
        before = report.split(marker_start)[0]
        after = report.split(marker_end, 1)[1]
        report = before + "\n".join(block) + after
    else:
        report = report.replace("## 7. Lectura general y archivos fuente", "## 6.1 Consenso y comparación de selectores\n\n" + "\n".join(block) + "\n\n## 7. Lectura general y archivos fuente")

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

    importance_start = "## 6. Importancia de características (ANOVA)"
    consensus_start = "<!-- RANKING_CONSENSO_START -->"
    if importance_start in report and consensus_start in report:
        before = report.split(importance_start)[0]
        after = report[report.index(consensus_start):]
        report = before + "\n".join(importance_block) + "\n\n" + after

    start = report.index("### 5.1 Mejor resultado global por tarea")
    end = report.index("## 6. Importancia de características")
    report = report[:start] + performance_report_block(performance) + "\n\n" + report[end:]
    report_path.write_text(report, encoding="utf-8")
    print(f"Comparación guardada en {root}.", flush=True)


if __name__ == "__main__":
    main()
