#!/usr/bin/env python3
"""Nested-CV window sweep for source, multiclass distance, and one-vs-all."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from entrenamiento import feature_pipeline as pipeline

DEFAULT_WINDOWS = [1024, 4096, 16384, 65536, 131072, 262144, 327680]
SELECTORS = pipeline.SELECTORS
TASK_CHOICES = ("clasificacion_fuente", "distancia_multiclase", "distancia_one_vs_all")
DISTANCE_SOURCE_MODES = ("combined", "per_source", "both")
N_FOLDS = 5
XGB_CANDIDATES = 8
TOP_K_VALUES = [5, 10, 20, 30, 50]
SHAP_BACKGROUND_ROWS = 10
SHAP_EXPLAIN_ROWS = 10


def append_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    frame = pd.DataFrame(rows)
    if path.is_file():
        frame = pd.concat([pd.read_csv(path), frame], ignore_index=True)
    frame.to_csv(path, index=False)


def config_for(
    task: str,
    window: int,
    args,
    target: str | None = None,
    source: str | None = None,
) -> dict:
    config = {
        "analysis": task,
        "feature_selector": args.selector,
        "mutual_info_discrete_features": False,
        "skip_explainability": args.skip_explainability,
        "one_vs_all_positive_class": target or "",
        "window_samples": window,
        "folds_outer": N_FOLDS,
        "folds_inner": N_FOLDS,
        "windows_per_capture": args.windows_per_capture,
        "fs_hz": args.fs,
        "seed": args.seed,
        "xgboost_search_candidates": XGB_CANDIDATES,
        "xgboost_grid": (
            "n_estimators=[100,200]; max_depth=[2,4]; "
            "learning_rate=[0.05,0.1]; subsample=[0.85]; "
            "colsample_bytree=[0.85]; reg_lambda=[1.0]"
        ),
        "shap_method": "PermutationExplainer on predict_proba, or decision_function when probabilities are unavailable",
        "shap_background_rows": SHAP_BACKGROUND_ROWS,
        "shap_explain_rows_per_outer_fold": SHAP_EXPLAIN_ROWS,
        "permutation_repeats": 5,
        "feature_cache": str(
            pipeline.feature_cache_path(window, args.fs, args.windows_per_capture)
        ),
    }
    if source is not None:
        config["known_source"] = source
    if args.selector == "correlation":
        config["correlation_thresholds"] = pipeline.CORRELATION_THRESHOLDS
    return config


def make_output_dir(
    task: str,
    window: int,
    args,
    target: str | None = None,
    source: str | None = None,
) -> Path:
    root = pipeline.RESULTS_ROOT / "nested_cv" / f"selector_{args.selector}"
    if source is not None:
        root = root / "distancia_multiclase_por_fuente" / f"fuente_{source}"
    else:
        root = root / task
    if target is not None:
        root = root / f"clase_{target}_vs_resto"
    out = root / f"n{window}_fs{int(args.fs)}_wpc{args.windows_per_capture}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def subset_by_source(
    frame: pd.DataFrame,
    X: pd.DataFrame,
    source: str,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    mask = frame[pipeline.SOURCE_COL].astype(str) == source
    if not mask.any():
        raise ValueError(f"No hay capturas para la fuente '{source}'.")
    sub_frame = frame.loc[mask].reset_index(drop=True)
    sub_X = X.loc[mask].reset_index(drop=True)
    sub_distance_labels = sub_frame[pipeline.DISTANCE_COL].astype(str).to_numpy()
    return sub_frame, sub_X, sub_distance_labels


def extract_correlation_threshold_cv_results(
    search: GridSearchCV,
    task_name: str,
    target: str | None,
    window: int,
    fold: int,
    model_name: str,
) -> list[dict]:
    cv_results = search.cv_results_
    if "param_select__threshold" not in cv_results:
        return []
    params_list = cv_results["params"]
    mean_scores = np.asarray(cv_results["mean_test_score"], dtype=float)
    std_scores = np.asarray(cv_results["std_test_score"], dtype=float)
    best_threshold = float(search.best_params_["select__threshold"])

    by_threshold: dict[float, list[int]] = {}
    for idx, params in enumerate(params_list):
        threshold = float(params["select__threshold"])
        by_threshold.setdefault(threshold, []).append(idx)

    rows = []
    for threshold in sorted(by_threshold):
        indices = by_threshold[threshold]
        threshold_means = mean_scores[indices]
        best_local = int(np.nanargmax(threshold_means))
        best_idx = indices[best_local]
        grid_std = (
            float(np.nanstd(threshold_means, ddof=1))
            if len(threshold_means) > 1
            else 0.0
        )
        rows.append(
            {
                "tarea": task_name,
                "clase_objetivo_ova": target or "",
                "window_samples": window,
                "fold": fold,
                "modelo": model_name,
                "correlation_threshold": threshold,
                "f1_macro_mean": float(mean_scores[best_idx]),
                "f1_macro_std": float(std_scores[best_idx]),
                "grid_f1_macro_mean": float(np.nanmean(threshold_means)),
                "grid_f1_macro_std": grid_std,
                "n_candidates": len(indices),
                "is_best_threshold": bool(np.isclose(threshold, best_threshold)),
                "best_params": json.dumps(params_list[best_idx], sort_keys=True),
            }
        )
    return rows


def aggregate_correlation_threshold_results() -> None:
    corr_root = pipeline.RESULTS_ROOT / "nested_cv" / "selector_correlation"
    if not corr_root.is_dir():
        return
    files = sorted(corr_root.rglob("correlacion_umbrales_cv_results.csv"))
    if not files:
        return
    combined = pd.concat((pd.read_csv(path) for path in files), ignore_index=True)
    combined["clase_objetivo_ova"] = (
        combined["clase_objetivo_ova"].fillna("").astype(str)
    )
    nested_root = pipeline.RESULTS_ROOT / "nested_cv"
    combined.to_csv(nested_root / "correlacion_umbrales_cv_results.csv", index=False)
    summary = (
        combined.groupby(
            [
                "tarea",
                "clase_objetivo_ova",
                "window_samples",
                "modelo",
                "correlation_threshold",
            ],
            as_index=False,
        )
        .agg(
            f1_macro_mean=("f1_macro_mean", "mean"),
            f1_macro_std=("f1_macro_mean", "std"),
            inner_f1_macro_std_mean=("f1_macro_std", "mean"),
            grid_f1_macro_mean=("grid_f1_macro_mean", "mean"),
            times_selected_best=("is_best_threshold", "sum"),
            folds=("fold", "nunique"),
        )
        .sort_values(
            [
                "tarea",
                "clase_objetivo_ova",
                "window_samples",
                "modelo",
                "correlation_threshold",
            ]
        )
    )
    summary.to_csv(nested_root / "correlacion_umbrales_resumen.csv", index=False)


def verify_or_write_config(out: Path, config: dict) -> None:
    path = out / "configuracion.csv"
    if path.is_file():
        previous = pd.read_csv(path, dtype=str, keep_default_na=False).set_index("parametro")["valor"].to_dict()
        current = {
            str(k): json.dumps(v, ensure_ascii=False, sort_keys=True)
            if isinstance(v, (dict, list, tuple))
            else str(v)
            for k, v in config.items()
        }
        if previous != current:
            upgrade = previous.copy()
            if (
                upgrade.get("skip_explainability") == "True"
                and current.get("skip_explainability") == "False"
            ):
                upgrade["skip_explainability"] = "False"
            if upgrade != current:
                raise ValueError(
                    f"La configuración de {out} difiere de esta ejecución. "
                    "Archiva esa carpeta antes de volver a calcularla."
                )
            pipeline.write_config_csv(path, config)
    else:
        pipeline.write_config_csv(path, config)


def model_feature_importance(
    estimator,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    feature_names: list[str],
    seed: int,
    task_name: str,
    model_name: str,
    target: str | None,
    window: int,
    fold: int,
) -> tuple[list[dict], list[dict]]:
    rng = np.random.default_rng(seed)
    background_count = min(SHAP_BACKGROUND_ROWS, len(X_train))
    explain_count = min(SHAP_EXPLAIN_ROWS, len(X_test))
    background_idx = rng.choice(len(X_train), size=background_count, replace=False)
    explain_idx = rng.choice(len(X_test), size=explain_count, replace=False)
    background = X_train.iloc[background_idx].to_numpy()
    explain_data = X_test.iloc[explain_idx].to_numpy()

    if hasattr(estimator, "predict_proba"):
        predict_output = estimator.predict_proba
        shap_output = "predict_proba"
    else:
        predict_output = estimator.decision_function
        shap_output = "decision_function"

    def model_output(values):
        values = pd.DataFrame(values, columns=feature_names)
        return predict_output(values)

    explainer = shap.PermutationExplainer(
        model_output,
        background,
        seed=seed,
    )
    shap_values = explainer(
        explain_data,
        max_evals=2 * len(feature_names) + 1,
    ).values
    if isinstance(shap_values, list):
        shap_values = np.stack([np.asarray(values) for values in shap_values], axis=-1)
    absolute = np.abs(np.asarray(shap_values))
    if absolute.ndim < 2 or absolute.shape[1] != len(feature_names):
        raise ValueError(f"Forma SHAP no reconocida: {absolute.shape}")
    shap_scores = absolute.mean(axis=tuple(i for i in range(absolute.ndim) if i != 1))

    permutation = permutation_importance(
        estimator,
        X_test,
        y_test,
        scoring="f1_macro",
        n_repeats=5,
        random_state=seed,
        n_jobs=1,
    )
    permutation_scores = dict(zip(feature_names, permutation.importances_mean))
    importance_rows = [
        {
            "tarea": task_name,
            "clase_objetivo_ova": target or "",
            "window_samples": window,
            "fold": fold,
            "modelo": model_name,
            "feature": name,
            "shap_mean_abs": float(shap_scores[index]),
            "permutation_f1_drop": float(permutation_scores.get(name, 0.0)),
            "shap_rows_explained": explain_count,
            "shap_background_rows": background_count,
            "shap_method": "PermutationExplainer",
            "shap_output": shap_output,
        }
        for index, name in enumerate(feature_names)
    ]

    jaccard_rows = []
    shap_rank = {name: float(shap_scores[index]) for index, name in enumerate(feature_names)}
    permutation_rank = {name: float(permutation_scores.get(name, 0.0)) for name in feature_names}
    for k in TOP_K_VALUES:
        shap_top = set(sorted(shap_rank, key=shap_rank.get, reverse=True)[:k])
        perm_top = set(sorted(permutation_rank, key=permutation_rank.get, reverse=True)[:k])
        union = shap_top | perm_top
        jaccard_rows.append(
            {
                "tarea": task_name,
                "clase_objetivo_ova": target or "",
                "window_samples": window,
                "fold": fold,
                "modelo": model_name,
                "k": k,
                "features_shared": len(shap_top & perm_top),
                "union_features": len(union),
                "jaccard": len(shap_top & perm_top) / len(union) if union else 0.0,
            }
        )
    return importance_rows, jaccard_rows


def run_task(
    frame: pd.DataFrame,
    X: pd.DataFrame,
    feature_names: list[str],
    labels_for_split: np.ndarray,
    labels_for_score: np.ndarray,
    distance_labels: np.ndarray,
    task_name: str,
    window: int,
    args,
    target: str | None = None,
    source: str | None = None,
) -> None:
    groups = frame[pipeline.GROUP_COL].astype(str).to_numpy()
    output_dir = make_output_dir(task_name, window, args, target, source=source)
    verify_or_write_config(output_dir, config_for(task_name, window, args, target, source=source))
    metrics_path = output_dir / "metricas_outer_fold.csv"
    predictions_path = output_dir / "predicciones_outer_fold.csv"
    importance_path = output_dir / "shap_permutation_outer_fold.csv"
    jaccard_path = output_dir / "jaccard_topk_outer_fold.csv"
    checkpoint_path = output_dir / "checkpoint.csv"
    selected_path = output_dir / "features_seleccionadas_outer_fold.csv"
    corr_thresholds_path = output_dir / "correlacion_umbrales_cv_results.csv"

    completed = set()
    if checkpoint_path.is_file():
        checkpoint = pd.read_csv(checkpoint_path)
        completed = set(zip(checkpoint["fold"].astype(int), checkpoint["modelo"].astype(str)))

    outer_splits = pipeline.grouped_cv(labels_for_split, groups, N_FOLDS, seed=args.seed)
    model_task = "fuente" if task_name == "clasificacion_fuente" else "distancia_combinada"
    for fold_number, (train_idx, test_idx) in enumerate(outer_splits, start=1):
        inner_splits = pipeline.grouped_cv(
            labels_for_split[train_idx],
            groups[train_idx],
            N_FOLDS,
            seed=args.seed + fold_number,
        )
        for model_name, (estimator, param_grid) in pipeline.make_models(
            seed=args.seed + fold_number, task=model_task, selector=args.selector
        ).items():
            key = (fold_number, model_name)
            if key in completed:
                continue
            search = GridSearchCV(
                clone(estimator),
                param_grid,
                cv=inner_splits,
                scoring="f1_macro",
                n_jobs=1,
                refit=True,
                error_score="raise",
            )
            search.fit(X.iloc[train_idx], labels_for_split[train_idx])
            predicted = search.predict(X.iloc[test_idx])
            fitted = search.best_estimator_
            variance_mask = fitted.named_steps["variance"].get_support()
            selector_step = fitted.named_steps["select"]
            selected_mask = selector_step.get_support()
            post_variance_names = np.asarray(feature_names)[variance_mask]
            selected_names = post_variance_names[selected_mask]
            selected_scores = selector_step.scores_[selected_mask]
            selected_rows = [
                {
                    "tarea": task_name,
                    "clase_objetivo_ova": target or "",
                    "window_samples": window,
                    "fold": fold_number,
                    "modelo": model_name,
                    "feature": name,
                    "selection_score": float(score) if np.isfinite(score) else np.nan,
                    "rank_within_fold": rank,
                }
                for rank, (name, score) in enumerate(
                    sorted(zip(selected_names, selected_scores), key=lambda pair: np.nan_to_num(pair[1], nan=-np.inf), reverse=True),
                    start=1,
                )
            ]
            metric_row = {
                "tarea": task_name,
                "clase_objetivo_ova": target or "",
                "window_samples": window,
                "fold": fold_number,
                "modelo": model_name,
                "best_params": json.dumps(search.best_params_, sort_keys=True),
                **pipeline.scores(labels_for_score[test_idx], predicted),
            }
            prediction_rows = [
                {
                    "tarea": task_name,
                    "clase_objetivo_ova": target or "",
                    "window_samples": window,
                    "fold": fold_number,
                    "modelo": model_name,
                    "grupo_validacion": groups[row_idx],
                    "fuente": frame.iloc[row_idx][pipeline.SOURCE_COL],
                    "distancia_real": distance_labels[row_idx],
                    "etiqueta_real": labels_for_score[row_idx],
                    "etiqueta_predicha": prediction,
                }
                for row_idx, prediction in zip(test_idx, predicted)
            ]
            explain_rows = []
            jaccard_rows = []
            if not args.skip_explainability:
                explain_rows, jaccard_rows = model_feature_importance(
                    search.best_estimator_,
                    X.iloc[train_idx],
                    X.iloc[test_idx],
                    labels_for_split[test_idx],
                    feature_names,
                    args.seed + fold_number,
                    task_name,
                    model_name,
                    target,
                    window,
                    fold_number,
                )

            corr_threshold_rows = []
            if args.selector == "correlation":
                corr_threshold_rows = extract_correlation_threshold_cv_results(
                    search,
                    task_name,
                    target,
                    window,
                    fold_number,
                    model_name,
                )

            append_rows(metrics_path, [metric_row])
            append_rows(predictions_path, prediction_rows)
            append_rows(importance_path, explain_rows)
            append_rows(jaccard_path, jaccard_rows)
            append_rows(selected_path, selected_rows)
            append_rows(corr_thresholds_path, corr_threshold_rows)
            append_rows(checkpoint_path, [{"fold": fold_number, "modelo": model_name}])
            completed.add(key)
            print(
                f"  {task_name} {target or ''} N={window}: "
                f"fold {fold_number}/{N_FOLDS}, {model_name} listo.",
                flush=True,
            )

    metric_frame = pd.read_csv(metrics_path)
    summary = (
        metric_frame.groupby("modelo", as_index=False)
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            precision_macro_mean=("precision_macro", "mean"),
            recall_macro_mean=("recall_macro", "mean"),
            f1_macro_mean=("f1_macro", "mean"),
            f1_macro_std=("f1_macro", "std"),
        )
        .sort_values("f1_macro_mean", ascending=False)
    )
    summary.to_csv(output_dir / "resumen_modelos.csv", index=False)

    if importance_path.is_file():
        importance = pd.read_csv(importance_path)
        importance.groupby(["modelo", "feature"], as_index=False).agg(
            shap_mean_abs_mean=("shap_mean_abs", "mean"),
            shap_mean_abs_std=("shap_mean_abs", "std"),
            permutation_f1_drop_mean=("permutation_f1_drop", "mean"),
            permutation_f1_drop_std=("permutation_f1_drop", "std"),
            folds=("fold", "nunique"),
        ).sort_values("shap_mean_abs_mean", ascending=False).to_csv(
            output_dir / "shap_permutation_resumen.csv", index=False
        )
    if jaccard_path.is_file():
        jaccard = pd.read_csv(jaccard_path)
        jaccard.groupby(["modelo", "k"], as_index=False).agg(
            jaccard_mean=("jaccard", "mean"),
            jaccard_std=("jaccard", "std"),
            overlap_mean=("features_shared", "mean"),
            union_features_mean=("union_features", "mean"),
        ).to_csv(output_dir / "jaccard_topk_resumen.csv", index=False)
    if selected_path.is_file():
        selected = pd.read_csv(selected_path)
        selected.groupby(["modelo", "feature"], as_index=False).agg(
            folds_selected=("fold", "nunique"),
            selection_score_mean=("selection_score", "mean"),
            rank_mean=("rank_within_fold", "mean"),
        ).sort_values(["modelo", "rank_mean"]).to_csv(
            output_dir / "features_seleccionadas_resumen.csv", index=False
        )
    if corr_thresholds_path.is_file():
        corr_thresholds = pd.read_csv(corr_thresholds_path)
        corr_thresholds.groupby(["modelo", "correlation_threshold"], as_index=False).agg(
            f1_macro_mean=("f1_macro_mean", "mean"),
            f1_macro_std=("f1_macro_mean", "std"),
            inner_f1_macro_std_mean=("f1_macro_std", "mean"),
            grid_f1_macro_mean=("grid_f1_macro_mean", "mean"),
            times_selected_best=("is_best_threshold", "sum"),
            folds=("fold", "nunique"),
        ).sort_values(["modelo", "correlation_threshold"]).to_csv(
            output_dir / "correlacion_umbrales_resumen.csv", index=False
        )
    print(f"  Resultados guardados: {output_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=str, default=",".join(map(str, DEFAULT_WINDOWS)))
    parser.add_argument("--windows-per-capture", type=int, default=4)
    parser.add_argument("--fs", type=float, default=pipeline.DEFAULT_FS_HZ)
    parser.add_argument("--seed", type=int, default=pipeline.SEED)
    parser.add_argument("--selector", choices=["all", *SELECTORS], default="anova")
    parser.add_argument(
        "--tasks",
        type=str,
        default="all",
        help="Tareas a ejecutar: 'all' o lista separada por comas de clasificacion_fuente,distancia_multiclase,distancia_one_vs_all.",
    )
    parser.add_argument(
        "--distance-source-mode",
        choices=DISTANCE_SOURCE_MODES,
        default="combined",
        help=(
            "Escenario para distancia_multiclase: "
            "'combined' (sin conocer la fuente, flujo actual), "
            "'per_source' (fuente conocida: DFB y USPL por separado), "
            "o 'both' (ambos escenarios)."
        ),
    )
    parser.add_argument(
        "--sources",
        type=str,
        default=None,
        help="Fuentes a evaluar en modo per_source/both (por defecto todas las del manifiesto, p. ej. DFB,USPL).",
    )
    parser.add_argument("--skip-explainability", action="store_true")
    parser.add_argument("--force-extraction", action="store_true")
    args = parser.parse_args()
    selectors = SELECTORS if args.selector == "all" else (args.selector,)
    if args.tasks.strip().lower() == "all":
        selected_tasks = list(TASK_CHOICES)
    else:
        selected_tasks = list(dict.fromkeys(value.strip() for value in args.tasks.split(",") if value.strip()))
        invalid_tasks = [task for task in selected_tasks if task not in TASK_CHOICES]
        if not selected_tasks or invalid_tasks:
            parser.error(
                f"Tareas no válidas: {invalid_tasks}. Opciones: {', '.join(TASK_CHOICES)} o 'all'."
            )
    windows = list(dict.fromkeys(int(value.strip()) for value in args.windows.split(",")))
    if not windows or any(value < 128 for value in windows):
        parser.error("Cada ventana debe ser al menos 128 muestras.")

    capture_sizes = pipeline.capture_sample_counts()
    max_window = int(capture_sizes["muestras"].min())
    too_large = [window for window in windows if window > max_window]
    if too_large:
        parser.error(f"Ventanas {too_large} exceden el límite de {max_window} muestras.")
    available_sources = sorted(capture_sizes[pipeline.SOURCE_COL].astype(str).unique())
    if args.sources is None:
        selected_sources = available_sources
    else:
        source_lookup = {src.upper(): src for src in available_sources}
        requested = [value.strip() for value in args.sources.split(",") if value.strip()]
        invalid_sources = [src for src in requested if src.upper() not in source_lookup]
        if not requested or invalid_sources:
            parser.error(
                f"Fuentes no válidas: {invalid_sources}. Disponibles: {', '.join(available_sources)}."
            )
        selected_sources = list(dict.fromkeys(source_lookup[src.upper()] for src in requested))
    audit_path = pipeline.RESULTS_ROOT / "auditoria_tamanos_muestras.csv"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    capture_sizes.to_csv(audit_path, index=False)

    distances = sorted(capture_sizes[pipeline.DISTANCE_COL].astype(str).unique(), key=float)
    for window in windows:
        frame, cache_path = pipeline.load_or_extract_features(
            window,
            fs_hz=args.fs,
            windows_per_capture=args.windows_per_capture,
            force_extraction=args.force_extraction,
        )
        pipeline.write_feature_diagnostics(
            frame,
            window,
            fs_hz=args.fs,
            windows_per_capture=args.windows_per_capture,
        )
        feature_names = pipeline.feature_columns(frame)
        X = frame[feature_names].replace([np.inf, -np.inf], np.nan)
        distance_labels = frame[pipeline.DISTANCE_COL].astype(str).to_numpy()

        print(f"Ventana {window} muestras; caché {cache_path}", flush=True)
        for selector in selectors:
            args.selector = selector
            if "clasificacion_fuente" in selected_tasks:
                run_task(
                    frame,
                    X,
                    feature_names,
                    frame[pipeline.SOURCE_COL].astype(str).to_numpy(),
                    frame[pipeline.SOURCE_COL].astype(str).to_numpy(),
                    distance_labels,
                    "clasificacion_fuente",
                    window,
                    args,
                )
            if "distancia_multiclase" in selected_tasks:
                if args.distance_source_mode in ("combined", "both"):
                    run_task(
                        frame,
                        X,
                        feature_names,
                        distance_labels,
                        distance_labels,
                        distance_labels,
                        "distancia_multiclase",
                        window,
                        args,
                    )
                if args.distance_source_mode in ("per_source", "both"):
                    for source in selected_sources:
                        sub_frame, sub_X, sub_distance_labels = subset_by_source(
                            frame, X, source
                        )
                        run_task(
                            sub_frame,
                            sub_X,
                            feature_names,
                            sub_distance_labels,
                            sub_distance_labels,
                            sub_distance_labels,
                            f"distancia_multiclase_{source}",
                            window,
                            args,
                            source=source,
                        )
            if "distancia_one_vs_all" in selected_tasks:
                for target in distances:
                    binary_labels = np.where(distance_labels == target, target, f"no_{target}")
                    run_task(
                        frame,
                        X,
                        feature_names,
                        binary_labels,
                        binary_labels,
                        distance_labels,
                        "distancia_one_vs_all",
                        window,
                        args,
                        target=target,
                    )

    sweep_config = {
        "tasks": [
            "clasificacion_fuente",
            "distancia_multiclase",
            "distancia_one_vs_all (cuatro clasificadores binarios)",
        ],
        "windows": windows,
        "outer_folds": N_FOLDS,
        "inner_folds": N_FOLDS,
        "windows_per_capture": args.windows_per_capture,
        "fs_hz": args.fs,
        "seed": args.seed,
        "capture_count": len(capture_sizes),
        "minimum_capture_samples": int(capture_sizes["muestras"].min()),
        "maximum_capture_samples": int(capture_sizes["muestras"].max()),
        "xgboost_search_candidates": XGB_CANDIDATES,
        "correlation_thresholds": list(pipeline.CORRELATION_THRESHOLDS),
        "feature_diagnostics": str(pipeline.FEATURE_AUDIT_DIR),
        "shap_method": "PermutationExplainer; predict_proba, or decision_function when unavailable",
        "sample_audit_csv": str(audit_path),
    }
    if selected_tasks == list(TASK_CHOICES) and args.distance_source_mode in ("combined", "both"):
        for selector in selectors:
            config_path = pipeline.RESULTS_ROOT / "nested_cv" / f"selector_{selector}" / "barrida_config.csv"
            pipeline.write_config_csv(config_path, sweep_config)
    if "distancia_multiclase" in selected_tasks and args.distance_source_mode in ("per_source", "both"):
        per_source_config = {
            **sweep_config,
            "tasks": [f"distancia_multiclase_{source}" for source in selected_sources],
            "distance_source_mode": args.distance_source_mode,
            "known_sources": selected_sources,
        }
        for selector in selectors:
            config_path = (
                pipeline.RESULTS_ROOT
                / "nested_cv"
                / f"selector_{selector}"
                / "barrida_distancia_por_fuente_config.csv"
            )
            pipeline.write_config_csv(config_path, per_source_config)
    if "correlation" in selectors:
        aggregate_correlation_threshold_results()
    print(f"Barrido completado para selector(es): {', '.join(selectors)}.", flush=True)


if __name__ == "__main__":
    main()
