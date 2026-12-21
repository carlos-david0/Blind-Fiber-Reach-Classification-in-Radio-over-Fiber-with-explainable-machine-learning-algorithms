#!/usr/bin/env python3
"""Completa SHAP/permutation para selectores, tareas y ventanas elegidos."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from entrenamiento import feature_pipeline as pipeline
from entrenamiento.barrida_tamanos_completa import TOP_K_VALUES, model_feature_importance

FS_HZ = 937500.0
WINDOWS = [1024, 4096, 16384, 65536, 131072, 262144, 327680]
TASKS = [
    ("clasificacion_fuente", None), ("distancia_multiclase", None),
    ("distancia_one_vs_all", "0"), ("distancia_one_vs_all", "2"),
    ("distancia_one_vs_all", "20"), ("distancia_one_vs_all", "40"),
]
MODELS = ("XGBoost", "SVM", "DT", "MLP", "KNN")


def save_model_rows(path: Path, rows: list[dict], model: str) -> None:
    current = pd.DataFrame(rows)
    if path.is_file():
        existing = pd.read_csv(path)
        existing = existing[existing["modelo"] != model]
        current = pd.concat([existing, current], ignore_index=True)
    current.to_csv(path, index=False)


def folder(selector, task, target, window):
    path = pipeline.RESULTS_ROOT / "nested_cv" / f"selector_{selector}" / task
    if target is not None:
        path /= f"clase_{target}_vs_resto"
    return path / f"n{window}_fs{int(FS_HZ)}_wpc4"


def has_complete_explanations(output: Path, model: str) -> bool:
    importance_path = output / "shap_permutation_outer_fold.csv"
    if not importance_path.is_file():
        return False
    importance = pd.read_csv(importance_path)
    expected_folds = set(range(1, 6))
    importance_folds = set(
        importance.loc[importance["modelo"] == model, "fold"].astype(int)
    )
    if not expected_folds <= importance_folds:
        return False

    jaccard_path = output / "jaccard_topk_outer_fold.csv"
    if jaccard_path.is_file():
        jaccard = pd.read_csv(jaccard_path)
        jaccard_folds = set(jaccard.loc[jaccard["modelo"] == model, "fold"].astype(int))
        return expected_folds <= jaccard_folds

    summary_path = output / "jaccard_topk_resumen.csv"
    if not summary_path.is_file():
        return False
    summary = pd.read_csv(summary_path)
    ks = set(summary.loc[summary["modelo"] == model, "k"].astype(int))
    return set(TOP_K_VALUES) <= ks


def recalculate_model(selector, task, target, model, window, seed):
    output = folder(selector, task, target, window)
    if has_complete_explanations(output, model):
        print(f"{selector} · {task} · {model} · N={window}: explicabilidad completa; se reutiliza.")
        return

    raw = pd.read_csv(output / "metricas_outer_fold.csv")
    raw = raw[raw["modelo"] == model]
    frame, _ = pipeline.load_or_extract_features(window, fs_hz=FS_HZ)
    names = pipeline.feature_columns(frame)
    X = frame[names].replace([np.inf, -np.inf], np.nan)
    groups = frame[pipeline.GROUP_COL].astype(str).to_numpy()
    dist = frame[pipeline.DISTANCE_COL].astype(str).to_numpy()
    if task == "clasificacion_fuente":
        labels = frame[pipeline.SOURCE_COL].astype(str).to_numpy()
        model_task = "fuente"
    elif task == "distancia_multiclase":
        labels, model_task = dist, "distancia_combinada"
    else:
        labels = np.where(dist == target, target, f"no_{target}")
        model_task = "distancia_combinada"
    splits = pipeline.grouped_cv(labels, groups, 5, seed=seed)
    imp_rows, jac_rows = [], []
    for fold, (train_idx, test_idx) in enumerate(splits, start=1):
        params = json.loads(raw.loc[raw["fold"] == fold, "best_params"].iloc[0])
        if isinstance(params.get("model__hidden_layer_sizes"), list):
            params["model__hidden_layer_sizes"] = tuple(params["model__hidden_layer_sizes"])
        template = pipeline.make_models(
            seed=seed + fold, task=model_task, selector=selector
        )[model][0]
        estimator = clone(template).set_params(**params)
        estimator.fit(X.iloc[train_idx], labels[train_idx])
        imp, jac = model_feature_importance(
            estimator, X.iloc[train_idx], X.iloc[test_idx], labels[test_idx], names,
            seed + fold, task, model, target, window, fold,
        )
        imp_rows.extend(imp)
        jac_rows.extend(jac)
    save_model_rows(output / "shap_permutation_outer_fold.csv", imp_rows, model)
    save_model_rows(output / "jaccard_topk_outer_fold.csv", jac_rows, model)
    summary = pd.DataFrame(imp_rows).groupby(["modelo", "feature"], as_index=False).agg(
        shap_mean_abs_mean=("shap_mean_abs", "mean"), shap_mean_abs_std=("shap_mean_abs", "std"),
        permutation_f1_drop_mean=("permutation_f1_drop", "mean"),
        permutation_f1_drop_std=("permutation_f1_drop", "std"), folds=("fold", "nunique"),
    )
    save_model_rows(output / "shap_permutation_resumen.csv", summary.to_dict("records"), model)
    jaccard_summary = pd.DataFrame(jac_rows).groupby(["modelo", "k"], as_index=False).agg(
        jaccard_mean=("jaccard", "mean"), jaccard_std=("jaccard", "std"),
        overlap_mean=("features_shared", "mean"), union_features_mean=("union_features", "mean"),
    )
    save_model_rows(output / "jaccard_topk_resumen.csv", jaccard_summary.to_dict("records"), model)
    print(f"{selector} · {task} · {model} · N={window}: explicabilidad guardada.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selector", choices=["all", *pipeline.SELECTORS], default="anova")
    parser.add_argument("--all-windows", action="store_true")
    args = parser.parse_args()

    selectors = pipeline.SELECTORS if args.selector == "all" else (args.selector,)
    seed = pipeline.SEED
    for selector in selectors:
        for task, target in TASKS:
            for model in MODELS:
                if args.all_windows:
                    windows = WINDOWS
                else:
                    candidates = []
                    for window in WINDOWS:
                        summary = pd.read_csv(folder(selector, task, target, window) / "resumen_modelos.csv")
                        row = summary[summary["modelo"] == model].iloc[0]
                        candidates.append((float(row["f1_macro_mean"]), window))
                    windows = [max(candidates)[1]]
                for window in windows:
                    recalculate_model(selector, task, target, model, window, seed)


if __name__ == "__main__":
    main()
