#!/usr/bin/env python3
"""Recalcula SHAP/permutation en la ventana óptima de cada modelo y tarea."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import feature_pipeline as pipeline
from models.barrida_tamanos_completa import model_feature_importance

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


def folder(task, target, window):
    path = pipeline.RESULTS_ROOT / "nested_cv" / "selector_anova" / task
    if target is not None:
        path /= f"clase_{target}_vs_resto"
    return path / f"n{window}_fs{int(FS_HZ)}_wpc4"


def main():
    seed = pipeline.SEED
    for task, target in TASKS:
        for model in MODELS:
            candidates = []
            for window in WINDOWS:
                summary = pd.read_csv(folder(task, target, window) / "resumen_modelos.csv")
                row = summary[summary["modelo"] == model].iloc[0]
                candidates.append((float(row["f1_macro_mean"]), window))
            _, window = max(candidates)
            output = folder(task, target, window)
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
                template = pipeline.make_models(seed=seed + fold, task=model_task, selector="anova")[model][0]
                estimator = clone(template).set_params(**params)
                estimator.fit(X.iloc[train_idx], labels[train_idx])
                imp, jac = model_feature_importance(
                    estimator, X.iloc[train_idx], X.iloc[test_idx], labels[test_idx], names,
                    seed + fold, task, model, target, window, fold,
                )
                imp_rows.extend(imp)
                jac_rows.extend(jac)
            save_model_rows(output / "shap_permutation_outer_fold.csv", imp_rows, model)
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
            print(f"{task} · {model} · ventana {window}: importancias guardadas.", flush=True)


if __name__ == "__main__":
    main()
