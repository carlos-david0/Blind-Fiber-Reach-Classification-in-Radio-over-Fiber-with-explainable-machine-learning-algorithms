"""Clasifica la distancia usando conjuntamente las fuentes DFB y USPL."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from entrenamiento import feature_pipeline as pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", type=int, default=4096)
    parser.add_argument("--folds", type=int, choices=[5], default=5)
    parser.add_argument("--windows-per-capture", type=int, default=4)
    parser.add_argument("--fs", type=float, default=pipeline.DEFAULT_FS_HZ)
    parser.add_argument("--seed", type=int, default=pipeline.SEED)
    parser.add_argument("--force-extraction", action="store_true")
    args = parser.parse_args()

    frame, cache_path = pipeline.load_or_extract_features(
        args.window,
        fs_hz=args.fs,
        windows_per_capture=args.windows_per_capture,
        force_extraction=args.force_extraction,
    )
    features = pipeline.feature_columns(frame)
    if not features:
        raise ValueError("El CSV de características no contiene columnas TSFEL.")
    X = frame[features].replace([np.inf, -np.inf], np.nan)
    y = frame[pipeline.DISTANCE_COL].astype(str).to_numpy()
    groups = frame[pipeline.GROUP_COL].astype(str).to_numpy()
    outer_splits = pipeline.grouped_cv(
        y, groups, args.folds, seed=args.seed
    )

    fold_results = []
    predictions = []
    for model_name, (estimator, param_grid) in pipeline.make_models(
        seed=args.seed, task="distancia_combinada"
    ).items():
        for fold_number, (train_idx, test_idx) in enumerate(outer_splits, start=1):
            inner_splits = pipeline.grouped_cv(
                y[train_idx],
                groups[train_idx],
                args.folds,
                seed=args.seed + fold_number,
            )
            search = GridSearchCV(
                clone(estimator),
                param_grid,
                cv=inner_splits,
                scoring="f1_macro",
                n_jobs=1,
                refit=True,
                error_score="raise",
            )
            search.fit(X.iloc[train_idx], y[train_idx])
            predicted = search.predict(X.iloc[test_idx])
            fold_results.append(
                {
                    "window_samples": args.window,
                    "fold": fold_number,
                    "modelo": model_name,
                    "best_params": json.dumps(search.best_params_, sort_keys=True),
                    **pipeline.scores(y[test_idx], predicted),
                }
            )
            predictions.extend(
                {
                    "window_samples": args.window,
                    "fold": fold_number,
                    "modelo": model_name,
                    "fuente": frame.iloc[row_idx][pipeline.SOURCE_COL],
                    "grupo_validacion": groups[row_idx],
                    "distancia_real": y[row_idx],
                    "distancia_predicha": prediction,
                }
                for row_idx, prediction in zip(test_idx, predicted)
            )
        print(f"  Clasificación combinada: {model_name} terminado.", flush=True)

    run_name = f"n{args.window}_fs{int(args.fs)}_wpc{args.windows_per_capture}"
    output_dir = pipeline.RESULTS_ROOT / "estimacion_completa" / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    fold_frame = pd.DataFrame(fold_results)
    fold_frame.to_csv(output_dir / "estimacion_metricas_por_fold.csv", index=False)
    pd.DataFrame(predictions).to_csv(
        output_dir / "estimacion_predicciones.csv", index=False
    )
    summary = (
        fold_frame.groupby("modelo", as_index=False)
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
    summary.to_csv(output_dir / "estimacion_resumen.csv", index=False)
    config = {
        "analysis": "clasificacion de distancia combinando DFB y USPL",
        "window_samples": args.window,
        "folds": args.folds,
        "outer_folds": args.folds,
        "inner_folds": args.folds,
        "xgboost_search_candidates": 8,
        "xgboost_grid": "n_estimators=[100,200]; max_depth=[2,4]; learning_rate=[0.05,0.1]; subsample=[0.85]; colsample_bytree=[0.85]; reg_lambda=[1.0]",
        "windows_per_capture": args.windows_per_capture,
        "fs_hz": args.fs,
        "seed": args.seed,
        "feature_cache": str(cache_path),
        "outer_cv": "StratifiedGroupKFold por grupo de captura",
        "inner_cv": "StratifiedGroupKFold para seleccion de hiperparametros",
        "preprocessing": "imputacion, varianza, seleccion y escalado dentro de Pipeline",
    }
    pipeline.write_config_csv(output_dir / "estimacion_config.csv", config)
    print(summary.to_string(index=False))
    print(f"Resultados: {output_dir}")


if __name__ == "__main__":
    main()
