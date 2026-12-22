import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from comparativas import comparar_selectores
from entrenamiento import barrida_tamanos_completa as bar
from entrenamiento import feature_pipeline as pipeline


def _synthetic_dataset(seed: int = 2026, per_source_dist: int = 6) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    rng = np.random.default_rng(seed)
    rows = []
    for src in ("DFB", "USPL"):
        for dist in ("0", "2", "20", "40"):
            for idx in range(per_source_dist):
                base = rng.normal(float(dist) * 0.1 + (0.0 if src == "DFB" else 5.0))
                rows.append(
                    {
                        pipeline.SOURCE_COL: src,
                        pipeline.DISTANCE_COL: dist,
                        pipeline.GROUP_COL: f"{src}_{dist}_cap_{idx}",
                        "f1": base,
                        "f2": base * 0.9 + rng.normal(0.0, 0.2),
                        "f3": base * 0.5 + rng.normal(0.0, 0.5),
                        "f4": rng.normal(1.0),
                    }
                )
    frame = pd.DataFrame(rows)
    feature_names = ["f1", "f2", "f3", "f4"]
    X = frame[feature_names]
    return frame, X, feature_names


_REAL_MAKE_MODELS = pipeline.make_models


def _fast_make_models(seed: int, task: str, selector: str, single_candidate: bool = False):
    est, _ = _REAL_MAKE_MODELS(seed=seed, task=task, selector=selector)["KNN"]
    grid = {"model__n_neighbors": [3] if single_candidate else [3, 5]}
    if selector == "correlation":
        grid["select__threshold"] = list(pipeline.CORRELATION_THRESHOLDS)
    else:
        grid["select__percentile"] = [50]
    return {"KNN": (est, grid)}


class KnownSourceDistanceTests(unittest.TestCase):
    """Pruebas unitarias para [C-1]: distancia multiclase combinada vs por fuente conocida."""

    def test_subset_by_source_filters_and_rejects_unknown(self):
        frame, X, _ = _synthetic_dataset(per_source_dist=2)

        sub_frame, sub_X, sub_dist = bar.subset_by_source(frame, X, "DFB")

        self.assertEqual(len(sub_frame), 8)
        self.assertEqual(len(sub_X), 8)
        self.assertEqual(set(sub_frame[pipeline.SOURCE_COL]), {"DFB"})
        self.assertEqual(len(sub_dist), 8)
        with self.assertRaises(ValueError):
            bar.subset_by_source(frame, X, "FUENTE_INEXISTENTE")

    def test_output_dir_and_config_differentiate_combined_vs_known_source(self):
        args = argparse.Namespace(
            selector="anova",
            skip_explainability=True,
            windows_per_capture=4,
            fs=937500.0,
            seed=2026,
        )
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(pipeline, "RESULTS_ROOT", Path(tmp)):
                combined_dir = bar.make_output_dir("distancia_multiclase", 1024, args)
                dfb_dir = bar.make_output_dir(
                    "distancia_multiclase_DFB", 1024, args, source="DFB"
                )

            self.assertIn("distancia_multiclase/n1024_fs937500_wpc4", combined_dir.as_posix())
            self.assertIn(
                "distancia_multiclase_por_fuente/fuente_DFB/n1024_fs937500_wpc4",
                dfb_dir.as_posix(),
            )
            self.assertNotEqual(combined_dir, dfb_dir)

            combined_cfg = bar.config_for("distancia_multiclase", 1024, args)
            dfb_cfg = bar.config_for(
                "distancia_multiclase_DFB", 1024, args, source="DFB"
            )
            self.assertNotIn("known_source", combined_cfg)
            self.assertEqual(dfb_cfg["known_source"], "DFB")

    def test_run_task_combined_and_per_source_preserve_contracts_and_groups(self):
        frame, X, feature_names = _synthetic_dataset(per_source_dist=4)
        args = argparse.Namespace(
            selector="anova",
            skip_explainability=True,
            windows_per_capture=4,
            fs=937500.0,
            seed=2026,
        )
        d_all = frame[pipeline.DISTANCE_COL].astype(str).to_numpy()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            with (
                patch.object(pipeline, "RESULTS_ROOT", tmp_root),
                patch.object(bar, "N_FOLDS", 2),
                patch.object(
                    pipeline,
                    "make_models",
                    lambda seed, task, selector: _fast_make_models(
                        seed, task, selector, single_candidate=True
                    ),
                ),
            ):
                bar.run_task(
                    frame, X, feature_names, d_all, d_all, d_all,
                    "distancia_multiclase", 1024, args,
                )
                for src in ("DFB", "USPL"):
                    sf, sX, sd = bar.subset_by_source(frame, X, src)
                    bar.run_task(
                        sf, sX, feature_names, sd, sd, sd,
                        f"distancia_multiclase_{src}", 1024, args, source=src,
                    )

            p_comb = tmp_root / "nested_cv/selector_anova/distancia_multiclase/n1024_fs937500_wpc4"
            p_dfb = tmp_root / "nested_cv/selector_anova/distancia_multiclase_por_fuente/fuente_DFB/n1024_fs937500_wpc4"
            p_uspl = tmp_root / "nested_cv/selector_anova/distancia_multiclase_por_fuente/fuente_USPL/n1024_fs937500_wpc4"

            expected_metrics_cols = [
                "tarea", "clase_objetivo_ova", "window_samples", "fold",
                "modelo", "best_params", "accuracy", "precision_macro",
                "recall_macro", "f1_macro",
            ]
            for path, task_label, expected_sources, expected_preds in [
                (p_comb, "distancia_multiclase", {"DFB", "USPL"}, len(frame)),
                (p_dfb, "distancia_multiclase_DFB", {"DFB"}, len(frame) // 2),
                (p_uspl, "distancia_multiclase_USPL", {"USPL"}, len(frame) // 2),
            ]:
                metrics = pd.read_csv(path / "metricas_outer_fold.csv")
                preds = pd.read_csv(path / "predicciones_outer_fold.csv")
                self.assertEqual(list(metrics.columns), expected_metrics_cols)
                self.assertEqual(len(metrics), 2)
                self.assertEqual(set(metrics["tarea"]), {task_label})
                self.assertEqual(set(preds["fuente"]), expected_sources)
                self.assertEqual(len(preds), expected_preds)
                self.assertEqual(preds["grupo_validacion"].nunique(), expected_preds)


class CorrelationThresholdPersistenceTests(unittest.TestCase):
    """Pruebas unitarias para [C-2]: persistencia de cv_results_ por umbral de correlación."""

    def test_extract_correlation_threshold_cv_results_handles_corr_and_non_corr(self):
        frame, X, _ = _synthetic_dataset(per_source_dist=5)
        y = frame[pipeline.DISTANCE_COL].astype(str).to_numpy()
        est, grid = _fast_make_models(2026, "distancia_combinada", "correlation")["KNN"]
        search_corr = GridSearchCV(
            est, grid, cv=StratifiedKFold(n_splits=2), scoring="f1_macro"
        ).fit(X, y)

        rows = bar.extract_correlation_threshold_cv_results(
            search_corr, "distancia_multiclase", None, 1024, 1, "KNN"
        )
        self.assertEqual(len(rows), len(pipeline.CORRELATION_THRESHOLDS))
        self.assertEqual(
            [r["correlation_threshold"] for r in rows],
            list(pipeline.CORRELATION_THRESHOLDS),
        )
        self.assertEqual(sum(1 for r in rows if r["is_best_threshold"]), 1)
        self.assertTrue(all(r["n_candidates"] == 2 for r in rows))

        est_a, grid_a = _fast_make_models(2026, "distancia_combinada", "anova")["KNN"]
        search_anova = GridSearchCV(
            est_a, grid_a, cv=StratifiedKFold(n_splits=2), scoring="f1_macro"
        ).fit(X, y)
        self.assertEqual(
            bar.extract_correlation_threshold_cv_results(
                search_anova, "distancia_multiclase", None, 1024, 1, "KNN"
            ),
            [],
        )

    def test_run_task_and_aggregate_persist_thresholds_without_altering_contracts(self):
        frame, X, feature_names = _synthetic_dataset(per_source_dist=4)
        labels = frame[pipeline.DISTANCE_COL].astype(str).to_numpy()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            with (
                patch.object(pipeline, "RESULTS_ROOT", tmp_root),
                patch.object(bar, "N_FOLDS", 2),
                patch.object(
                    pipeline,
                    "make_models",
                    lambda seed, task, selector: _fast_make_models(
                        seed, task, selector, single_candidate=True
                    ),
                ),
            ):
                args_corr = argparse.Namespace(
                    selector="correlation", skip_explainability=True,
                    windows_per_capture=4, fs=937500.0, seed=2026,
                )
                bar.run_task(
                    frame, X, feature_names, labels, labels, labels,
                    "distancia_multiclase", 1024, args_corr,
                )
                bar.aggregate_correlation_threshold_results()

                args_anova = argparse.Namespace(
                    selector="anova", skip_explainability=True,
                    windows_per_capture=4, fs=937500.0, seed=2026,
                )
                bar.run_task(
                    frame, X, feature_names, labels, labels, labels,
                    "distancia_multiclase", 1024, args_anova,
                )

            p_corr = tmp_root / "nested_cv/selector_correlation/distancia_multiclase/n1024_fs937500_wpc4"
            p_anova = tmp_root / "nested_cv/selector_anova/distancia_multiclase/n1024_fs937500_wpc4"

            cv_df = pd.read_csv(p_corr / "correlacion_umbrales_cv_results.csv")
            sum_df = pd.read_csv(p_corr / "correlacion_umbrales_resumen.csv")
            self.assertEqual(len(cv_df), 10)
            self.assertEqual(
                sorted(cv_df["correlation_threshold"].unique()),
                list(pipeline.CORRELATION_THRESHOLDS),
            )
            self.assertEqual(len(sum_df), 5)
            self.assertTrue((sum_df["folds"] == 2).all())

            agg_cv = pd.read_csv(tmp_root / "nested_cv/correlacion_umbrales_cv_results.csv")
            agg_sum = pd.read_csv(tmp_root / "nested_cv/correlacion_umbrales_resumen.csv")
            self.assertEqual(len(agg_cv), 10)
            self.assertEqual(len(agg_sum), 5)

            resumen = pd.read_csv(p_corr / "resumen_modelos.csv")
            self.assertEqual(
                list(resumen.columns),
                [
                    "modelo", "accuracy_mean", "accuracy_std",
                    "precision_macro_mean", "recall_macro_mean",
                    "f1_macro_mean", "f1_macro_std",
                ],
            )
            self.assertFalse((p_anova / "correlacion_umbrales_cv_results.csv").exists())
            self.assertFalse((p_anova / "correlacion_umbrales_resumen.csv").exists())


class SeparatedExplainabilityTests(unittest.TestCase):
    """Pruebas unitarias para [C-3]: interpretabilidad separada fuente vs distancia."""

    @staticmethod
    def _write_run_fixture(
        folder: Path,
        f1_score: float,
        shap_scores: dict[str, float],
        perm_scores: dict[str, float],
        jaccard_10: float,
    ) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            [
                {
                    "modelo": "KNN",
                    "accuracy_mean": f1_score,
                    "accuracy_std": 0.01,
                    "precision_macro_mean": f1_score,
                    "recall_macro_mean": f1_score,
                    "f1_macro_mean": f1_score,
                    "f1_macro_std": 0.01,
                }
            ]
        ).to_csv(folder / "resumen_modelos.csv", index=False)

        pd.DataFrame(
            [
                {
                    "modelo": "KNN",
                    "feature": feat,
                    "shap_mean_abs_mean": shap_scores[feat],
                    "shap_mean_abs_std": 0.001,
                    "permutation_f1_drop_mean": perm_scores[feat],
                    "permutation_f1_drop_std": 0.001,
                    "folds": 5,
                }
                for feat in shap_scores
            ]
        ).to_csv(folder / "shap_permutation_resumen.csv", index=False)

        pd.DataFrame(
            [
                {
                    "modelo": "KNN",
                    "k": 10,
                    "jaccard_mean": jaccard_10,
                    "jaccard_std": 0.02,
                    "overlap_mean": 5.0,
                    "union_features_mean": 10.0,
                }
            ]
        ).to_csv(folder / "jaccard_topk_resumen.csv", index=False)

    def test_export_separated_explainability_splits_source_and_distance(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            nested_root = tmp_root / "nested_cv"
            nested_root.mkdir(parents=True, exist_ok=True)

            legacy_path = nested_root / "ranking_consenso_importancias_modelos.csv"
            legacy_content = "tarea,feature\nlegacy,keep_me\n"
            legacy_path.write_text(legacy_content, encoding="utf-8")

            with patch.object(pipeline, "RESULTS_ROOT", tmp_root):
                # Fuente: 4096 gana (0.95) sobre 1024 (0.70)
                self._write_run_fixture(
                    comparar_selectores.output_dir("anova", "clasificacion_fuente", None, 1024),
                    f1_score=0.70,
                    shap_scores={"feat_source": 0.1, "feat_dist": 0.9},
                    perm_scores={"feat_source": 0.1, "feat_dist": 0.9},
                    jaccard_10=0.20,
                )
                self._write_run_fixture(
                    comparar_selectores.output_dir("anova", "clasificacion_fuente", None, 4096),
                    f1_score=0.95,
                    shap_scores={"feat_source": 0.8, "feat_dist": 0.1},
                    perm_scores={"feat_source": 0.7, "feat_dist": 0.1},
                    jaccard_10=0.85,
                )
                # Distancia multiclase + one-vs-all 0 km
                self._write_run_fixture(
                    comparar_selectores.output_dir("anova", "distancia_multiclase", None, 4096),
                    f1_score=0.82,
                    shap_scores={"feat_source": 0.05, "feat_dist": 0.75},
                    perm_scores={"feat_source": 0.05, "feat_dist": 0.65},
                    jaccard_10=0.60,
                )
                self._write_run_fixture(
                    comparar_selectores.output_dir("anova", "distancia_one_vs_all", "0", 1024),
                    f1_score=0.88,
                    shap_scores={"feat_source": 0.02, "feat_dist": 0.80},
                    perm_scores={"feat_source": 0.03, "feat_dist": 0.70},
                    jaccard_10=0.72,
                )

                comparar_selectores.export_separated_explainability(nested_root)

            rank_src = pd.read_csv(nested_root / "ranking_consenso_fuente.csv")
            rank_dst = pd.read_csv(nested_root / "ranking_consenso_distancia.csv")
            agr_src = pd.read_csv(nested_root / "acuerdo_shap_permutation_fuente.csv")
            agr_dst = pd.read_csv(nested_root / "acuerdo_shap_permutation_distancia.csv")

            self.assertEqual(set(rank_src["grupo_tareas"]), {"fuente"})
            self.assertEqual(rank_src.iloc[0]["feature"], "feat_source")
            self.assertEqual(int(rank_src.iloc[0]["evaluaciones"]), 1)

            self.assertEqual(set(rank_dst["grupo_tareas"]), {"distancia"})
            self.assertEqual(rank_dst.iloc[0]["feature"], "feat_dist")
            self.assertEqual(int(rank_dst.iloc[0]["evaluaciones"]), 2)
            self.assertEqual(int(rank_dst.iloc[0]["tareas"]), 2)

            self.assertEqual(len(agr_src), 1)
            self.assertEqual(agr_src.iloc[0]["tarea"], "clasificacion_fuente")
            self.assertEqual(int(agr_src.iloc[0]["ventana_optima"]), 4096)
            self.assertAlmostEqual(float(agr_src.iloc[0]["jaccard_mean"]), 0.85)

            self.assertEqual(set(agr_dst["tarea"]), {"distancia_multiclase", "distancia_one_vs_all"})
            self.assertEqual(len(agr_dst), 2)

            self.assertEqual(legacy_path.read_text(encoding="utf-8"), legacy_content)


if __name__ == "__main__":
    unittest.main()
