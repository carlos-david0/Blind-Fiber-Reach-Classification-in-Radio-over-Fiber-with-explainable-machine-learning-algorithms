import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from entrenamiento import feature_pipeline as pipeline
from entrenamiento.barrida_tamanos_completa import verify_or_write_config


class CorrelationFilterTests(unittest.TestCase):
    def test_drops_later_column_for_positive_or_negative_correlation(self):
        values = np.array(
            [
                [1.0, 2.0, 4.0],
                [2.0, 4.0, 1.0],
                [3.0, 6.0, 3.0],
                [4.0, 8.0, 2.0],
            ]
        )

        selector = pipeline.CorrelationFilter(threshold=0.99).fit(values)

        np.testing.assert_array_equal(selector.get_support(), [True, False, True])
        self.assertEqual(selector.transform(values).shape, (4, 2))

    def test_threshold_keeps_features_below_cutoff(self):
        values = np.array(
            [
                [0.0, 0.0],
                [1.0, 1.0],
                [2.0, 0.0],
                [3.0, 1.0],
            ]
        )

        selector = pipeline.CorrelationFilter(threshold=0.9).fit(values)

        np.testing.assert_array_equal(selector.get_support(), [True, True])

    def test_rejects_out_of_range_threshold(self):
        with self.assertRaises(ValueError):
            pipeline.CorrelationFilter(threshold=0).fit(np.ones((4, 2)))

    def test_correlation_filter_fits_inside_model_pipeline(self):
        rng = np.random.default_rng(42)
        first = rng.normal(size=40)
        values = pd.DataFrame(
            {
                "first": first,
                "duplicate": first * 2,
                "independent": rng.normal(size=40),
            }
        )
        labels = np.tile([0, 1], 20)
        estimator, _ = pipeline.make_models(
            task="fuente", selector="correlation"
        )["KNN"]
        search = GridSearchCV(
            estimator,
            {
                "select__threshold": [0.7],
                "model__n_neighbors": [3],
                "model__weights": ["uniform"],
                "model__p": [2],
            },
            cv=StratifiedKFold(n_splits=2),
            scoring="accuracy",
        )

        search.fit(values, labels)

        self.assertIn("select__threshold", search.best_params_)
        self.assertEqual(len(search.predict(values)), len(labels))
        self.assertEqual(
            int(search.best_estimator_.named_steps["select"].get_support().sum()),
            2,
        )


class FeatureDiagnosticsTests(unittest.TestCase):
    def test_writes_matrix_correlated_pairs_and_normality_statistics(self):
        frame = pd.DataFrame(
            {
                "fuente": ["A", "A", "B", "B"],
                "feature_a": [1.0, 2.0, 3.0, 4.0],
                "feature_b": [2.0, 4.0, 6.0, 8.0],
                "feature_c": [4.0, 1.0, 3.0, 2.0],
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            with patch.object(pipeline, "FEATURE_AUDIT_DIR", output_dir):
                pipeline.write_feature_diagnostics(frame, 1024)

            matrix = pd.read_csv(
                output_dir / "correlacion_matriz_n1024_fs937500_wpc4.csv",
                index_col=0,
            )
            pairs = pd.read_csv(
                output_dir / "correlacion_pares_umbral_0p7_n1024_fs937500_wpc4.csv"
            )
            normality = pd.read_csv(
                output_dir / "normalidad_shapiro_n1024_fs937500_wpc4.csv"
            )

        self.assertAlmostEqual(matrix.loc["feature_a", "feature_b"], 1.0)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs.loc[0, "feature_1"], "feature_a")
        self.assertEqual(set(normality.columns), {
            "feature", "n", "media", "desviacion_estandar", "asimetria",
            "curtosis_exceso", "shapiro_w", "shapiro_p",
        })
        self.assertEqual(len(normality), 3)

    def test_resume_config_allows_enabling_explainability(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            path = output / "configuracion.csv"
            pipeline.write_config_csv(
                path,
                {"feature_selector": "anova", "skip_explainability": True},
            )

            verify_or_write_config(
                output,
                {"feature_selector": "anova", "skip_explainability": False},
            )

            saved = pd.read_csv(path).set_index("parametro")["valor"].to_dict()
        self.assertEqual(saved["skip_explainability"], "False")


if __name__ == "__main__":
    unittest.main()
