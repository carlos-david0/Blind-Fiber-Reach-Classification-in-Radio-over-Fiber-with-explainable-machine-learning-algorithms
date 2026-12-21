"""Shared data loading, TSFEL extraction, feature cache, and model utilities."""

from __future__ import annotations

import hashlib
import json
import re
import warnings
from functools import lru_cache, partial
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import tsfel
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin

from sklearn.feature_selection import (
    SelectPercentile,
    VarianceThreshold,
    chi2,
    f_classif,
    mutual_info_classif,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import check_array, check_is_fitted
from xgboost import XGBClassifier
from scipy.stats import kurtosis, shapiro, skew

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "Base_de_datos"
MANIFEST = DATA_ROOT / "Dataset" / "manifest.csv"
RESULTS_ROOT = PROJECT_ROOT / "results"
FEATURE_CACHE_DIR = RESULTS_ROOT / "ventanas"
FEATURE_AUDIT_DIR = RESULTS_ROOT / "auditoria_caracteristicas"
EXTRACTOR_VERSION = 1
TSFEL_VERSION = version("tsfel")
SEED = 2026
DEFAULT_FS_HZ = 937_500.0
CORRELATION_THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)
SELECTORS = ("correlation", "anova", "chi2", "mutual_info")

SOURCE_COL = "fuente"
DISTANCE_COL = "distancia_km"
GROUP_COL = "grupo_validacion"
META_COLS = {
    SOURCE_COL,
    DISTANCE_COL,
    "potencia_lanzamiento_dbm",
    "frecuencia_mhz",
    "tasa_csv_mbps",
    "npz",
    "captura",
    GROUP_COL,
    "osnr_clave",
    "snr_clave",
    "fs_hz",
}
FEATURE_LEVELS = ("statistical", "temporal", "spectral")
OSNR_RE = re.compile(r"osnr([0-9]+(?:p[0-9]+)?)db", re.IGNORECASE)
SNR_RE = re.compile(r"snr([0-9]+(?:p[0-9]+)?)db", re.IGNORECASE)
_MUTUAL_INFO_CACHE: dict[bytes, np.ndarray] = {}


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Drop later columns in pairs whose absolute Pearson correlation is high."""

    def __init__(self, threshold: float = 0.7):
        self.threshold = threshold

    def fit(self, X, y=None):
        values = check_array(X, dtype=np.float64)
        if not 0 < self.threshold <= 1:
            raise ValueError("threshold debe estar en el intervalo (0, 1].")

        self.n_features_in_ = values.shape[1]
        correlations = pd.DataFrame(values).corr(method="pearson").abs().fillna(0.0).to_numpy()
        support = np.ones(self.n_features_in_, dtype=bool)
        for column in range(self.n_features_in_):
            previous = np.flatnonzero(support[:column])
            if previous.size and np.any(correlations[previous, column] >= self.threshold):
                support[column] = False

        self.support_ = support
        correlations_no_self = correlations.copy()
        np.fill_diagonal(correlations_no_self, 0.0)
        denominator = max(self.n_features_in_ - 1, 1)
        self.scores_ = -correlations_no_self.sum(axis=0) / denominator
        return self

    def transform(self, X):
        check_is_fitted(self, "support_")
        values = check_array(X, dtype=np.float64)
        if values.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Se esperaban {self.n_features_in_} características, "
                f"se recibieron {values.shape[1]}."
            )
        return values[:, self.support_]

    def get_support(self):
        check_is_fitted(self, "support_")
        return self.support_.copy()


def _cached_mutual_info_classif(
    X: np.ndarray,
    y: np.ndarray,
    *,
    discrete_features: bool = False,
    random_state: int | None = None,
) -> np.ndarray:
    """Reuse MI scores when GridSearchCV refits the same fixed selector."""
    values = np.ascontiguousarray(X)
    labels = np.ascontiguousarray(y)
    digest = hashlib.sha256()
    digest.update(values.view(np.uint8))
    label_bytes = labels.astype(str).tobytes() if labels.dtype.kind in "OUS" else labels.view(np.uint8)
    digest.update(label_bytes)
    digest.update(str((values.shape, labels.shape, discrete_features, random_state)).encode())
    key = digest.digest()
    if key not in _MUTUAL_INFO_CACHE:
        _MUTUAL_INFO_CACHE[key] = mutual_info_classif(
            values,
            labels,
            discrete_features=discrete_features,
            random_state=random_state,
        )
    return _MUTUAL_INFO_CACHE[key].copy()


def parse_level(name: str, pattern: re.Pattern[str]) -> str:
    match = pattern.search(name)
    return match.group(1) if match else "desconocido"


@lru_cache(maxsize=1)
def tsfel_config() -> dict[str, dict]:
    configs = {level: tsfel.get_features_by_domain(level) for level in FEATURE_LEVELS}
    spectral = configs["spectral"].get("spectral", {})
    configs["spectral"]["spectral"] = {
        name: spec for name, spec in spectral.items() if not name.startswith("Wavelet")
    }
    return configs


def extract_capture(
    signal: np.ndarray,
    window_samples: int,
    windows_per_capture: int,
    fs_hz: float,
) -> dict[str, float]:
    signal = np.asarray(signal).reshape(-1)
    if not np.iscomplexobj(signal):
        raise ValueError("Se esperaba una captura compleja IQ.")
    if signal.size < window_samples:
        raise ValueError(
            f"Captura corta ({signal.size} < {window_samples} muestras)."
        )
    if not np.isfinite(signal.real).all() or not np.isfinite(signal.imag).all():
        raise ValueError("La captura contiene valores no finitos.")

    last_start = signal.size - window_samples
    starts = np.unique(
        np.linspace(0, last_start, windows_per_capture, dtype=int)
    )
    window_features = []
    for start in starts:
        segment = signal[start : start + window_samples]
        frame = pd.DataFrame(
            {
                "I": segment.real.astype(np.float64),
                "Q": segment.imag.astype(np.float64),
            }
        )
        domains = []
        for domain, config in tsfel_config().items():
            result = tsfel.time_series_features_extractor(
                config, frame, fs=fs_hz, verbose=0
            )
            result.columns = [f"{domain}__{column}" for column in result.columns]
            domains.append(result.iloc[0])
        window_features.append(pd.concat(domains))

    aggregated = pd.DataFrame(window_features).median(axis=0, skipna=True)
    return {
        str(name): float(value) if pd.notna(value) else np.nan
        for name, value in aggregated.items()
    }


def extract_dataset(
    window_samples: int,
    windows_per_capture: int,
    fs_hz: float,
    output_path: Path,
) -> pd.DataFrame:
    manifest = pd.read_csv(MANIFEST, dtype={DISTANCE_COL: str})
    required = {
        SOURCE_COL,
        DISTANCE_COL,
        "potencia_lanzamiento_dbm",
        "frecuencia_mhz",
        "tasa_csv_mbps",
        "npz",
    }
    missing_columns = required.difference(manifest.columns)
    if missing_columns:
        raise ValueError(f"Faltan columnas en {MANIFEST}: {sorted(missing_columns)}")

    rows: list[dict] = []
    for item in manifest.to_dict("records"):
        npz_path = DATA_ROOT / item["npz"]
        if not npz_path.is_file():
            raise FileNotFoundError(f"No se encontró la captura NPZ: {npz_path}")

        with np.load(npz_path, allow_pickle=False) as archive:
            keys = sorted(archive.files)
            for index, key in enumerate(keys, start=1):
                try:
                    features = extract_capture(
                        archive[key],
                        window_samples,
                        windows_per_capture,
                        fs_hz,
                    )
                except (ValueError, FloatingPointError) as exc:
                    warnings.warn(f"Se omite {npz_path.name}:{key}: {exc}")
                    continue

                rows.append(
                    {
                        SOURCE_COL: item[SOURCE_COL],
                        DISTANCE_COL: str(item[DISTANCE_COL]),
                        "potencia_lanzamiento_dbm": item[
                            "potencia_lanzamiento_dbm"
                        ],
                        "frecuencia_mhz": item["frecuencia_mhz"],
                        "tasa_csv_mbps": item["tasa_csv_mbps"],
                        "npz": item["npz"],
                        "captura": key,
                        GROUP_COL: f"{item['npz']}|{key}",
                        "osnr_clave": parse_level(key, OSNR_RE),
                        "snr_clave": parse_level(key, SNR_RE),
                        "fs_hz": fs_hz,
                        **features,
                    }
                )
                if index % 25 == 0:
                    print(
                        f"  {item[SOURCE_COL]} {item[DISTANCE_COL]} km: "
                        f"{index}/{len(keys)} capturas",
                        flush=True,
                    )

    if not rows:
        raise RuntimeError("No se extrajo ninguna captura del manifiesto.")

    frame = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    return frame


def feature_columns(frame: pd.DataFrame) -> list[str]:
    return [column for column in frame.columns if column not in META_COLS]


def write_feature_diagnostics(
    frame: pd.DataFrame,
    window_samples: int,
    fs_hz: float = DEFAULT_FS_HZ,
    windows_per_capture: int = 4,
) -> None:
    """Write exploratory correlation and normality diagnostics for each cache."""
    names = feature_columns(frame)
    values = frame[names].replace([np.inf, -np.inf], np.nan)
    correlation = values.corr(method="pearson")
    suffix = f"n{window_samples}_fs{int(fs_hz)}_wpc{windows_per_capture}"
    FEATURE_AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    correlation.to_csv(FEATURE_AUDIT_DIR / f"correlacion_matriz_{suffix}.csv")

    upper = np.triu(np.ones(correlation.shape, dtype=bool), k=1)
    absolute = correlation.abs().to_numpy()
    pair_rows = [
        {
            "feature_1": names[row],
            "feature_2": names[column],
            "pearson_r": float(correlation.iat[row, column]),
            "abs_pearson_r": float(absolute[row, column]),
        }
        for row, column in zip(*np.where(upper & (absolute >= 0.7)))
    ]
    pd.DataFrame(
        pair_rows,
        columns=["feature_1", "feature_2", "pearson_r", "abs_pearson_r"],
    ).to_csv(FEATURE_AUDIT_DIR / f"correlacion_pares_umbral_0p7_{suffix}.csv", index=False)

    normality_rows = []
    for name in names:
        sample = values[name].dropna().to_numpy(dtype=float)
        variable = sample.size > 0 and np.ptp(sample) > 0
        statistic, p_value = (
            shapiro(sample) if sample.size >= 3 and variable else (np.nan, np.nan)
        )
        normality_rows.append(
            {
                "feature": name,
                "n": int(sample.size),
                "media": float(np.mean(sample)) if sample.size else np.nan,
                "desviacion_estandar": float(np.std(sample, ddof=1)) if sample.size > 1 else np.nan,
                "asimetria": float(skew(sample, bias=False))
                if sample.size > 2 and variable
                else np.nan,
                "curtosis_exceso": float(kurtosis(sample, fisher=True, bias=False))
                if sample.size > 3 and variable
                else np.nan,
                "shapiro_w": float(statistic),
                "shapiro_p": float(p_value),
            }
        )
    pd.DataFrame(normality_rows).to_csv(
        FEATURE_AUDIT_DIR / f"normalidad_shapiro_{suffix}.csv", index=False
    )


def write_config_csv(path: Path, config: dict) -> None:
    """Write run parameters as a small, tabular CSV next to model outputs."""
    rows = []
    for name, value in config.items():
        if isinstance(value, (dict, list, tuple)):
            value = json.dumps(value, ensure_ascii=False, sort_keys=True)
        rows.append({"parametro": name, "valor": value})
    pd.DataFrame(rows).to_csv(path, index=False)


def _input_fingerprint() -> str:
    digest = hashlib.sha256(MANIFEST.read_bytes())
    manifest = pd.read_csv(MANIFEST)
    for relative_path in manifest["npz"]:
        path = DATA_ROOT / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"No se encontró la captura NPZ: {path}")
        stat = path.stat()
        digest.update(f"{relative_path}|{stat.st_size}|{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


def feature_cache_path(
    window_samples: int, fs_hz: float, windows_per_capture: int
) -> Path:
    return FEATURE_CACHE_DIR / (
        f"features_n{window_samples}_fs{int(fs_hz)}_"
        f"wpc{windows_per_capture}.csv"
    )


def _capture_ids_from_manifest() -> list[str]:
    manifest = pd.read_csv(MANIFEST)
    capture_ids = []
    for relative_path in manifest["npz"]:
        npz_path = DATA_ROOT / relative_path
        with np.load(npz_path, allow_pickle=False) as archive:
            capture_ids.extend(
                f"{relative_path}|{key}" for key in sorted(archive.files)
            )
    return capture_ids


@lru_cache(maxsize=1)
def capture_sample_counts() -> pd.DataFrame:
    """Return the real sample count for every IQ capture in the manifest."""
    manifest = pd.read_csv(MANIFEST, dtype={DISTANCE_COL: str})
    rows: list[dict] = []
    for item in manifest.to_dict("records"):
        npz_path = DATA_ROOT / item["npz"]
        if not npz_path.is_file():
            raise FileNotFoundError(f"No se encontró la captura NPZ: {npz_path}")
        with np.load(npz_path, allow_pickle=False) as archive:
            for key in sorted(archive.files):
                rows.append(
                    {
                        SOURCE_COL: item[SOURCE_COL],
                        DISTANCE_COL: str(item[DISTANCE_COL]),
                        "npz": item["npz"],
                        "captura": key,
                        "muestras": int(np.asarray(archive[key]).size),
                    }
                )
    if not rows:
        raise RuntimeError("El manifiesto no contiene capturas NPZ.")
    return pd.DataFrame(rows)


def minimum_capture_samples() -> int:
    """Smallest capture length; every requested window must fit this value."""
    return int(capture_sample_counts()["muestras"].min())


def _is_compatible_legacy_cache(
    cache: Path,
    window_samples: int,
    fs_hz: float,
    windows_per_capture: int,
) -> bool:
    metadata_path = cache.with_suffix(".meta.csv")
    if not metadata_path.is_file():
        return False
    try:
        metadata_frame = pd.read_csv(metadata_path)
        if len(metadata_frame) != 1:
            return False
        metadata = metadata_frame.iloc[0].to_dict()
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return False
    if not isinstance(metadata, dict):
        return False
    try:
        compatible_parameters = (
            str(metadata.get("extractor_version")) == str(EXTRACTOR_VERSION)
            and int(metadata.get("window_samples", -1)) == window_samples
            and int(metadata.get("windows_per_capture", -1))
            == windows_per_capture
            and float(metadata.get("fs_hz", -1)) == fs_hz
        )
    except (TypeError, ValueError):
        return False
    if not compatible_parameters:
        return False

    manifest = pd.read_csv(MANIFEST)
    input_paths = [DATA_ROOT / relative_path for relative_path in manifest["npz"]]
    if cache.stat().st_mtime_ns < max(path.stat().st_mtime_ns for path in input_paths):
        return False
    frame = pd.read_csv(cache, dtype={DISTANCE_COL: str})
    if frame.empty or not META_COLS.issubset(frame.columns) or not feature_columns(frame):
        return False
    return frame[GROUP_COL].astype(str).tolist() == _capture_ids_from_manifest()


def load_or_extract_features(
    window_samples: int,
    fs_hz: float = DEFAULT_FS_HZ,
    windows_per_capture: int = 4,
    force_extraction: bool = False,
) -> tuple[pd.DataFrame, Path]:
    if window_samples < 128 or windows_per_capture < 1 or fs_hz <= 0:
        raise ValueError("Ventana >=128, ventanas por captura >=1 y fs_hz > 0.")
    minimum_samples = minimum_capture_samples()
    if window_samples > minimum_samples:
        raise ValueError(
            f"La ventana solicitada ({window_samples}) excede la captura más "
            f"corta del manifiesto ({minimum_samples} muestras)."
        )

    FEATURE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = feature_cache_path(window_samples, fs_hz, windows_per_capture)
    expected = {
        "extractor_version": EXTRACTOR_VERSION,
        "tsfel_version": TSFEL_VERSION,
        "window_samples": window_samples,
        "windows_per_capture": windows_per_capture,
        "fs_hz": fs_hz,
        "input_fingerprint": _input_fingerprint(),
    }

    legacy_cache = False
    if not cache.is_file() and not force_extraction:
        legacy_pattern = (
            f"features_n{window_samples}_fs{int(fs_hz)}_"
            f"wpc{windows_per_capture}_*.csv"
        )
        for candidate in sorted(FEATURE_CACHE_DIR.glob(legacy_pattern)):
            if _is_compatible_legacy_cache(
                candidate, window_samples, fs_hz, windows_per_capture
            ):
                cache = candidate
                legacy_cache = True
                break

    metadata_path = cache.with_suffix(".meta.csv")
    if cache.is_file() and metadata_path.is_file() and not force_extraction:
        try:
            metadata_frame = pd.read_csv(metadata_path)
            metadata = (
                metadata_frame.iloc[0].to_dict()
                if len(metadata_frame) == 1
                else None
            )
        except (pd.errors.ParserError, pd.errors.EmptyDataError):
            metadata = None
        if metadata == expected:
            frame = pd.read_csv(cache, dtype={DISTANCE_COL: str})
            print(f"Reutilizo {cache} ({len(frame)} capturas)")
            return frame, cache
        if legacy_cache:
            pd.DataFrame([expected]).to_csv(metadata_path, index=False)
            frame = pd.read_csv(cache, dtype={DISTANCE_COL: str})
            print(f"Reutilizo y actualizo metadatos de {cache} ({len(frame)} capturas)")
            return frame, cache
        print(f"Cache obsoleto; vuelvo a extraer {cache.name}.")

    print(f"Extrayendo características para ventanas de {window_samples} muestras.")
    frame = extract_dataset(
        window_samples,
        windows_per_capture,
        fs_hz,
        output_path=cache,
    )
    pd.DataFrame([expected]).to_csv(metadata_path, index=False)
    return frame, cache


def make_models(
    seed: int = SEED,
    task: str = "distancia",
    percentile: int = 50,
    selector: str = "anova",
) -> dict[str, tuple[Pipeline, dict]]:
    if not 1 <= percentile <= 100:
        raise ValueError("percentile debe estar entre 1 y 100.")
    if task not in {"fuente", "distancia", "distancia_cross", "distancia_combinada"}:
        raise ValueError(f"Tarea de clasificación desconocida: {task}")
    if selector not in SELECTORS:
        raise ValueError(f"selector debe ser uno de {', '.join(SELECTORS)}.")

    score_functions = {
        "anova": f_classif,
        "chi2": chi2,
        "mutual_info": partial(
            _cached_mutual_info_classif, discrete_features=False, random_state=seed
        ),
    }

    if task == "distancia_cross":
        dt_depth = [3, 5, None]
        svm_c = [0.1, 1.0]
        xgb_depth, xgb_estimators = [2, 3], [100, 200]
        xgb_learning_rate = [0.05, 0.1]
        xgb_subsample = [0.7, 0.85]
        xgb_colsample = [0.7, 0.85]
        xgb_reg_lambda = [0.1, 1.0, 10.0]
    elif task == "fuente":
        dt_depth = [None, 5, 10, 20]
        svm_c = [0.1, 1.0, 10.0, 100.0]
        xgb_depth, xgb_estimators = [2, 4], [100, 200]
        xgb_learning_rate = [0.05, 0.1]
        xgb_subsample = [0.85]
        xgb_colsample = [0.85]
        xgb_reg_lambda = [1.0]
    else:
        dt_depth = [None, 5, 10]
        svm_c = [0.1, 1.0, 10.0]
        xgb_depth, xgb_estimators = [2, 4], [100, 200]
        xgb_learning_rate = [0.05, 0.1]
        xgb_subsample = [0.85]
        xgb_colsample = [0.85]
        xgb_reg_lambda = [1.0]

    select_grid = (
        {"select__threshold": list(CORRELATION_THRESHOLDS)}
        if selector == "correlation"
        else {"select__percentile": [percentile]}
    )

    def pipeline(model, scale: bool = False) -> Pipeline:
        steps = [
            ("imputer", SimpleImputer(strategy="median")),
            ("variance", VarianceThreshold(threshold=1e-12)),
        ]
        if selector == "correlation":
            steps.append(("select", CorrelationFilter()))
        elif selector == "chi2":
            # Chi² requires nonnegative values; scaling is fitted inside each CV fold.
            steps.append(("chi2_scale", MinMaxScaler()))
            steps.append(
                ("select", SelectPercentile(score_func=score_functions[selector], percentile=percentile))
            )
        else:
            steps.append(
                ("select", SelectPercentile(score_func=score_functions[selector], percentile=percentile))
            )
        if scale:
            steps.append(("scaler", StandardScaler()))
        steps.append(("model", model))
        return Pipeline(steps)

    return {
        "KNN": (
            pipeline(KNeighborsClassifier(), scale=True),
            {
                **select_grid,
                "model__n_neighbors": [3, 5, 9, 15, 25],
                "model__weights": ["uniform", "distance"],
                "model__p": [1, 2],
            },
        ),
        "DT": (
            pipeline(
                DecisionTreeClassifier(
                    class_weight="balanced", random_state=seed
                )
            ),
            {
                **select_grid,
                "model__criterion": ["gini", "entropy"],
                "model__max_depth": dt_depth,
                "model__min_samples_leaf": [1, 2, 5, 10],
            },
        ),
        "SVM": (
            pipeline(SVC(class_weight="balanced"), scale=True),
            {
                **select_grid,
                "model__C": svm_c,
                "model__kernel": ["rbf", "linear"],
                "model__gamma": ["scale", 0.01, 0.001],
            },
        ),
        "MLP": (
            pipeline(
                MLPClassifier(
                    max_iter=500,
                    early_stopping=True,
                    random_state=seed,
                ),
                scale=True,
            ),
            {
                **select_grid,
                "model__hidden_layer_sizes": [(32,), (64,), (128,)],
                "model__alpha": [1e-4, 1e-3, 1e-1],
                "model__learning_rate_init": [1e-3, 1e-2],
            },
        ),
        "XGBoost": (
            pipeline(XGBLabelClassifier(random_state=seed)),
            {
                **select_grid,
                "model__n_estimators": xgb_estimators,
                "model__max_depth": xgb_depth,
                "model__learning_rate": xgb_learning_rate,
                "model__subsample": xgb_subsample,
                "model__colsample_bytree": xgb_colsample,
                "model__reg_lambda": xgb_reg_lambda,
            },
        ),
    }


class XGBLabelClassifier(ClassifierMixin, BaseEstimator):
    """Adapter so XGBoost can train with string class labels."""

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 4,
        learning_rate: float = 0.05,
        subsample: float = 0.85,
        colsample_bytree: float = 0.85,
        reg_lambda: float = 1.0,
        random_state: int = SEED,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.random_state = random_state

    def fit(self, X, y):
        self.label_encoder_ = LabelEncoder().fit(y)
        encoded_y = self.label_encoder_.transform(y)
        objective = (
            "binary:logistic"
            if len(self.label_encoder_.classes_) == 2
            else "multi:softprob"
        )
        self.xgb_model_ = XGBClassifier(
            objective=objective,
            num_class=(
                len(self.label_encoder_.classes_)
                if objective == "multi:softprob"
                else None
            ),
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda,
            random_state=self.random_state,
            n_jobs=1,
            eval_metric=(
                "logloss" if objective == "binary:logistic" else "mlogloss"
            ),
            tree_method="hist",
            verbosity=0,
        )
        self.xgb_model_.fit(X, encoded_y)
        self.classes_ = self.label_encoder_.classes_
        return self

    def predict(self, X):
        encoded = self.xgb_model_.predict(X).astype(int)
        return self.label_encoder_.inverse_transform(encoded)

    def predict_proba(self, X):
        return self.xgb_model_.predict_proba(X)


def grouped_cv(
    y: np.ndarray, groups: np.ndarray, folds: int, seed: int = SEED
) -> list[tuple[np.ndarray, np.ndarray]]:
    if len(y) != len(groups):
        raise ValueError("y y groups deben tener la misma longitud.")
    group_counts = (
        pd.DataFrame({"y": y, "group": groups})
        .groupby("y")["group"]
        .nunique()
    )
    if group_counts.empty or int(group_counts.min()) < folds:
        raise ValueError(
            f"CV de {folds} folds requiere al menos {folds} grupos de captura "
            "distintos por clase."
        )
    splitter = StratifiedGroupKFold(
        n_splits=folds,
        shuffle=True,
        random_state=seed,
    )
    splits = list(splitter.split(np.zeros(len(y)), y, groups))
    classes = set(np.unique(y))
    for fold_number, (train_idx, test_idx) in enumerate(splits, start=1):
        if set(y[train_idx]) != classes or set(y[test_idx]) != classes:
            raise ValueError(
                f"El fold {fold_number} no contiene todas las clases en "
                "entrenamiento y validación; no se puede garantizar nested CV."
            )
    return splits


def scores(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
    }
