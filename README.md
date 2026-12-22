# Blind Fiber-Reach and Optical Source Classification in Radio-over-Fiber Links

Reproducible machine-learning and explainability codebase accompanying the manuscript *"Blind Fiber-Reach and Optical Source Classification in Radio-over-Fiber Links"*. The pipeline extracts statistical, temporal, and spectral features from raw complex in-phase/quadrature (I/Q) Radio-over-Fiber (RoF) captures and evaluates optical source identification and fiber-reach estimation under strict **capture-grouped 5×5 nested cross-validation**.

---

## Key Features

- **Leakage-free validation:** Outer and inner 5-fold `StratifiedGroupKFold` splits grouped by physical capture (`grupo_validacion`) ensure that no capture appears in both training and test folds. All imputers, variance filters, scalers, and feature selectors are fit strictly inside each training fold.
- **Multi-task evaluation:**
  1. **Optical source classification (`clasificacion_fuente`):** Binary classification of distributed feedback (`DFB`) vs. ultra-short pulse laser (`USPL`).
  2. **Multiclass fiber-reach estimation (`distancia_multiclase`):** Four-class classification across `0`, `2`, `20`, and `40 km`, supported in two controlled scenarios:
     - *Source-agnostic (combined):* both sources pooled together.
     - *Source-conditioned (known source):* separate models trained and evaluated for `DFB` and `USPL` (`--distance-source-mode per_source` or `both`).
  3. **One-vs-all fiber-reach (`distancia_one_vs_all`):** Four binary classifiers (`0`, `2`, `20`, `40 km` vs. rest).
- **Feature-selection ablation:** Evaluates four in-fold selectors across all tasks, windows, and models:
  - Pearson correlation filter (`correlation`, inner-CV threshold grid `0.5, 0.6, 0.7, 0.8, 0.9` with per-threshold `cv_results_` persistence),
  - ANOVA F-statistic (`anova`, top 50%),
  - Chi-squared (`chi2`, top 50% with in-fold `MinMaxScaler`),
  - Mutual information (`mutual_info`, top 50%, memoized per fold).
- **Classifier suite:** `KNN`, Decision Tree (`DT`), Support Vector Machine (`SVM`), Multi-Layer Perceptron (`MLP`), and `XGBoost` (`XGBLabelClassifier`), all evaluated with macro-averaged F1-score, accuracy, macro precision, and macro recall.
- **Dual explainability:** Computes SHAP (`PermutationExplainer` on `predict_proba`, or `decision_function` for `SVM`) and Permutation Feature Importance (5 repeats over the full outer test fold) on all five models, along with top-$k$ Jaccard agreement ($k \in \{5, 10, 20, 30, 50\}$) and separated consensus rankings for **source** vs. **distance** tasks.
- **Decoupled visualization:** Training scripts write only CSV artifacts; all report and manuscript vector PDF figures are generated directly from those CSVs without retraining.

---

## Dataset Summary

The active benchmark uses **551 complex64 I/Q captures** (each of length **327,680 samples**) recorded at **0 dBm** launch power and **650 MHz** RF carrier, indexed by `Base_de_datos/Dataset/manifest.csv`:

| Optical Source | 0 km | 2 km | 20 km | 40 km | Total |
|---|---:|---:|---:|---:|---:|
| `DFB` | 100 | 110 | 60 | 70 | **340** |
| `USPL` | 60 | 50 | 50 | 51 | **211** |
| **Total** | **160** | **160** | **110** | **121** | **551** |

*Note:* Raw I/Q `.npz` files (`Base_de_datos/`, ~15 GB) and generated artifacts (`results/`, `paper/`) are excluded from version control via `.gitignore`. See the Data Availability statement in the manuscript for repository access.

---

## Feature Extraction

Features are extracted independently on the real (`I`) and imaginary (`Q`) components using [TSFEL](https://github.com/fraunhoferportugal/tsfel) (`v0.3.0`) at sampling frequency `fs = 937,500 Hz`:

- **Window sweep:** `1024`, `4096`, `16384`, `65536`, `131072`, `262144`, and `327680` samples.
- **Aggregation:** Median across `4` equispaced windows per capture (1 window when `N = 327,680`).
- **Feature count:** **238 features per capture** across three domains (**62 statistical** + **28 temporal** + **148 spectral**; wavelet features excluded).
- **Caching & diagnostics:** Extracted feature matrices are cached in `results/ventanas/` with SHA-256 metadata fingerprinting (`.meta.csv`). Descriptive per-window diagnostics (Pearson correlation matrix, pairs with $|r| \ge 0.7$, Shapiro–Wilk normality, skewness, and kurtosis) are written to `results/auditoria_caracteristicas/`.

---

## Repository Structure

```text
.
├── ejecutar.sh                               # End-to-end reproducible runner (tests → backup → sweep → compare → figures)
├── requirements.txt                          # Python dependency bounds
├── src/
│   ├── entrenamiento/
│   │   ├── feature_pipeline.py               # Data loading, TSFEL extraction, cache, selectors, models, grouped CV
│   │   ├── barrida_tamanos_completa.py       # Main nested-CV window sweep & explainability driver
│   │   └── estimar_distancia_completa.py     # Auxiliary single-window distance script
│   ├── comparativas/
│   │   ├── comparar_selectores.py            # Selector aggregation, stability, overlap, separated source/distance XAI
│   │   └── recalcular_importancias_ventanas_optimas.py  # Post-hoc SHAP/Permutation completion without retuning
│   └── visualizacion/
│       ├── generar_figuras_articulo.py       # Compact, title-free English PDF figures for paper/figs/
│       ├── generar_figuras_reporte.py        # Global English summary figures (SVG/PNG)
│       └── graficar_acuerdo_shap_permutation.py  # Top-10 SHAP vs. Permutation agreement & window curves
├── tests/
│   ├── test_feature_pipeline.py              # Core pipeline & CorrelationFilter unit tests (6 tests)
│   └── test_changes.py                       # Known-source distance, threshold CV & separated XAI tests (6 tests)
└── docs/
    ├── ARCHITECTURE.md                       # Detailed system architecture and file contracts
    ├── CHANGES.md                            # Task log and manuscript alignment checklist
    └── RESUMEN_RESULTADOS_NESTED_CV.md       # Consolidated experimental report
```

---

## Environment & Installation

Tested with **Python 3.12.3** on Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**System dependency (optional, for figure export):** `rsvg-convert` (from `librsvg2-bin`) is required by `src/visualizacion/generar_figuras_articulo.py` to convert vector SVGs into PDF figures.

Core Python packages (`requirements.txt`): `numpy>=1.24`, `pandas>=1.5`, `scikit-learn>=1.1`, `scipy>=1.8`, `tsfel>=0.3.0`, `shap>=0.45`, `xgboost>=2.0`.

---

## Reproducing the Results

### Full End-to-End Pipeline (Recommended)

From the repository root, `ejecutar.sh` runs unit tests, archives any prior `results/nested_cv/` outputs to `results/backups/`, executes the complete 5×5 nested-CV sweep for all selectors and both distance scenarios (combined and per-source), aggregates selector comparisons and separated explainability rankings, and generates all manuscript PDF figures:

```bash
./ejecutar.sh
```

Useful flags:

```bash
# Resume an interrupted run without archiving existing checkpoints
./ejecutar.sh --resume

# Force TSFEL feature re-extraction (ignoring results/ventanas/ cache)
./ejecutar.sh --force-extraction

# Run a subset of window sizes
./ejecutar.sh --windows 1024,4096,16384
```

### Running Individual Stages

```bash
source .venv/bin/activate
export PYTHONPATH=src

# 1. Nested-CV sweep (default: --selector anova --distance-source-mode combined)
python src/entrenamiento/barrida_tamanos_completa.py \
    --selector all \
    --distance-source-mode both

# 2. Only source-conditioned multiclass distance (DFB and USPL separately)
python src/entrenamiento/barrida_tamanos_completa.py \
    --selector all \
    --tasks distancia_multiclase \
    --distance-source-mode per_source

# 3. Complete any missing SHAP/Permutation summaries without repeating GridSearchCV
python src/comparativas/recalcular_importancias_ventanas_optimas.py --selector all --all-windows

# 4. Aggregate selector metrics and separated source/distance explainability CSVs
python src/comparativas/comparar_selectores.py --skip-report
# (or only regenerate source vs. distance consensus & Jaccard tables)
python src/comparativas/comparar_selectores.py --only-explainability

# 5. Generate compact, title-free vector PDF figures for the manuscript (paper/figs/)
python src/visualizacion/generar_figuras_articulo.py
# (or only the correlation threshold performance curve)
python src/visualizacion/generar_figuras_articulo.py --only-correlation-threshold
```

---

## Verification & Unit Tests

Run the lightweight unit test suite (synthetic data, temporary directories, no access to raw `.npz` files required):

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests
```

All 12 tests cover `CorrelationFilter` integration, feature diagnostics, resume configuration checks, source-conditioned distance splitting, inner-CV correlation threshold persistence, and separated source vs. distance explainability exports.

---

## Output Artifacts

All structured results are written under `results/nested_cv/`:

- **Per-run directories** (`selector_<sel>/<task>/[clase_<km>_vs_resto/]n<N>_fs937500_wpc4/`):
  - `configuracion.csv`, `checkpoint.csv`
  - `metricas_outer_fold.csv`, `resumen_modelos.csv`, `predicciones_outer_fold.csv`
  - `features_seleccionadas_outer_fold.csv`, `features_seleccionadas_resumen.csv`
  - `shap_permutation_outer_fold.csv`, `shap_permutation_resumen.csv`
  - `jaccard_topk_outer_fold.csv`, `jaccard_topk_resumen.csv`
  - `correlacion_umbrales_cv_results.csv`, `correlacion_umbrales_resumen.csv` *(only for `selector_correlation`)*
- **Source-conditioned multiclass distance:** `selector_<sel>/distancia_multiclase_por_fuente/fuente_<DFB|USPL>/n<N>_fs937500_wpc4/`.
- **Global aggregated CSVs:**
  - `comparacion_selectores_desempeno.csv`, `comparacion_selectores_estabilidad.csv`, `comparacion_selectores_solapamiento.csv`, `comparacion_selectores_interseccion.csv`
  - `comparacion_correlacion_umbrales.csv`, `correlacion_umbrales_cv_results.csv`, `correlacion_umbrales_resumen.csv`
  - `ranking_consenso_importancias_modelos.csv` (legacy ANOVA consensus)
  - `ranking_consenso_fuente.csv`, `ranking_consenso_distancia.csv` (separated source vs. distance consensus)
  - `acuerdo_shap_permutation_fuente.csv`, `acuerdo_shap_permutation_distancia.csv`
- **Manuscript figures (`paper/figs/`):**
  - `fig_window_correlation_models.pdf`
  - `fig_window_correlation_tasks.pdf`
  - `fig_xai_shap_vs_permutation.pdf`
  - `fig_correlation_threshold_performance.pdf`

---

## Reproducibility Notes

- Random seed is fixed to `SEED = 2026` across outer splits, inner splits (`SEED + fold`), estimators, and SHAP/Permutation sampling.
- Execution runs deterministically with `n_jobs=1` at all levels.
- `run_task()` verifies `configuracion.csv` before resuming from `checkpoint.csv` to prevent mixing incompatible experimental configurations.

---

## Citation & License

- **Citation:** *[Insert BibTeX / DOI upon publication]*
- **Code archive (DOI):** *[Insert Zenodo / Code Ocean DOI]*
- **License:** *[Insert license, e.g., MIT or Apache-2.0]*
