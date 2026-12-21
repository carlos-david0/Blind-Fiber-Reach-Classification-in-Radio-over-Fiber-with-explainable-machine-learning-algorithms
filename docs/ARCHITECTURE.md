# Arquitectura del proyecto RoF — clasificación de fuente óptica y alcance de fibra

> Mapa del repositorio a fecha **2026-12-21** (commit `24879b5`, *First commit*).
> Describe **lo que existe hoy**: datos, módulos, contratos entre etapas,
> artefactos producidos, documentación y deudas técnicas detectadas. No
> propone cambios de código; las observaciones están en la §12.

---

## Índice

1. [Propósito y alcance](#1-propósito-y-alcance)
2. [Vista de alto nivel](#2-vista-de-alto-nivel)
3. [Árbol del repositorio](#3-árbol-del-repositorio)
4. [Capa de datos de entrada](#4-capa-de-datos-de-entrada)
5. [Código activo (`src/`)](#5-código-activo-src)
6. [Pipeline de aprendizaje automático](#6-pipeline-de-aprendizaje-automático)
7. [Contratos de archivos (entradas/salidas)](#7-contratos-de-archivos-entradassalidas)
8. [Flujo de ejecución y dependencias](#8-flujo-de-ejecución-y-dependencias)
9. [Documentación y artículo LaTeX](#9-documentación-y-artículo-latex)
10. [Material histórico (`Archive/`)](#10-material-histórico-archive)
11. [Entorno, dependencias y pruebas](#11-entorno-dependencias-y-pruebas)
12. [Hallazgos, inconsistencias y deuda técnica](#12-hallazgos-inconsistencias-y-deuda-técnica)
13. [Anexo A — Estructura objetivo propuesta previamente](#anexo-a--estructura-objetivo-propuesta-previamente)

---

## 1. Propósito y alcance

El proyecto evalúa si las **capturas IQ** de un enlace *Radio-over-Fiber* (RoF)
permiten inferir, sin información adicional:

| Tarea | Etiqueta | Clases |
|---|---|---|
| `clasificacion_fuente` | `fuente` | `DFB` vs `USPL` |
| `distancia_multiclase` | `distancia_km` | `0`, `2`, `20`, `40` km |
| `distancia_one_vs_all` | `distancia_km` binarizada | `<km>` vs `no_<km>` (4 problemas) |

Esto da **6 tareas** que se evalúan con:

- **7 tamaños de ventana**: 1 024 · 4 096 · 16 384 · 65 536 · 131 072 · 262 144 · 327 680 muestras.
- **4 selectores de características**: filtro de correlación de Pearson, ANOVA F, χ² e información mutua.
- **5 modelos**: KNN, DT, SVM, MLP y XGBoost.
- **Nested CV 5×5** agrupado por captura (`StratifiedGroupKFold`).
- **Explicabilidad** por fold externo: SHAP (`PermutationExplainer`) + *permutation importance* y acuerdo Jaccard top-k.

En total: 4 selectores × 6 tareas × 7 ventanas = **168 carpetas de ejecución**,
cada una con 5 folds × 5 modelos = 25 ajustes de `GridSearchCV`.

---

## 2. Vista de alto nivel

```mermaid
flowchart LR
    subgraph IN["Datos de entrada (Base_de_datos/, 15 GB)"]
        M["manifest.csv (8 NPZ)"]
        NPZ["NPZ IQ complejas (551 capturas x 327 680 muestras)"]
    end

    subgraph FE["Extracción (feature_pipeline.py)"]
        TS["TSFEL I/Q: estadístico, temporal, espectral"]
        CACHE["Caché CSV por ventana (Data/resultados/ventanas/)"]
        AUD["Auditoría: correlación, Shapiro-Wilk"]
    end

    subgraph ML["Modelado (models/barrida_tamanos_completa.py)"]
        NCV["Nested CV 5x5 x 6 tareas x 4 selectores x 5 modelos"]
        XAI["SHAP + Permutation + Jaccard"]
    end

    subgraph AGG["Agregación"]
        REC["recalcular_importancias_ventanas_optimas.py"]
        CMP["comparar_selectores.py"]
    end

    subgraph VIZ["Visualización (src/visualization/)"]
        F1["graficar_acuerdo_shap_permutation.py"]
        F2["generar_figuras_reporte.py"]
        F3["generar_figuras_articulo.py"]
    end

    subgraph DOC["Documentación"]
        RES["Docs/RESUMEN_RESULTADOS_NESTED_CV.md"]
        TEX["Docs/Articulo_Latex/ (Optica)"]
    end

    M --> TS
    NPZ --> TS
    TS --> CACHE
    CACHE --> AUD
    CACHE --> NCV
    NCV --> XAI
    NCV --> REC
    REC --> CMP
    XAI --> CMP
    CMP --> RES
    NCV --> F1
    CMP --> F2
    CMP --> F3
    F1 --> RES
    F2 --> RES
    F3 --> TEX
```

**Principio de diseño vigente:** *los modelos solo escriben CSV*; la
visualización lee esos CSV y genera SVG/PNG/PDF sin reentrenar.

---

## 3. Árbol del repositorio

```text
Proyecto Final/
├── README.md                     Guía de uso del flujo activo
├── ejecutar.sh                   Wrapper: activa .venv, PYTHONPATH=src, lanza la barrida
├── requirements.txt              numpy, pandas, scikit-learn, scipy, tsfel, shap, xgboost
├── .gitignore                    Ignora .venv/, Data/, Base_de_datos/, Archive/
├── .venv/                        Python 3.12.3 (no versionado)
│
├── src/                          ── CÓDIGO ACTIVO ──
│   ├── feature_pipeline.py       Núcleo: datos, TSFEL, caché, selectores, modelos, CV, métricas
│   ├── recalcular_importancias_ventanas_optimas.py   Completa SHAP/Permutation a posteriori
│   ├── comparar_selectores.py    Agrega métricas de los 4 selectores y reescribe el reporte MD
│   ├── importance/               (vacío)
│   ├── models/
│   │   ├── barrida_tamanos_completa.py   PUNTO DE ENTRADA PRINCIPAL (nested CV)
│   │   └── estimar_distancia_completa.py Script auxiliar de distancia (fuera del flujo principal)
│   └── visualization/
│       ├── graficar_acuerdo_shap_permutation.py  Figuras de acuerdo top-10 y barrido de ventanas
│       ├── generar_figuras_reporte.py            Figuras globales (EN) para el reporte
│       ├── generar_figuras_articulo.py           PDFs para el artículo LaTeX
│       └── graficar_resultados.py                Informe PDF heredado (ver §12)
│
├── tests/
│   └── test_feature_pipeline.py  6 pruebas unittest (filtro de correlación, diagnósticos, config)
│
├── Data/                         (no versionado)
│   ├── Dataset -> ../Base_de_datos/Dataset   Enlace simbólico
│   └── resultados/
│       ├── ventanas/             Caché TSFEL por ventana (+ .meta.csv)
│       ├── auditoria_caracteristicas/   Correlación y normalidad por ventana
│       ├── auditoria_tamanos_muestras.csv
│       ├── nested_cv/
│       │   ├── selector_{correlation,anova,chi2,mutual_info}/   RESULTADOS ACTIVOS
│       │   ├── clasificacion_fuente/ distancia_multiclase/ distancia_one_vs_all/   Heredados (fs=1,8 MHz)
│       │   ├── comparacion_*.csv, ranking_consenso_importancias_modelos.csv
│       │   └── figuras/          SVG + PNG
│       ├── estimacion_completa/  Salidas heredadas de estimar_distancia_completa.py (fs=1,8 MHz)
│       └── nested_cv_barrida_config.csv  Config heredada (fs=1,8 MHz)
│
├── Base_de_datos/Dataset/        (no versionado, 15 GB) Capturas originales organizadas
│
├── Docs/
│   ├── ARCHITECTURE.md           Este documento
│   ├── CHANGES.md                Cola de tareas (código y artículo)
│   ├── RESUMEN_RESULTADOS_NESTED_CV.md   Reporte de resultados (parcialmente autogenerado)
│   └── Articulo_Latex/           Manuscrito Optica (.tex, .bib, figs/, estilos)
│
└── Archive/                      (no versionado) Código y resultados históricos
```

---

## 4. Capa de datos de entrada

### 4.1 Ubicación y acceso

- Datos físicos en `Base_de_datos/Dataset/` (≈ 15 GB: `dfb/` 3,7 GB y `uspl/` 11 GB).
- El código accede vía `Data/Dataset` (enlace simbólico) y resuelve rutas como
  `DATA_ROOT / item["npz"]`, donde `npz` empieza por `Dataset/...`.
- Organización por `fuente/distancia/potencia/experimento`, p. ej.
  `dfb/20km/0dBm/DFB_dataset/…npz`. Carpetas `sin_distancia/` y `sin_potencia/`
  agrupan material sin esa etiqueta.

### 4.2 Manifiestos

| Archivo | Rol |
|---|---|
| `Dataset/manifest.csv` | **Único manifiesto leído por el código.** 8 filas (una por NPZ). Columnas: `fuente, distancia_km, potencia_lanzamiento_dbm, frecuencia_mhz, tasa_csv_mbps, npz, capturas_en_npz, csv_resultados, registros_csv_asociados, diferencia_registros_menos_capturas`. |
| `Dataset/manifest_organizacion.csv` | Trazabilidad de la reorganización desde la descarga de Drive (`origen → destino`, categoría, distancia, potencia, experimento, bytes). No usado por el código. |

### 4.3 Conjunto activo (todas a 0 dBm, 650 MHz)

| Fuente | 0 km | 2 km | 20 km | 40 km | Total |
|---|---:|---:|---:|---:|---:|
| DFB | 100 | 110 | 60 | 70 | **340** |
| USPL | 60 | 50 | 50 | 51 | **211** |
| **Total** | 160 | 160 | 110 | 121 | **551** |

- Cada clave dentro de un NPZ es una captura `complex64` de **327 680 muestras**.
- El identificador de grupo para CV es `"<ruta_npz>|<clave>"` (`grupo_validacion`).
- De la clave se extraen, si existen, `osnr_clave` y `snr_clave` (regex `osnr…db` / `snr…db`).

### 4.4 Material no usado por el flujo activo

En `Base_de_datos/Dataset/` hay además: NPZ de otras configuraciones
(`sin_potencia`, `rof_dfb_dh_snr_*`, `rof_uspl_NLNA_*`, `rof_dfb_18dB_snr`),
CSV de resultados BER/SNR, espectros (`espectros/Toma_datos_*.csv`), gráficas
BER, un `README IMPORTANTE.txt` (equivalencia OSNR ↔ tono auxiliar) y una
carpeta `metodologia/` con scripts/notebook de una tarea previa (datos
sintéticos QPSK). Ninguno es referenciado por `src/`.

---

## 5. Código activo (`src/`)

### 5.1 Grafo de dependencias entre módulos

```mermaid
flowchart TD
    FP["feature_pipeline.py"]
    BAR["models/barrida_tamanos_completa.py"]
    EST["models/estimar_distancia_completa.py"]
    REC["recalcular_importancias_ventanas_optimas.py"]
    CMP["comparar_selectores.py"]
    TST["tests/test_feature_pipeline.py"]
    V1["visualization/graficar_acuerdo_shap_permutation.py"]
    V2["visualization/generar_figuras_reporte.py"]
    V3["visualization/generar_figuras_articulo.py"]
    V4["visualization/graficar_resultados.py"]

    BAR --> FP
    EST --> FP
    REC --> FP
    REC -->|"model_feature_importance, TOP_K_VALUES"| BAR
    CMP --> FP
    TST --> FP
    TST -->|"verify_or_write_config"| BAR
    V1 -.->|"solo lee CSV"| CSV[("Data/resultados/nested_cv")]
    V2 -.-> CSV
    V3 -.-> CSV
    V4 -.->|"CSV heredados inexistentes"| OLD[("Data/resultados/*.csv")]
```

Los scripts de visualización **no importan** código del proyecto; solo
`pandas`/`numpy` y generan SVG a mano, convirtiendo con `rsvg-convert`.

### 5.2 `feature_pipeline.py` — núcleo compartido

**Constantes de configuración**

| Constante | Valor |
|---|---|
| `PROJECT_ROOT`, `DATA_ROOT`, `MANIFEST` | raíz, `Data/`, `Data/Dataset/manifest.csv` |
| `RESULTS_ROOT`, `FEATURE_CACHE_DIR`, `FEATURE_AUDIT_DIR` | `Data/resultados/`, `…/ventanas/`, `…/auditoria_caracteristicas/` |
| `SEED` | `2026` |
| `DEFAULT_FS_HZ` | `937 500.0` Hz |
| `CORRELATION_THRESHOLDS` | `(0.5, 0.6, 0.7, 0.8, 0.9)` |
| `SELECTORS` | `("correlation", "anova", "chi2", "mutual_info")` |
| `META_COLS` | 11 columnas de metadatos excluidas de las features |
| `EXTRACTOR_VERSION` / `TSFEL_VERSION` | `1` / versión instalada (`0.3.0`) |

**Componentes**

| Símbolo | Tipo | Responsabilidad |
|---|---|---|
| `CorrelationFilter` | Transformer sklearn | Recorre columnas en orden y descarta la posterior de cada par con \|r\| ≥ umbral. Expone `support_`, `scores_` (−correlación media) y `get_support()`. |
| `_cached_mutual_info_classif` | función | Memoiza MI por hash SHA-256 de (X, y, parámetros) para evitar recálculos en `GridSearchCV`. |
| `tsfel_config()` | función (`lru_cache`) | Dominios TSFEL estadístico, temporal y espectral, **excluyendo `Wavelet*`**. |
| `extract_capture()` | función | Valida señal compleja finita, toma `windows_per_capture` ventanas equiespaciadas, extrae TSFEL en I y Q y **agrega por mediana**. |
| `extract_dataset()` | función | Itera manifiesto → NPZ → claves; arma filas con metadatos + features; escribe CSV. |
| `feature_columns()` | función | Columnas que no están en `META_COLS`. |
| `write_feature_diagnostics()` | función | Matriz de Pearson, pares \|r\| ≥ 0,7, Shapiro-Wilk, asimetría y curtosis por feature. |
| `write_config_csv()` | función | Serializa un `dict` como CSV `parametro,valor`. |
| `_input_fingerprint()` | función | SHA-256 del manifiesto + tamaño/mtime de cada NPZ. |
| `feature_cache_path()` | función | `features_n{N}_fs{fs}_wpc{w}.csv`. |
| `capture_sample_counts()` / `minimum_capture_samples()` | función | Inventario de longitudes reales; límite superior de ventana. |
| `_is_compatible_legacy_cache()` | función | Acepta cachés antiguos con sufijo si parámetros, mtime y orden de capturas coinciden. |
| `load_or_extract_features()` | función | **Punto de acceso a features**: reutiliza caché si `.meta.csv` coincide exactamente; si no, reextrae. |
| `make_models()` | fábrica | Devuelve `{nombre: (Pipeline, param_grid)}` para los 5 modelos según `task` y `selector` (§6). |
| `XGBLabelClassifier` | Classifier sklearn | Adaptador de XGBoost para etiquetas string (`LabelEncoder`), objetivo binario/multiclase automático, `tree_method="hist"`, `n_jobs=1`. |
| `grouped_cv()` | función | `StratifiedGroupKFold(shuffle=True)`; valida ≥ `folds` grupos por clase y que cada fold contenga todas las clases. |
| `scores()` | función | `accuracy`, `precision_macro`, `recall_macro`, `f1_macro`. |

### 5.3 `models/barrida_tamanos_completa.py` — punto de entrada principal

**CLI**

| Argumento | Defecto | Descripción |
|---|---|---|
| `--windows` | `1024,…,327680` | Lista separada por comas (≥ 128, ≤ captura mínima). |
| `--windows-per-capture` | `4` | Ventanas agregadas por captura. |
| `--fs` | `937500` | Frecuencia de muestreo para TSFEL. |
| `--seed` | `2026` | Semilla base. |
| `--selector` | `anova` | `all` o uno de los 4 selectores. |
| `--skip-explainability` | off | Omite SHAP/Permutation. |
| `--force-extraction` | off | Ignora la caché. |

**Algoritmo**

```text
para cada ventana N:
    frame ← load_or_extract_features(N)            # caché o TSFEL
    write_feature_diagnostics(frame)                # auditoría
    para cada selector:
        run_task(fuente)
        run_task(distancia_multiclase)
        para km en {0, 2, 20, 40}: run_task(one_vs_all, km)
escribe selector_<s>/barrida_config.csv
```

**`run_task()`**: crea la carpeta de salida, verifica/escribe
`configuracion.csv` (aborta si difiere, salvo habilitar explicabilidad), lee
`checkpoint.csv` para **reanudar** pares `(fold, modelo)`, ejecuta la nested
CV, guarda filas incrementalmente y al final genera los resúmenes.

**`model_feature_importance()`** (reutilizada por `recalcular_…`):

- SHAP `PermutationExplainer` sobre `predict_proba` (o `decision_function` si no existe), con **10 filas de fondo** (train) y **10 filas explicadas** (test), `max_evals = 2·p + 1`.
- `permutation_importance` con `scoring="f1_macro"`, `n_repeats=5`, sobre **todo** el fold externo.
- Jaccard entre top-k de SHAP y de Permutation para `k ∈ {5, 10, 20, 30, 50}`.
- Las importancias se calculan sobre **las 238 features de entrada** (el pipeline completo es la función explicada).

### 5.4 `recalcular_importancias_ventanas_optimas.py`

- Completa SHAP/Permutation **sin repetir la búsqueda**: lee `best_params` de `metricas_outer_fold.csv`, reconstruye el pipeline con `make_models`, lo reajusta en el mismo split y llama a `model_feature_importance`.
- Por defecto procesa solo la **ventana de mejor F1** por (selector, tarea, modelo); con `--all-windows`, las 7.
- Omite pares que ya tienen 5 folds de explicabilidad. Reescribe por modelo `shap_permutation_*` y `jaccard_topk_*`.
- Constantes fijas: `FS_HZ = 937500`, `wpc4`, `WINDOWS`, `TASKS`, `MODELS`.

### 5.5 `comparar_selectores.py`

Valida que existan las 168 carpetas con exactamente 5 folds × 5 modelos y produce en `Data/resultados/nested_cv/`:

| Archivo | Contenido |
|---|---|
| `comparacion_selectores_desempeno.csv` | Media/DE de F1, accuracy, precision, recall por selector × tarea × ventana × modelo. **Insumo de todas las figuras globales.** |
| `comparacion_correlacion_umbrales.csv` | Frecuencia con que la CV interna eligió cada umbral de correlación. |
| `comparacion_selectores_features_outer_fold.csv` | Unión de todas las features seleccionadas (≈ 29 MB). |
| `comparacion_selectores_estabilidad.csv` | % de folds en que cada feature fue seleccionada. |
| `comparacion_selectores_solapamiento[_outer_fold].csv` | Jaccard por pares de selectores. |
| `comparacion_selectores_interseccion[_outer_fold].csv` | Features comunes a los 4 selectores. |
| `ranking_consenso_importancias_modelos.csv` | Suma/media de rangos SHAP y Permutation entre modelos (solo **ANOVA**, ventana óptima por modelo). |

Además **reescribe** `Docs/RESUMEN_RESULTADOS_NESTED_CV.md` entre los
encabezados `## 5. Desempeño…` y `## 7. Lectura general y archivos fuente`
(ver §12, H-1).

### 5.6 `models/estimar_distancia_completa.py`

Nested CV de **distancia multiclase** para una sola ventana (`--window 4096`
por defecto) usando el selector por defecto (ANOVA) y sin explicabilidad.
Escribe en `Data/resultados/estimacion_completa/n{N}_fs{fs}_wpc{w}/`
(`estimacion_metricas_por_fold.csv`, `estimacion_predicciones.csv`,
`estimacion_resumen.csv`, `estimacion_config.csv`). No forma parte de
`ejecutar.sh` ni del README; las salidas existentes son de `fs = 1,8 MHz`.

### 5.7 `visualization/`

| Script | Lee | Escribe | Notas |
|---|---|---|---|
| `graficar_acuerdo_shap_permutation.py` | `selector_*/…/resumen_modelos.csv`, `shap_permutation_resumen.csv`, `jaccard_topk_resumen.csv` | `figuras/acuerdo_top10_{mejores_por_tarea, clasificacion_fuente, distancia_multiclase, ova_{0,2,20,40}km}.svg/.png` (ANOVA), `desempeno_nested_cv_ventanas[_<sel>].svg/.png`, `desempeno_xgboost_tareas_por_ventana[_<sel>].svg/.png` | ANOVA sin sufijo. Texto en español. |
| `generar_figuras_reporte.py` | `comparacion_selectores_desempeno.csv` + `shap_permutation_resumen.csv` | `figuras/xgboost_window_vs_f1_by_task.svg/.png` (información mutua), `figuras/global_shap_vs_permutation.svg/.png` (4 selectores × 6 tareas × 5 modelos) | Inglés, nombres físicos de features. |
| `generar_figuras_articulo.py` | `comparacion_selectores_desempeno.csv` + `shap_permutation_resumen.csv` | `Docs/Articulo_Latex/figs/fig_window_correlation_models.pdf`, `fig_window_correlation_tasks.pdf`, `fig_xai_shap_vs_permutation.pdf` | SVG temporales en `/tmp`. Requiere `rsvg-convert`. |
| `graficar_resultados.py` | `Data/resultados/{features, clasificacion_fuente_*, transferencia_*, ranking_invariancia_descriptivo, importancia_xgboost_*, jaccard_*}.csv`, `ventanas/resultados_ventanas_resumen.csv` | `Data/resultados/Informe_graficas_Proyecto9.pdf`, `graficas_individuales/`, `TEX/figures/` | **Heredado**: sus entradas solo existen en `Archive/resultados_anteriores/Old/`. |

---

## 6. Pipeline de aprendizaje automático

### 6.1 Extracción de características

```mermaid
flowchart LR
    C["Captura IQ complex64 (327 680)"] --> W["k ventanas de N muestras equiespaciadas (k = 4)"]
    W --> IQ["Canales I y Q (float64)"]
    IQ --> T["TSFEL: 62 estadísticas, 28 temporales, 148 espectrales (sin Wavelet)"]
    T --> MED["Mediana entre ventanas"]
    MED --> ROW["1 fila por captura: 11 metadatos + 238 features"]
```

Con `N = 327 680` solo cabe 1 ventana (`np.unique` elimina inicios repetidos).

### 6.2 Pipeline sklearn por modelo (ajustado dentro de cada fold)

```mermaid
flowchart LR
    A["SimpleImputer (mediana)"] --> B["VarianceThreshold (1e-12)"]
    B --> S{"selector"}
    S -->|correlation| C1["CorrelationFilter (umbral en grid)"]
    S -->|anova| C2["SelectPercentile f_classif (50 %)"]
    S -->|chi2| C3["MinMaxScaler + SelectPercentile chi2 (50 %)"]
    S -->|mutual_info| C4["SelectPercentile MI cacheada (50 %)"]
    C1 --> SC{"¿KNN/SVM/MLP?"}
    C2 --> SC
    C3 --> SC
    C4 --> SC
    SC -->|sí| D["StandardScaler"] --> M["Modelo"]
    SC -->|no: DT, XGBoost| M
```

Los nombres de paso (`imputer`, `variance`, `select`, `scaler`, `model`) son
parte del contrato: `run_task` usa `named_steps["variance"]` y
`named_steps["select"]` para recuperar las features seleccionadas.

### 6.3 Espacios de búsqueda (`make_models`)

`task` acepta `fuente`, `distancia`, `distancia_combinada` y
`distancia_cross`; la barrida usa **`fuente`** para la tarea de fuente y
**`distancia_combinada`** para las cinco de distancia.

| Modelo | Hiperparámetros (fuente / distancia) |
|---|---|
| KNN | `n_neighbors ∈ {3,5,9,15,25}`, `weights ∈ {uniform, distance}`, `p ∈ {1,2}` |
| DT (`class_weight=balanced`) | `criterion ∈ {gini, entropy}`, `max_depth` = `{None,5,10,20}` / `{None,5,10}`, `min_samples_leaf ∈ {1,2,5,10}` |
| SVM (`class_weight=balanced`) | `C` = `{0.1,1,10,100}` / `{0.1,1,10}`, `kernel ∈ {rbf, linear}`, `gamma ∈ {scale, 0.01, 0.001}` |
| MLP (`early_stopping`, 500 it.) | `hidden_layer_sizes ∈ {(32,),(64,),(128,)}`, `alpha ∈ {1e-4,1e-3,1e-1}`, `learning_rate_init ∈ {1e-3,1e-2}` |
| XGBoost | `n_estimators ∈ {100,200}`, `max_depth ∈ {2,4}`, `learning_rate ∈ {0.05,0.1}`, `subsample=0.85`, `colsample_bytree=0.85`, `reg_lambda=1` (8 candidatos) |

Con `selector="correlation"` se añade `select__threshold ∈ {0.5,…,0.9}` al
grid; para los demás `select__percentile = [50]` (fijo).

### 6.4 Validación

```mermaid
flowchart TD
    D["551 capturas"] --> O["StratifiedGroupKFold externo (5, seed=2026)"]
    O --> TR["Train externo"]
    O --> TE["Test externo"]
    TR --> I["StratifiedGroupKFold interno (5, seed=2026+fold)"]
    I --> G["GridSearchCV (f1_macro, refit)"]
    G --> BE["best_estimator_"]
    BE --> P["Predicción + métricas en test externo"]
    BE --> X["SHAP (10 fondo / 10 test) + Permutation (test completo)"]
    TE --> P
    TE --> X
```

- Grupos = captura; ninguna captura aparece en train y test a la vez.
- Todos los modelos y selectores comparten los **mismos folds externos** para una tarea dada.
- `n_jobs=1` en todos los niveles (ejecución secuencial y determinista).

---

## 7. Contratos de archivos (entradas/salidas)

### 7.1 Caché de características — `Data/resultados/ventanas/`

| Archivo | Esquema |
|---|---|
| `features_n{N}_fs{fs}_wpc{w}.csv` | 1 fila por captura (551). Metadatos: `fuente, distancia_km, potencia_lanzamiento_dbm, frecuencia_mhz, tasa_csv_mbps, npz, captura, grupo_validacion, osnr_clave, snr_clave, fs_hz`. Features: `{statistical|temporal|spectral}__{I|Q}_<nombre TSFEL>` (238). |
| `….meta.csv` | `extractor_version, tsfel_version, window_samples, windows_per_capture, fs_hz, input_fingerprint`. La caché solo se reutiliza si coincide **exactamente**. |

Existen cachés para `fs = 937 500` (activos) y `fs = 1 800 000` (heredados).

### 7.2 Auditoría — `Data/resultados/`

| Archivo | Contenido |
|---|---|
| `auditoria_tamanos_muestras.csv` | `fuente, distancia_km, npz, captura, muestras` (551 filas). |
| `auditoria_caracteristicas/correlacion_matriz_<sufijo>.csv` | Matriz de Pearson 238×238. |
| `auditoria_caracteristicas/correlacion_pares_umbral_0p7_<sufijo>.csv` | `feature_1, feature_2, pearson_r, abs_pearson_r`. |
| `auditoria_caracteristicas/normalidad_shapiro_<sufijo>.csv` | `feature, n, media, desviacion_estandar, asimetria, curtosis_exceso, shapiro_w, shapiro_p`. |

### 7.3 Resultados por ejecución

Ruta: `Data/resultados/nested_cv/selector_<sel>/<tarea>/[clase_<km>_vs_resto/]n{N}_fs{fs}_wpc{w}/`

| Archivo | Granularidad | Columnas clave |
|---|---|---|
| `configuracion.csv` | ejecución | `parametro, valor` (selector, ventana, folds, SHAP, caché…) |
| `checkpoint.csv` | fold × modelo | `fold, modelo` (reanudación) |
| `metricas_outer_fold.csv` | fold × modelo | `tarea, clase_objetivo_ova, window_samples, fold, modelo, best_params (JSON), accuracy, precision_macro, recall_macro, f1_macro` |
| `predicciones_outer_fold.csv` | captura × modelo | `…, grupo_validacion, fuente, distancia_real, etiqueta_real, etiqueta_predicha` |
| `features_seleccionadas_outer_fold.csv` | fold × modelo × feature | `…, feature, selection_score, rank_within_fold` |
| `features_seleccionadas_resumen.csv` | modelo × feature | `folds_selected, selection_score_mean, rank_mean` |
| `shap_permutation_outer_fold.csv` | fold × modelo × feature | `…, shap_mean_abs, permutation_f1_drop, shap_rows_explained, shap_background_rows, shap_method, shap_output` |
| `shap_permutation_resumen.csv` | modelo × feature | `shap_mean_abs_mean/std, permutation_f1_drop_mean/std, folds` |
| `jaccard_topk_outer_fold.csv` | fold × modelo × k | `k, features_shared, union_features, jaccard` |
| `jaccard_topk_resumen.csv` | modelo × k | `jaccard_mean/std, overlap_mean, union_features_mean` |
| `resumen_modelos.csv` | modelo | `accuracy_mean/std, precision_macro_mean, recall_macro_mean, f1_macro_mean/std` |

Además, `selector_<sel>/barrida_config.csv` resume la barrida completa.

### 7.4 Agregados y figuras

- `Data/resultados/nested_cv/comparacion_*.csv`, `ranking_consenso_importancias_modelos.csv` (§5.5).
- `Data/resultados/nested_cv/figuras/*.svg|*.png` (§5.7).
- `Docs/Articulo_Latex/figs/fig_*.pdf` (§5.7).

---

## 8. Flujo de ejecución y dependencias

### 8.1 Secuencia documentada (README)

```bash
source .venv/bin/activate
./ejecutar.sh --selector all                                              # 1. barrida
python src/recalcular_importancias_ventanas_optimas.py --selector all --all-windows   # 2. XAI faltante
python src/comparar_selectores.py                                         # 3. agregados + reporte MD
python src/visualization/graficar_acuerdo_shap_permutation.py             # 4. figuras
```

No documentados en el README pero parte del flujo de figuras:

```bash
python src/visualization/generar_figuras_reporte.py    # requiere paso 3
python src/visualization/generar_figuras_articulo.py   # requiere paso 3
```

### 8.2 Dependencias entre pasos

```mermaid
flowchart TD
    S1["1. ejecutar.sh / barrida_tamanos_completa.py"] --> S2["2. recalcular_importancias_ventanas_optimas.py"]
    S1 --> S4["4. graficar_acuerdo_shap_permutation.py"]
    S2 --> S3["3. comparar_selectores.py"]
    S1 --> S3
    S3 --> S5["generar_figuras_reporte.py"]
    S3 --> S6["generar_figuras_articulo.py"]
    S3 --> R["RESUMEN_RESULTADOS_NESTED_CV.md (secciones 5-6)"]
    S4 --> R
    S5 --> R
    S6 --> T["Optica-template.tex"]
```

### 8.3 Propiedades operativas

- **Idempotencia/reanudación:** por `checkpoint.csv` (barrida) y por verificación de 5 folds (recalcular).
- **Protección de configuración:** si `configuracion.csv` difiere, la barrida aborta y pide archivar la carpeta.
- **Caché de features:** invalidada por cambio de manifiesto, NPZ (tamaño/mtime), versión de TSFEL o del extractor.
- **Costo:** dominado por TSFEL en ventanas grandes y por SHAP (`2·238+1` evaluaciones × 10 filas por fold/modelo).

---

## 9. Documentación y artículo LaTeX

| Archivo | Rol |
|---|---|
| `README.md` | Uso del flujo activo y organización de resultados. |
| `Docs/CHANGES.md` | Cola de tareas: advertencias de redacción, pendientes de código (distancia con/sin fuente conocida, desempeño por umbral, separar interpretabilidad fuente vs. distancia) y pendientes del artículo. |
| `Docs/RESUMEN_RESULTADOS_NESTED_CV.md` | Reporte: datos (§1), extracción (§2), preprocesamiento y ablación de selectores (§3), nested CV y XAI (§4), ventanas y mejores modelos (§5, incluye matriz completa selector × ventana × modelo), importancias (§6), archivos fuente (§7). Parcialmente generado por `comparar_selectores.py`. |
| `Docs/Articulo_Latex/Optica-template.tex` | Manuscrito *“Blind Fiber-Reach and Optical Source Classification…”* (plantilla Optica): Introducción · Setup y dataset · Metodología (índices de separabilidad, partición, extracción, selección, clasificación, protocolo multi-ventana/XAI) · Resultados · Discusión · Conclusiones · Apéndice de calibración. |
| `Docs/Articulo_Latex/sample.bib` | Bibliografía (25 entradas en el `.bbl`). |
| `Docs/Articulo_Latex/figs/` | Figuras; las incluidas en el `.tex` son `RoF_setup.pdf`, constelaciones `*km.jpg`/`uspl_*km.jpg`, `mapa.png`, `bitmap.png`, los 3 `fig_*.pdf` generados y 2 `calibration_plot_*_rf.pdf`. El resto (ROC, radar, SVG duplicados) no se referencia. |
| `optica-article.cls`, `opticajnl*.bst`, `jabbrv*`, `styles/` | Estilo de la revista. |
| `Optica-template.{aux,bbl,blg,log,pdf}` | Artefactos de compilación. |
| `USPL_DFB_and_RoF_Journal/` | Carpeta vacía. |

---

## 10. Material histórico (`Archive/`)

Excluido de git. Conserva etapas anteriores del proyecto:

| Carpeta | Contenido | Tamaño |
|---|---|---|
| `analisis_anterior/` | Scripts retirados: `estimar_distancia_por_fuente.py`, `evaluar_tamanos_ventana.py`, `transferencia_cruzada_distancia.py`, generadores de figuras antiguos. | 68 KB |
| `Proyecto_Paralelo/` | Reimplementación independiente (`src/rof_repro/`, `scripts/01…05_*.py`, `config/experimento.json`): segmentos de 50 000 muestras, `fs = 650 MHz`, modelos por fuente con 20 % de prueba. Origen de las cifras históricas (156 features, 73 seleccionadas). | 38 MB |
| `resultados_anteriores/` | Resultados a `fs = 1,8 MHz`: estimación individual/completa, transferencia DFB↔USPL, explicabilidad, ventanas, `Old/` (insumos de `graficar_resultados.py`), `Resultados_Carlos/` (importancias RF/SVM/XGB por fuente) y reportes MD. | 59 MB |
| `resultados_parciales_{xgboost, shap_xgb, model_shap}/` | Corridas parciales previas de nested CV. | < 1 MB |

---

## 11. Entorno, dependencias y pruebas

- **Python:** 3.12.3 en `.venv/`.
- **Paquetes instalados relevantes:** numpy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, scipy 1.18.1, tsfel 0.3.0, shap 0.54.1, xgboost 3.4.1 (+ statsmodels, pywavelets, tqdm, joblib).
- **`requirements.txt`:** solo cotas mínimas, sin versiones fijadas.
- **Herramientas del sistema:** `rsvg-convert` (todas las figuras) y `pdfunite` (solo `graficar_resultados.py`); ambas presentes en `/usr/bin`.
- **Importación:** los scripts insertan `src/` en `sys.path`; `ejecutar.sh` exporta `PYTHONPATH=src`.
- **Pruebas:** `tests/test_feature_pipeline.py` (unittest, 6 casos; pasan):
  ```bash
  PYTHONPATH=src .venv/bin/python -m unittest discover -s tests
  ```
  Cubren `CorrelationFilter`, su integración en `make_models`/`GridSearchCV`, `write_feature_diagnostics` y `verify_or_write_config`. No cubren extracción TSFEL, `grouped_cv`, `load_or_extract_features`, XAI ni agregación.

---

## 12. Hallazgos, inconsistencias y deuda técnica

> Solo diagnóstico; no se ha modificado código.

### Riesgos funcionales

| ID | Hallazgo | Impacto |
|---|---|---|
| H-1 | `comparar_selectores.py` busca el encabezado `## 7. Lectura general y archivos fuente`, pero el reporte actual usa `## 7. Archivos fuente`. Tampoco existen los marcadores `<!-- SELECTOR_COMPARISON_* -->`. | La próxima ejecución lanzará `ValueError` en `report.index(...)` **después** de escribir los CSV; además sobrescribiría las §5–6 editadas a mano. |
| H-2 | `graficar_resultados.py` lee CSV que ya no están en `Data/resultados/` (solo en `Archive/resultados_anteriores/Old/`) y escribe en `TEX/figures/` (inexistente). | Script huérfano dentro de `src/`. |
| H-3 | `recalcular_…`, `comparar_selectores.py` y los 3 scripts de figuras fijan `fs = 937500` y `wpc4`. | Una barrida con otro `--fs` o `--windows-per-capture` no será leída por las etapas posteriores. |
| H-4 | `generar_figuras_articulo.py` llama a `rsvg-convert` sin verificar su existencia y usa `/tmp` para SVG intermedios. | Fallo poco descriptivo en otro entorno. |

### Duplicación y acoplamiento

- `WINDOWS`, `TASKS`, `MODELS`, `FS_HZ` y `task_dir()/output_dir()/folder()` se redefinen en 6 scripts; solo `SELECTORS` y `CORRELATION_THRESHOLDS` provienen de `feature_pipeline`.
- `recalcular_…` importa una función “privada” de un script de `models/` (`model_feature_importance`), acoplando dos puntos de entrada.
- `feature_pipeline.py` concentra responsabilidades distintas (I/O, extracción, caché, auditoría, modelos, CV, métricas).

### Restos y artefactos heredados en `Data/resultados/`

- `nested_cv/{clasificacion_fuente, distancia_multiclase, distancia_one_vs_all}/` y `estimacion_completa/` con `fs = 1 800 000` (estructura previa a `selector_*`).
- 5 carpetas `n1024_fs1800000_wpc4` dentro de `selector_chi2/` y `selector_mutual_info/` (173 carpetas en `selector_*` vs. 168 esperadas).
- `nested_cv_barrida_config.csv` (fs 1,8 MHz) y cachés `features_*_fs1800000_*`.
- `comparacion_selectores_interseccion_tres[_outer_fold].csv` no los genera el código actual.

### Código sin uso o incompleto

- `src/importance/` vacío.
- `make_models(task="distancia_cross"|"distancia")` no se usa en el flujo activo.
- `XGB_CANDIDATES = 8` es solo informativo (se escribe en la config).
- `estimar_distancia_completa.py` duplica la tarea `distancia_multiclase` sin explicabilidad y fuera del flujo documentado.

### Alcance metodológico vs. `CHANGES.md`

- **Desempeño por umbral de correlación:** el código guarda solo el umbral elegido (`best_params`); no persiste `cv_results_`, por lo que no hay métricas por cada umbral.
- **Distancia con fuente conocida:** no existe una tarea que estratifique o condicione por fuente.
- **Explicabilidad por tarea:** los datos por tarea existen, pero el consenso del reporte (§6) y `ranking_consenso_importancias_modelos.csv` mezclan tareas/selectores o se limitan a ANOVA.
- SHAP usa solo 10 filas explicadas por fold; las estimaciones son ruidosas frente a Permutation (fold completo).

### Documentación

- El README dice que “XGBoost añade tablas de importancia”; en realidad las generan **los 5 modelos**.
- El README no menciona `generar_figuras_reporte.py` ni `generar_figuras_articulo.py`.
- Los NPZ de USPL activos se llaman `rof_dfb_0dBm_*` (nombre heredado), lo que puede confundir.
- Hay artefactos de compilación LaTeX y SVG duplicados en la raíz de `Docs/Articulo_Latex/`.

### Reproducibilidad

- `Data/`, `Base_de_datos/` y `Archive/` están en `.gitignore`: los resultados y el manifiesto no se versionan.
- Dependencias sin fijar en `requirements.txt` (la caché sí registra la versión de TSFEL).
- `append_rows` relee y reescribe el CSV completo en cada fold/modelo (costo cuadrático en archivos grandes, aceptable a esta escala).

---

## Anexo A — Estructura objetivo propuesta previamente

Contenido original de este archivo antes del mapeo, conservado como referencia
de la organización deseada (no refleja el estado actual):

```text
proyecto_optico/
├── docs/
│   ├── CHANGES.md           # <-- Tu lista de cambios pendientes (tu "cola de tareas")
│   └── ARCHITECTURE.md      # <-- Contrato estricto de cómo se comunican los módulos
├── src/
│   ├── entrenamiento/       # Solo pipeline de ML (TSFEL, filtros, Nested CV, 5 modelos)
│   ├── visualizacion/       # Solo scripts que leen resultados guardados y exportan .pdf
│   └── comparativas/        # Solo scripts que agregan SHAP, Permutation y rankings
├── results/                 # Archivos .pkl / .json / .csv intermedios (separan entrenar de graficar)
└── paper/                   # Tu manuscrito en LaTeX (.tex, .bib, /figures)
```

Correspondencia con el estado actual:

| Objetivo | Actual |
|---|---|
| `src/entrenamiento/` | `src/feature_pipeline.py`, `src/models/` |
| `src/comparativas/` | `src/comparar_selectores.py`, `src/recalcular_importancias_ventanas_optimas.py` (y `src/importance/` vacío) |
| `src/visualizacion/` | `src/visualization/` |
| `results/` | `Data/resultados/` |
| `paper/` | `Docs/Articulo_Latex/` |


# Nuevo

``` text
Proyecto_Final/
├── Docs/
│   ├── CHANGES.md           # <-- Tu lista de cambios pendientes (tu "cola de tareas")
│   └── ARCHITECTURE.md      # <-- Contrato estricto de cómo se comunican los módulos
├── src/
│   ├── entrenamiento/       # Solo pipeline de ML (TSFEL, filtros, Nested CV, 5 modelos)
│   ├── visualizacion/       # Solo scripts que leen resultados guardados y exportan .pdf
│   └── comparativas/        # Solo scripts que agregan SHAP, Permutation y rankings
├── results/                 # Archivos .pkl / .json / .csv intermedios (separan entrenar de graficar)
└── paper/                   # Tu manuscrito en LaTeX (.tex, .bib, /figures)
```