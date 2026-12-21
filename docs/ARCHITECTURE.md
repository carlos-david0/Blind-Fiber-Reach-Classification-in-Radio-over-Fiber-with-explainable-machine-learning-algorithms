# Arquitectura del proyecto RoF — clasificación de fuente óptica y alcance de fibra

> Mapa del repositorio a fecha **2026-12-21** (commit `9fc6a68`,
> *refactor: reorganizar proyecto en entrenamiento, comparativas, visualizacion, results y paper*).
> Describe **el estado actual tras la refactorización**: datos, módulos,
> contratos entre etapas, artefactos producidos, documentación y deuda técnica
> vigente.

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
11. [Entorno, dependencias, pruebas y `.gitignore`](#11-entorno-dependencias-pruebas-y-gitignore)
12. [Hallazgos, inconsistencias y deuda técnica](#12-hallazgos-inconsistencias-y-deuda-técnica)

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
    subgraph IN["Datos de entrada (Base_de_datos/Dataset/, 15 GB)"]
        M["manifest.csv (8 NPZ)"]
        NPZ["NPZ IQ complejas (551 capturas x 327 680 muestras)"]
    end

    subgraph FE["Extracción (src/entrenamiento/feature_pipeline.py)"]
        TS["TSFEL I/Q: estadístico, temporal, espectral (fs = 937.5 kHz)"]
        CACHE["Caché CSV por ventana (results/ventanas/)"]
        AUD["Auditoría: correlación, Shapiro-Wilk"]
    end

    subgraph ML["Modelado (src/entrenamiento/barrida_tamanos_completa.py)"]
        NCV["Nested CV 5x5 x 6 tareas x 4 selectores x 5 modelos"]
        XAI["SHAP + Permutation + Jaccard"]
    end

    subgraph AGG["Comparativas (src/comparativas/)"]
        REC["recalcular_importancias_ventanas_optimas.py"]
        CMP["comparar_selectores.py"]
    end

    subgraph VIZ["Visualización (src/visualizacion/)"]
        F1["graficar_acuerdo_shap_permutation.py"]
        F2["generar_figuras_reporte.py"]
        F3["generar_figuras_articulo.py"]
    end

    subgraph DOC["Documentación y manuscrito"]
        RES["docs/RESUMEN_RESULTADOS_NESTED_CV.md"]
        TEX["paper/ (Optica LaTeX)"]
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
├── .gitignore                    Ignora .venv/, results/, Base_de_datos/, Archive/, paper/ y artefactos LaTeX
├── .venv/                        Python 3.12.3 (no versionado)
│
├── Base_de_datos/                (no versionado, 15 GB)
│   └── Dataset/                  Única fuente física de datos (sin enlaces simbólicos intermedios)
│       ├── manifest.csv          Manifiesto activo (8 NPZ, 551 capturas)
│       ├── manifest_organizacion.csv   Trazabilidad de reorganización original
│       ├── dfb/                  Capturas DFB (3,7 GB)
│       └── uspl/                 Capturas USPL (11 GB)
│
├── src/                          ── CÓDIGO ACTIVO ──
│   ├── entrenamiento/
│   │   ├── feature_pipeline.py   Núcleo: datos, TSFEL, caché, selectores, modelos, CV, métricas
│   │   ├── barrida_tamanos_completa.py   PUNTO DE ENTRADA PRINCIPAL (nested CV)
│   │   └── estimar_distancia_completa.py Script auxiliar de distancia (fuera del flujo principal)
│   ├── comparativas/
│   │   ├── recalcular_importancias_ventanas_optimas.py   Completa SHAP/Permutation a posteriori
│   │   └── comparar_selectores.py    Agrega métricas de los 4 selectores y actualiza el reporte MD
│   └── visualizacion/
│       ├── graficar_acuerdo_shap_permutation.py  Figuras de acuerdo top-10 y barrido de ventanas
│       ├── generar_figuras_reporte.py            Figuras globales (EN) para el reporte
│       ├── generar_figuras_articulo.py           PDFs para el manuscrito LaTeX en paper/figs/
│       └── graficar_resultados.py                Informe PDF heredado (ver §12)
│
├── tests/
│   └── test_feature_pipeline.py  6 pruebas unittest (filtro de correlación, diagnósticos, config)
│
├── results/                      (no versionado)
│   ├── .gitkeep
│   ├── ventanas/                 Caché TSFEL por ventana (+ .meta.csv)
│   ├── auditoria_caracteristicas/   Correlación y normalidad por ventana
│   ├── auditoria_tamanos_muestras.csv
│   ├── nested_cv/
│   │   ├── selector_{correlation,anova,chi2,mutual_info}/   RESULTADOS ACTIVOS (fs = 937 500 Hz)
│   │   ├── clasificacion_fuente/ distancia_multiclase/ distancia_one_vs_all/   Heredados (fs = 1,8 MHz)
│   │   ├── comparacion_*.csv, ranking_consenso_importancias_modelos.csv
│   │   └── figuras/              SVG + PNG
│   ├── estimacion_completa/      Salidas heredadas de estimar_distancia_completa.py (fs = 1,8 MHz)
│   └── nested_cv_barrida_config.csv  Config heredada (fs = 1,8 MHz)
│
├── docs/
│   ├── ARCHITECTURE.md           Este documento
│   ├── CHANGES.md                Cola de tareas (código y artículo)
│   └── RESUMEN_RESULTADOS_NESTED_CV.md   Reporte de resultados (parcialmente autogenerado)
│
├── paper/                        (no versionado) Manuscrito Optica LaTeX
│   ├── Optica-template.tex       Documento fuente principal
│   ├── sample.bib                Bibliografía
│   ├── figs/                     Figuras referenciadas y PDFs generados
│   ├── styles/                   Estilos de la revista
│   ├── optica-article.cls, opticajnl*.bst, jabbrv*
│   └── USPL_DFB_and_RoF_Journal/ (vacío)
│
└── Archive/                      (no versionado) Código y resultados históricos intactos
```

---

## 4. Capa de datos de entrada

### 4.1 Ubicación y acceso directo

- **`Base_de_datos/Dataset/`** es la **única fuente física de datos** del proyecto (≈ 15 GB: `dfb/` 3,7 GB y `uspl/` 11 GB).
- No existe ningún enlace simbólico intermedio; `feature_pipeline.py` apunta directamente mediante:
  - `DATA_ROOT = PROJECT_ROOT / "Base_de_datos"`
  - `MANIFEST = DATA_ROOT / "Dataset" / "manifest.csv"`
- Las rutas dentro del manifiesto empiezan por `Dataset/...` y se resuelven como `DATA_ROOT / item["npz"]`.
- Organización por `fuente/distancia/potencia/experimento`, p. ej. `dfb/20km/0dBm/DFB_dataset/…npz`. Carpetas `sin_distancia/` y `sin_potencia/` agrupan material sin esa etiqueta.

### 4.2 Manifiestos

| Archivo | Rol |
|---|---|
| `Base_de_datos/Dataset/manifest.csv` | **Único manifiesto leído por el código.** 8 filas (una por NPZ). Columnas: `fuente, distancia_km, potencia_lanzamiento_dbm, frecuencia_mhz, tasa_csv_mbps, npz, capturas_en_npz, csv_resultados, registros_csv_asociados, diferencia_registros_menos_capturas`. |
| `Base_de_datos/Dataset/manifest_organizacion.csv` | Trazabilidad de la reorganización desde la descarga original (`origen → destino`, categoría, distancia, potencia, experimento, bytes). No usado por el código. |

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
    FP["src/entrenamiento/feature_pipeline.py"]
    BAR["src/entrenamiento/barrida_tamanos_completa.py"]
    EST["src/entrenamiento/estimar_distancia_completa.py"]
    REC["src/comparativas/recalcular_importancias_ventanas_optimas.py"]
    CMP["src/comparativas/comparar_selectores.py"]
    TST["tests/test_feature_pipeline.py"]
    V1["src/visualizacion/graficar_acuerdo_shap_permutation.py"]
    V2["src/visualizacion/generar_figuras_reporte.py"]
    V3["src/visualizacion/generar_figuras_articulo.py"]
    V4["src/visualizacion/graficar_resultados.py"]

    BAR -->|"from entrenamiento import feature_pipeline"| FP
    EST -->|"from entrenamiento import feature_pipeline"| FP
    REC -->|"from entrenamiento import feature_pipeline"| FP
    REC -->|"from entrenamiento.barrida_tamanos_completa import model_feature_importance, TOP_K_VALUES"| BAR
    CMP -->|"from entrenamiento import feature_pipeline"| FP
    TST -->|"from entrenamiento import feature_pipeline"| FP
    TST -->|"from entrenamiento.barrida_tamanos_completa import verify_or_write_config"| BAR
    V1 -.->|"solo lee CSV"| CSV[("results/nested_cv/")]
    V2 -.-> CSV
    V3 -.-> CSV
    V4 -.->|"CSV heredados inexistentes"| OLD[("Archive/resultados_anteriores/Old/")]
```

Los scripts de `src/visualizacion/` **no importan** módulos de `src/`;
utilizan únicamente `pandas`/`numpy` y construyen SVG manualmente para luego
convertirlos con `rsvg-convert`.

### 5.2 `src/entrenamiento/feature_pipeline.py` — núcleo compartido

**Constantes de configuración**

| Constante | Valor |
|---|---|
| `PROJECT_ROOT` | `Path(__file__).resolve().parents[2]` (raíz del repositorio) |
| `DATA_ROOT` | `PROJECT_ROOT / "Base_de_datos"` |
| `MANIFEST` | `DATA_ROOT / "Dataset" / "manifest.csv"` |
| `RESULTS_ROOT` | `PROJECT_ROOT / "results"` |
| `FEATURE_CACHE_DIR` | `RESULTS_ROOT / "ventanas"` |
| `FEATURE_AUDIT_DIR` | `RESULTS_ROOT / "auditoria_caracteristicas"` |
| `SEED` | `2026` |
| `DEFAULT_FS_HZ` | `937_500.0` Hz |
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

### 5.3 `src/entrenamiento/barrida_tamanos_completa.py` — punto de entrada principal

Importa `from entrenamiento import feature_pipeline as pipeline` (con
`ROOT = Path(__file__).resolve().parents[2]` y `sys.path.insert(0, str(ROOT / "src"))`).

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
escribe results/nested_cv/selector_<s>/barrida_config.csv
```

**`run_task()`**: crea la carpeta de salida, verifica/escribe
`configuracion.csv` (aborta si difiere, salvo habilitar explicabilidad), lee
`checkpoint.csv` para **reanudar** pares `(fold, modelo)`, ejecuta la nested
CV, guarda filas incrementalmente y al final genera los resúmenes.

**`model_feature_importance()`** (reutilizada por `src/comparativas/recalcular_importancias_ventanas_optimas.py`):

- SHAP `PermutationExplainer` sobre `predict_proba` (o `decision_function` si no existe), con **10 filas de fondo** (train) y **10 filas explicadas** (test), `max_evals = 2·p + 1`.
- `permutation_importance` con `scoring="f1_macro"`, `n_repeats=5`, sobre **todo** el fold externo.
- Jaccard entre top-k de SHAP y de Permutation para `k ∈ {5, 10, 20, 30, 50}`.
- Las importancias se calculan sobre **las 238 features de entrada** (el pipeline completo es la función explicada).

### 5.4 `src/entrenamiento/estimar_distancia_completa.py`

Nested CV de **distancia multiclase** para una sola ventana (`--window 4096`
por defecto) usando el selector por defecto (ANOVA) y sin explicabilidad.
Importa `from entrenamiento import feature_pipeline as pipeline` usando
`sys.path.insert(0, str(Path(__file__).resolve().parents[1]))` (`src/`).
Escribe en `results/estimacion_completa/n{N}_fs{fs}_wpc{w}/`
(`estimacion_metricas_por_fold.csv`, `estimacion_predicciones.csv`,
`estimacion_resumen.csv`, `estimacion_config.csv`). No forma parte de
`ejecutar.sh` ni del README; las salidas existentes son de `fs = 1,8 MHz`.

### 5.5 `src/comparativas/recalcular_importancias_ventanas_optimas.py`

- Importa:
  - `from entrenamiento import feature_pipeline as pipeline`
  - `from entrenamiento.barrida_tamanos_completa import TOP_K_VALUES, model_feature_importance`
- Completa SHAP/Permutation **sin repetir la búsqueda**: lee `best_params` de `metricas_outer_fold.csv`, reconstruye el pipeline con `make_models`, lo reajusta en el mismo split y llama a `model_feature_importance`.
- Por defecto procesa solo la **ventana de mejor F1** por (selector, tarea, modelo); con `--all-windows`, las 7.
- Omite pares que ya tienen 5 folds de explicabilidad. Reescribe por modelo `shap_permutation_*` y `jaccard_topk_*`.
- Constantes fijas: `FS_HZ = 937500.0`, `wpc4`, `WINDOWS`, `TASKS`, `MODELS`.
- *(Ver §12 H-2 sobre `ROOT = Path(__file__).resolve().parents[1]`.)*

### 5.6 `src/comparativas/comparar_selectores.py`

Importa `from entrenamiento import feature_pipeline as pipeline`.
Valida que existan las 168 carpetas con exactamente 5 folds × 5 modelos y produce en `results/nested_cv/`:

| Archivo | Contenido |
|---|---|
| `comparacion_selectores_desempeno.csv` | Media/DE de F1, accuracy, precision, recall por selector × tarea × ventana × modelo. **Insumo de todas las figuras globales.** |
| `comparacion_correlacion_umbrales.csv` | Frecuencia con que la CV interna eligió cada umbral de correlación. |
| `comparacion_selectores_features_outer_fold.csv` | Unión de todas las features seleccionadas (≈ 29 MB). |
| `comparacion_selectores_estabilidad.csv` | % de folds en que cada feature fue seleccionada. |
| `comparacion_selectores_solapamiento[_outer_fold].csv` | Jaccard por pares de selectores. |
| `comparacion_selectores_interseccion[_outer_fold].csv` | Features comunes a los 4 selectores. |
| `ranking_consenso_importancias_modelos.csv` | Suma/media de rangos SHAP y Permutation entre modelos (solo **ANOVA**, ventana óptima por modelo). |

Además intenta reescribir `docs/RESUMEN_RESULTADOS_NESTED_CV.md` entre los
encabezados `## 5. Desempeño…` y `## 7. Lectura general y archivos fuente`
(ver §12, H-1 y H-2).

### 5.7 `src/visualizacion/`

| Script | Salida prevista | Notas |
|---|---|---|
| `graficar_acuerdo_shap_permutation.py` | `results/nested_cv/figuras/acuerdo_top10_{mejores_por_tarea, clasificacion_fuente, distancia_multiclase, ova_{0,2,20,40}km}.svg/.png` (ANOVA), `desempeno_nested_cv_ventanas[_<sel>].svg/.png`, `desempeno_xgboost_tareas_por_ventana[_<sel>].svg/.png` | ANOVA sin sufijo. Texto en español. *(Ver §12 H-3 sobre ruta `NESTED_ROOT` pendiente de actualizar.)* |
| `generar_figuras_reporte.py` | `results/nested_cv/figuras/xgboost_window_vs_f1_by_task.svg/.png` (información mutua), `global_shap_vs_permutation.svg/.png` (4 selectores × 6 tareas × 5 modelos) | Inglés, nombres físicos de features. *(Ver §12 H-3.)* |
| `generar_figuras_articulo.py` | `paper/figs/fig_window_correlation_models.pdf`, `fig_window_correlation_tasks.pdf`, `fig_xai_shap_vs_permutation.pdf` | `OUT_DIR = ROOT / "paper" / "figs"`. SVG temporales en `/tmp`. Requiere `rsvg-convert`. *(Ver §12 H-3 y H-4.)* |
| `graficar_resultados.py` | `Informe_graficas_Proyecto9.pdf`, `graficas_individuales/`, `TEX/figures/` | **Heredado**: sus CSV de entrada solo existen en `Archive/resultados_anteriores/Old/` y conserva rutas antiguas (§12 H-3 y H-5). |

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

### 7.1 Caché de características — `results/ventanas/`

| Archivo | Esquema |
|---|---|
| `features_n{N}_fs{fs}_wpc{w}.csv` | 1 fila por captura (551). Metadatos: `fuente, distancia_km, potencia_lanzamiento_dbm, frecuencia_mhz, tasa_csv_mbps, npz, captura, grupo_validacion, osnr_clave, snr_clave, fs_hz`. Features: `{statistical|temporal|spectral}__{I|Q}_<nombre TSFEL>` (238). |
| `….meta.csv` | `extractor_version, tsfel_version, window_samples, windows_per_capture, fs_hz, input_fingerprint`. La caché solo se reutiliza si coincide **exactamente**. |

Existen cachés para `fs = 937 500` (activos) y `fs = 1 800 000` (heredados).

### 7.2 Auditoría — `results/`

| Archivo | Contenido |
|---|---|
| `auditoria_tamanos_muestras.csv` | `fuente, distancia_km, npz, captura, muestras` (551 filas). |
| `auditoria_caracteristicas/correlacion_matriz_<sufijo>.csv` | Matriz de Pearson 238×238. |
| `auditoria_caracteristicas/correlacion_pares_umbral_0p7_<sufijo>.csv` | `feature_1, feature_2, pearson_r, abs_pearson_r`. |
| `auditoria_caracteristicas/normalidad_shapiro_<sufijo>.csv` | `feature, n, media, desviacion_estandar, asimetria, curtosis_exceso, shapiro_w, shapiro_p`. |

### 7.3 Resultados por ejecución

Ruta: `results/nested_cv/selector_<sel>/<tarea>/[clase_<km>_vs_resto/]n{N}_fs{fs}_wpc{w}/`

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

Además, `results/nested_cv/selector_<sel>/barrida_config.csv` resume la barrida completa.

### 7.4 Agregados y figuras

- `results/nested_cv/comparacion_*.csv`, `ranking_consenso_importancias_modelos.csv` (§5.6).
- `results/nested_cv/figuras/*.svg|*.png` (§5.7).
- `paper/figs/fig_*.pdf` (§5.7).

---

## 8. Flujo de ejecución y dependencias

### 8.1 Secuencia de comandos

```bash
source .venv/bin/activate

# 1. Barrida principal (activa .venv, exporta PYTHONPATH=src y ejecuta src/entrenamiento/barrida_tamanos_completa.py)
./ejecutar.sh --selector all

# 2. Completar explicabilidad SHAP / Permutation faltante
python src/comparativas/recalcular_importancias_ventanas_optimas.py --selector all --all-windows

# 3. Agregar resultados de los 4 selectores y actualizar el reporte
python src/comparativas/comparar_selectores.py

# 4. Generar figuras de acuerdo top-10 y barrido de ventanas
python src/visualizacion/graficar_acuerdo_shap_permutation.py

# 5. Generar figuras globales del reporte y PDFs para el artículo
python src/visualizacion/generar_figuras_reporte.py
python src/visualizacion/generar_figuras_articulo.py
```

*(Antes de ejecutar los pasos 2–5 en una corrida nueva, corregir las rutas
descritas en §12 H-1, H-2 y H-3.)*

### 8.2 Dependencias entre pasos

```mermaid
flowchart TD
    S1["1. ejecutar.sh → src/entrenamiento/barrida_tamanos_completa.py"] --> S2["2. src/comparativas/recalcular_importancias_ventanas_optimas.py"]
    S1 --> S4["4. src/visualizacion/graficar_acuerdo_shap_permutation.py"]
    S2 --> S3["3. src/comparativas/comparar_selectores.py"]
    S1 --> S3
    S3 --> S5["5a. src/visualizacion/generar_figuras_reporte.py"]
    S3 --> S6["5b. src/visualizacion/generar_figuras_articulo.py"]
    S3 --> R["docs/RESUMEN_RESULTADOS_NESTED_CV.md (secciones 5-6)"]
    S4 --> R
    S5 --> R
    S6 --> T["paper/Optica-template.tex"]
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
| `README.md` | Guía de uso del flujo activo (pendiente de actualizar a las nuevas rutas; ver §12). |
| `docs/CHANGES.md` | Cola de tareas: advertencias de redacción, pendientes de código (distancia con/sin fuente conocida, desempeño por umbral, separar interpretabilidad fuente vs. distancia) y pendientes del artículo. |
| `docs/RESUMEN_RESULTADOS_NESTED_CV.md` | Reporte: datos (§1), extracción (§2), preprocesamiento y ablación de selectores (§3), nested CV y XAI (§4), ventanas y mejores modelos (§5, incluye matriz completa selector × ventana × modelo), importancias (§6), archivos fuente (§7). Parcialmente gestionado por `comparar_selectores.py`. |
| `paper/Optica-template.tex` | Manuscrito *“Blind Fiber-Reach and Optical Source Classification…”* (plantilla Optica): Introducción · Setup y dataset · Metodología · Resultados · Discusión · Conclusiones · Apéndice de calibración. |
| `paper/sample.bib` | Bibliografía (25 entradas en el `.bbl`). |
| `paper/figs/` | Figuras; las incluidas en el `.tex` son `RoF_setup.pdf`, constelaciones `*km.jpg`/`uspl_*km.jpg`, `mapa.png`, `bitmap.png`, los 3 `fig_*.pdf` generados y 2 `calibration_plot_*_rf.pdf`. |
| `paper/optica-article.cls`, `opticajnl*.bst`, `jabbrv*`, `styles/` | Estilo de la revista. |
| `paper/Optica-template.{aux,bbl,blg,log,pdf}` | Artefactos de compilación (ignorados por git). |
| `paper/USPL_DFB_and_RoF_Journal/` | Carpeta vacía. |

---

## 10. Material histórico (`Archive/`)

Excluido de git y conservado intacto. Contiene etapas anteriores del proyecto:

| Carpeta | Contenido | Tamaño |
|---|---|---|
| `analisis_anterior/` | Scripts retirados: `estimar_distancia_por_fuente.py`, `evaluar_tamanos_ventana.py`, `transferencia_cruzada_distancia.py`, generadores de figuras antiguos. | 68 KB |
| `Proyecto_Paralelo/` | Reimplementación independiente (`src/rof_repro/`, `scripts/01…05_*.py`, `config/experimento.json`): segmentos de 50 000 muestras, `fs = 650 MHz`, modelos por fuente con 20 % de prueba. | 38 MB |
| `resultados_anteriores/` | Resultados a `fs = 1,8 MHz`: estimación individual/completa, transferencia DFB↔USPL, explicabilidad, ventanas, `Old/` (insumos de `graficar_resultados.py`), `Resultados_Carlos/` (importancias RF/SVM/XGB por fuente) y reportes MD. | 59 MB |
| `resultados_parciales_{xgboost, shap_xgb, model_shap}/` | Corridas parciales previas de nested CV. | < 1 MB |

---

## 11. Entorno, dependencias, pruebas y `.gitignore`

- **Python:** 3.12.3 en `.venv/`.
- **Paquetes instalados relevantes:** numpy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, scipy 1.18.1, tsfel 0.3.0, shap 0.54.1, xgboost 3.4.1 (+ statsmodels, pywavelets, tqdm, joblib).
- **`requirements.txt`:** solo cotas mínimas, sin versiones fijadas.
- **Herramientas del sistema:** `rsvg-convert` (figuras) y `pdfunite` (solo `graficar_resultados.py`); ambas disponibles en `/usr/bin`.
- **Importación:** `ejecutar.sh` exporta `PYTHONPATH=src` y los scripts insertan `src/` en `sys.path` para importar el paquete `entrenamiento`.
- **Pruebas unitarias:** `tests/test_feature_pipeline.py` (unittest, 6 casos). Tras la refactorización, **pasan los 6 tests**:
  ```bash
  PYTHONPATH=src .venv/bin/python -m unittest discover -s tests
  # Ran 6 tests in 0.059s — OK
  ```
  Cubren `CorrelationFilter`, su integración en `make_models`/`GridSearchCV`, `write_feature_diagnostics` y `verify_or_write_config`. No cubren extracción TSFEL, `grouped_cv`, `load_or_extract_features`, XAI ni agregación.
- **`.gitignore`:** excluye `.venv/`, `Archive/`, `Base_de_datos/`, `results/`, `paper/` y los artefactos de compilación de LaTeX en `paper/` (`*.aux`, `*.bbl`, `*.blg`, `*.fdb_latexmk`, `*.fls`, `*.out`, `*.synctex.gz`, `*.toc`, `*.lof`, `*.lot`, `paper/*.pdf`), además de cachés de Python, Jupyter, pruebas y editores.

---

## 12. Hallazgos, inconsistencias y deuda técnica

> Solo diagnóstico del estado actual; no se ha modificado código.

### Riesgos funcionales

| ID | Hallazgo | Impacto |
|---|---|---|
| H-1 | `src/comparativas/comparar_selectores.py` busca el encabezado `## 7. Lectura general y archivos fuente` en `docs/RESUMEN_RESULTADOS_NESTED_CV.md`, pero el título actual es `## 7. Archivos fuente`, y tampoco existen los marcadores `<!-- SELECTOR_COMPARISON_* -->`. Además, apunta al directorio `docs/` con mayúscula inicial. | En Linux (sensible a mayúsculas) fallará con `FileNotFoundError` al abrir el reporte; incluso corrigiendo la capitalización lanzaría `ValueError` en `report.index(...)` y sobrescribiría las secciones 5–6 editadas a mano. |
| H-2 | `src/comparativas/comparar_selectores.py` y `src/comparativas/recalcular_importancias_ventanas_optimas.py` conservan `ROOT = Path(__file__).resolve().parents[1]` (resuelve a `src/` en vez de la raíz del proyecto, que ahora es `parents[2]`). | Falla `sys.path.insert(0, str(ROOT / "src"))` al ejecutarse directamente sin `PYTHONPATH=src`, y `report_path` queda mal resuelto en `comparar_selectores.py`. |
| H-3 | Los cuatro scripts de `src/visualizacion/` (`graficar_acuerdo_shap_permutation.py`, `generar_figuras_reporte.py`, `generar_figuras_articulo.py` y `graficar_resultados.py`) todavía apuntan a la antigua ruta de resultados en lugar de `results/`. | No encontrarán `results/nested_cv/` al ejecutarse. |
| H-4 | `generar_figuras_articulo.py` llama a `rsvg-convert` sin verificar su existencia y usa `/tmp` para SVG intermedios. | Fallo poco descriptivo en otro entorno. |
| H-5 | `graficar_resultados.py` lee CSV que solo existen en `Archive/resultados_anteriores/Old/` y escribe en `TEX/figures/` (inexistente). | Script huérfano dentro de `src/visualizacion/`. |
| H-6 | `recalcular_…`, `comparar_selectores.py` y los scripts de figuras fijan `fs = 937500` y `wpc4`. | Una barrida con otro `--fs` o `--windows-per-capture` no será leída por las etapas posteriores. |

### Duplicación y acoplamiento

- `WINDOWS`, `TASKS`, `MODELS`, `FS_HZ` y `task_dir()/output_dir()/folder()` se redefinen en varios scripts; solo `SELECTORS` y `CORRELATION_THRESHOLDS` provienen de `entrenamiento.feature_pipeline`.
- `recalcular_importancias_ventanas_optimas.py` importa `model_feature_importance` y `TOP_K_VALUES` desde `entrenamiento.barrida_tamanos_completa`, acoplando dos puntos de entrada.
- `feature_pipeline.py` concentra responsabilidades distintas (I/O, extracción, caché, auditoría, modelos, CV, métricas).

### Restos y artefactos heredados en `results/`

- `results/nested_cv/{clasificacion_fuente, distancia_multiclase, distancia_one_vs_all}/` y `results/estimacion_completa/` corresponden a la corrida previa con `fs = 1 800 000` (estructura anterior a `selector_*`).
- 5 carpetas `n1024_fs1800000_wpc4` dentro de `selector_chi2/` y `selector_mutual_info/` (173 carpetas en `selector_*` vs. 168 esperadas).
- `results/nested_cv_barrida_config.csv` (`fs = 1,8 MHz`) y cachés `features_*_fs1800000_*`.
- `comparacion_selectores_interseccion_tres[_outer_fold].csv` no los genera el código actual.

### Código sin uso o incompleto

- `make_models(task="distancia_cross"|"distancia")` no se usa en el flujo activo.
- `XGB_CANDIDATES = 8` es solo informativo (se escribe en la config).
- `src/entrenamiento/estimar_distancia_completa.py` duplica la tarea `distancia_multiclase` sin explicabilidad y fuera del flujo documentado.

### Alcance metodológico vs. `docs/CHANGES.md`

- **Desempeño por umbral de correlación:** el código guarda solo el umbral elegido (`best_params`); no persiste `cv_results_`, por lo que no hay métricas por cada umbral.
- **Distancia con fuente conocida:** no existe una tarea que estratifique o condicione por fuente.
- **Explicabilidad por tarea:** los datos por tarea existen, pero el consenso del reporte (§6) y `ranking_consenso_importancias_modelos.csv` mezclan tareas/selectores o se limitan a ANOVA.
- SHAP usa solo 10 filas explicadas por fold; las estimaciones son ruidosas frente a Permutation (fold completo).

### Documentación

- `README.md` y `docs/RESUMEN_RESULTADOS_NESTED_CV.md` todavía deben alinearse con los comandos y rutas de `src/comparativas/`, `src/visualizacion/`, `results/` y `paper/`.
- `README.md` dice que “XGBoost añade tablas de importancia”; en realidad las generan **los 5 modelos**.
- `README.md` no menciona `generar_figuras_reporte.py` ni `generar_figuras_articulo.py`.
- Los NPZ de USPL activos se llaman `rof_dfb_0dBm_*` (nombre heredado), lo que puede confundir.
- Hay artefactos de compilación LaTeX y SVG duplicados en la raíz de `paper/`.

### Reproducibilidad

- `results/`, `Base_de_datos/`, `Archive/` y `paper/` están en `.gitignore`: los resultados, datos y manuscrito no se versionan.
- Dependencias sin fijar en `requirements.txt` (la caché sí registra la versión de TSFEL).
- `append_rows` relee y reescribe el CSV completo en cada fold/modelo (costo cuadrático en archivos grandes, aceptable a esta escala).