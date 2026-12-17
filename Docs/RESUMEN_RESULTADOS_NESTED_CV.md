# Reporte de resultados: Nested Cross-Validation

Este documento consolida la descripción completa del conjunto de datos, la extracción de características, el preprocesamiento, los modelos y espacios de búsqueda evaluados, el desempeño completo por tarea/modelo/ventana y el Top 10 de características más importantes (SHAP y Permutation Importance) para cada modelo y tarea.

## 1. Tamaño de la base de datos y muestras

- **Manifiesto activo:** [`Data/Dataset/manifest.csv`](../Data/Dataset/manifest.csv) con **8 archivos `.npz`** (4 de fuente `DFB` y 4 de fuente `USPL`, uno por cada alcance: 0, 2, 20 y 40 km), adquiridos con potencia de lanzamiento de **0 dBm**, frecuencia RF de **650 MHz** y tasa nominal de **88 Mbps** (`tasa_csv_mbps = 88`).
- **Tamaño en disco:** los 8 archivos `.npz` activos suman **1,219 GiB (1 247,86 MiB / 1 308 471 257 bytes)**. La carpeta completa [`Base_de_datos/Dataset`](../Base_de_datos/Dataset) ocupa **15 GiB** en disco porque conserva otros experimentos y potencias fuera del manifiesto.
- **Total de capturas y muestras:** **551 capturas IQ complejas** (`complex64`), cada una de exactamente **327 680 muestras complejas** (327 680 valores en canal `I` y 327 680 en canal `Q`), lo que suma **180 551 680 muestras complejas IQ** en total.
- **Distribución por fuente:** `DFB` = **340 capturas** (61,7 %) y `USPL` = **211 capturas** (38,3 %).
- **Distribución por distancia:** `0 km` = **160**, `2 km` = **160**, `20 km` = **110** y `40 km` = **121** capturas.

| Fuente | Distancia | Archivo `.npz` | Capturas | Muestras / captura | Muestras IQ totales | Tamaño (MiB) |
|---|---|---|---:|---:|---:|---:|
| DFB | 0 km | `rof_dfb_0dBm_0km_650mhz_1p88mbps.npz` | 100 | 327 680 | 32 768 000 | 226,60 |
| DFB | 2 km | `rof_dfb_0dBm_2km_650mhz_1p88mbps.npz` | 110 | 327 680 | 36 044 800 | 246,73 |
| DFB | 20 km | `rof_dfb_0dBm_20km_650mhz_1p88mbps.npz` | 60 | 327 680 | 19 660 800 | 135,43 |
| DFB | 40 km | `rof_dfb_0dBm_40km_650mhz_1p88mbps.npz` | 70 | 327 680 | 22 937 600 | 158,82 |
| USPL | 0 km | `rof_dfb_0dBm_0km_650mhz_1p88mbps.npz` | 60 | 327 680 | 19 660 800 | 135,55 |
| USPL | 2 km | `rof_dfb_0dBm_2km_650mhz_1p88mbps.npz` | 50 | 327 680 | 16 384 000 | 113,77 |
| USPL | 20 km | `rof_dfb_0dBm_20km_650mhz_1p88mbps.npz` | 50 | 327 680 | 16 384 000 | 114,14 |
| USPL | 40 km | `rof_dfb_0dBm_40km_650mhz_1p88mbps.npz` | 51 | 327 680 | 16 711 680 | 116,81 |
| **Total** | **4 alcances** | **8 archivos** | **551** | **327 680** | **180 551 680** | **1 247,86** |

## 2. Extracción de características y frecuencia de muestreo (`fs`)

- **Biblioteca y versión:** `tsfel` versión **0.3.0** (`EXTRACTOR_VERSION = 1`), implementado en [`src/feature_pipeline.py`](../src/feature_pipeline.py).
- **Frecuencia de muestreo (`fs`):** **`937 500 Hz` (`937,5 kHz`)**, confirmada por César.
- **Representación de entrada:** cada captura compleja se separa en dos canales reales en `float64`: componente en fase **`I`** (`real`) y componente en cuadratura **`Q`** (`imag`).
- **Barrido de tamaños de ventana:** **1 024, 4 096, 16 384, 65 536, 131 072, 262 144 y 327 680 muestras**.
- **Ventanas por captura (`windows_per_capture = 4`):** se toman hasta 4 ventanas con inicios uniformemente espaciados entre `0` y `327 680 - ventana` (`np.linspace(..., dtype=int)` deduplicado con `np.unique`). En la ventana máxima de `327 680` muestras se extrae **1 ventana efectiva** (la señal completa). Para cada captura, las características de sus ventanas se agregan mediante la **mediana** (`median(axis=0)`).
- **Dominios y cantidad de características extraídas:**
  - **`statistical`:** **62** características (31 en `I` + 31 en `Q`).
  - **`temporal`:** **28** características (14 en `I` + 14 en `Q`).
  - **`spectral`:** **148** características (74 en `I` + 74 en `Q`), excluyendo explícitamente las características `Wavelet*` en `tsfel_config()`.
  - **Total extraído por captura:** **238 características** (119 por canal), sin valores faltantes tras convertir `±inf` a `NaN` en las 7 matrices cacheadas en [`Data/resultados/ventanas/`](../Data/resultados/ventanas).

## 3. Preprocesamiento: imputación, eliminación por varianza y selección

Todo el preprocesamiento vive dentro de un `sklearn.pipeline.Pipeline` y se ajusta **únicamente con el subconjunto de entrenamiento de cada fold** para evitar fuga de información:

1. **Imputación (`SimpleImputer(strategy="median")`):** reemplaza posibles valores `NaN` usando la mediana del fold de entrenamiento.
2. **Eliminación por varianza (`VarianceThreshold(threshold=1e-12)`):** descarta las características constantes o de varianza casi nula ($\le 10^{-12}$).
   - De las **238** características iniciales, este paso elimina de manera consistente **95 a 97 características** (típico: **96 eliminadas**, quedando **142 características** en ventanas $\ge 16\,384$; en `1 024` muestras quedan **141–142** y en `4 096` muestras **142–143** según el fold).
   - Las 96 columnas típicamente constantes corresponden a: **24 estadísticas** (`ECDF_0..9` y `ECDF Percentile Count_0..1` en `I` y `Q`), **4 temporales** (`Autocorrelation` y `Slope` en `I` y `Q`) y **68 espectrales** (`Human range energy`, `Spectral slope` y 32 bandas `Spectrogram mean coefficient_*` en `I` y `Q`).
3. **Selección supervisada univariada:** se comparan tres funciones de puntuación dentro de cada fold de entrenamiento, todas reteniendo el **50 % superior** (`SelectPercentile`, aproximadamente 71 de las 142 características supervivientes):
   - **ANOVA F:** `f_classif`; corresponde al flujo de resultados existente.
   - **Chi²:** `chi2`; antes de puntuar, `MinMaxScaler` lleva las características a valores no negativos. El escalador se ajusta solo con el entrenamiento de cada fold.
   - **Información mutua:** `mutual_info_classif(discrete_features=False)`; las características se tratan como cuantitativas continuas.
   - La comparación de features usa los cinco folds externos para medir frecuencia de selección, rango medio y solapamiento Jaccard entre métodos. El filtro explícito por correlación no forma parte del flujo activo.
4. **Escalado (`StandardScaler`):** estandarización media 0 y varianza 1 aplicada únicamente a **KNN, SVM y MLP** (no se aplica en **DT** ni **XGBoost**).

## 4. Validación cruzada, modelos entrenados y espacio de búsqueda

### Esquema de evaluación y explicabilidad

- **Tareas evaluadas (6 en total):**
  1. **Clasificación de fuente:** `DFB` frente a `USPL` (binaria).
  2. **Distancia multiclase:** `0`, `2`, `20` y `40` km simultáneamente (4 clases).
  3. **Distancia one-vs-all (4 tareas binarias):** `0 km vs resto`, `2 km vs resto`, `20 km vs resto` y `40 km vs resto`.
- **Nested CV:** `StratifiedGroupKFold` con **5 folds externos × 5 folds internos** (`seed = 2026`), agrupado por captura (`grupo_validacion = npz|captura`) para que ninguna captura aparezca simultáneamente en entrenamiento y prueba.
- **Búsqueda interna:** `GridSearchCV(..., cv=5, scoring="f1_macro", refit=True)` sobre los folds internos de cada fold externo.
- **Explicabilidad para la corrida ANOVA:** se calcula por fold externo en la ventana de mayor F1 macro medio para cada combinación tarea-modelo. Se reutilizan los mejores hiperparámetros hallados en la búsqueda nested de cada fold y se vuelve a ajustar el modelo con el fold de entrenamiento.
  - **SHAP:** `shap.PermutationExplainer` sobre `predict_proba` (o `decision_function` en SVM), usando **10 filas de fondo** del fold de entrenamiento, **10 filas de prueba** del fold externo y `max_evals = 2 * 238 + 1 = 477`.
  - **Permutation Importance:** `sklearn.inspection.permutation_importance(..., scoring="f1_macro", n_repeats=5)` sobre el **fold de prueba externo completo**.
  - **Acuerdo entre rankings:** índice de **Jaccard top-$k$** ($k \in \{5, 10, 20, 30, 50\}$).

### Modelos y espacios de búsqueda (`GridSearchCV`)

Todos los modelos comparten `select__percentile = [50]` dentro de su `Pipeline`; se ejecutan por separado con ANOVA F, Chi² e información mutua. Las rejillas exactas definidas en `make_models()` son:

| Modelo | Clasificador base | Espacio de hiperparámetros: **Fuente** | Candidatos (Fuente) | Espacio de hiperparámetros: **Distancia (multiclase y OvA)** | Candidatos (Distancia) |
|---|---|---|---:|---|---:|
| **KNN** | `KNeighborsClassifier` (+ `StandardScaler`) | `n_neighbors`: `[3, 5, 9, 15, 25]`; `weights`: `['uniform', 'distance']`; `p`: `[1, 2]` | 20 | Igual que en Fuente | 20 |
| **DT** | `DecisionTreeClassifier(class_weight='balanced')` | `criterion`: `['gini', 'entropy']`; `max_depth`: `[None, 5, 10, 20]`; `min_samples_leaf`: `[1, 2, 5, 10]` | 32 | `criterion`: `['gini', 'entropy']`; `max_depth`: `[None, 5, 10]`; `min_samples_leaf`: `[1, 2, 5, 10]` | 24 |
| **SVM** | `SVC(class_weight='balanced')` (+ `StandardScaler`) | `C`: `[0.1, 1.0, 10.0, 100.0]`; `kernel`: `['rbf', 'linear']`; `gamma`: `['scale', 0.01, 0.001]` | 24 | `C`: `[0.1, 1.0, 10.0]`; `kernel`: `['rbf', 'linear']`; `gamma`: `['scale', 0.01, 0.001]` | 18 |
| **MLP** | `MLPClassifier(max_iter=500, early_stopping=True)` (+ `StandardScaler`) | `hidden_layer_sizes`: `[(32,), (64,), (128,)]`; `alpha`: `[1e-4, 1e-3, 1e-1]`; `learning_rate_init`: `[1e-3, 1e-2]` | 18 | Igual que en Fuente | 18 |
| **XGBoost** | `XGBLabelClassifier(tree_method='hist')` | `n_estimators`: `[100, 200]`; `max_depth`: `[2, 4]`; `learning_rate`: `[0.05, 0.1]`; `subsample`: `[0.85]`; `colsample_bytree`: `[0.85]`; `reg_lambda`: `[1.0]` | 8 | Igual que en Fuente | 8 |

## 5. Desempeño por tarea, modelo y tamaño de ventana

Las tablas completas de esta sección son la corrida ANOVA original. Todas las métricas son promedios (y desviación estándar) sobre los **5 folds externos** de nested CV. La comparación de desempeño entre selectores se añade en la sección 6.2 y contiene las tres corridas con las mismas rejillas y folds.

### 5.1 Mejor resultado global por tarea

| Tarea | Mejor modelo | Ventana óptima (muestras) | F1 macro (media ± DE) | Exactitud (media ± DE) | Precisión macro (media ± DE) | Recall macro (media ± DE) |
|---|---|---:|---:|---:|---:|---:|
| Fuente (DFB vs USPL) | **XGBoost** | 327 680 | 0,988 ± 0,012 | 0,989 ± 0,012 | 0,990 ± 0,011 | 0,988 ± 0,014 |
| Distancia multiclase (0, 2, 20, 40 km) | **KNN** | 327 680 | 0,804 ± 0,044 | 0,817 ± 0,043 | 0,809 ± 0,040 | 0,806 ± 0,044 |
| One-vs-all: 0 km vs resto | **XGBoost** | 131 072 | 0,911 ± 0,038 | 0,927 ± 0,031 | 0,918 ± 0,041 | 0,905 ± 0,037 |
| One-vs-all: 2 km vs resto | **XGBoost** | 262 144 | 0,952 ± 0,031 | 0,962 ± 0,024 | 0,961 ± 0,021 | 0,945 ± 0,039 |
| One-vs-all: 20 km vs resto | **KNN** | 131 072 | 0,700 ± 0,044 | 0,824 ± 0,033 | 0,730 ± 0,057 | 0,685 ± 0,043 |
| One-vs-all: 40 km vs resto | **XGBoost** | 262 144 | 0,859 ± 0,038 | 0,909 ± 0,020 | 0,882 ± 0,020 | 0,844 ± 0,050 |

### 5.2 Mejor desempeño por modelo en cada tarea

| Tarea | Modelo | Ventana óptima (muestras) | F1 macro (media ± DE) | Exactitud (media ± DE) | Precisión macro (media ± DE) | Recall macro (media ± DE) |
|---|---|---:|---:|---:|---:|---:|
| Fuente (DFB vs USPL) | XGBoost | 327 680 | 0,988 ± 0,012 | 0,989 ± 0,012 | 0,990 ± 0,011 | 0,988 ± 0,014 |
| Fuente (DFB vs USPL) | SVM | 327 680 | 0,983 ± 0,008 | 0,984 ± 0,008 | 0,983 ± 0,008 | 0,982 ± 0,009 |
| Fuente (DFB vs USPL) | DT | 131 072 | 0,960 ± 0,011 | 0,962 ± 0,010 | 0,961 ± 0,013 | 0,959 ± 0,012 |
| Fuente (DFB vs USPL) | MLP | 327 680 | 0,950 ± 0,036 | 0,953 ± 0,034 | 0,953 ± 0,036 | 0,947 ± 0,036 |
| Fuente (DFB vs USPL) | KNN | 327 680 | 0,943 ± 0,020 | 0,947 ± 0,018 | 0,954 ± 0,013 | 0,937 ± 0,025 |
| Distancia multiclase (0, 2, 20, 40 km) | XGBoost | 131 072 | 0,797 ± 0,009 | 0,817 ± 0,014 | 0,806 ± 0,010 | 0,799 ± 0,012 |
| Distancia multiclase (0, 2, 20, 40 km) | SVM | 65 536 | 0,723 ± 0,042 | 0,742 ± 0,040 | 0,729 ± 0,038 | 0,725 ± 0,043 |
| Distancia multiclase (0, 2, 20, 40 km) | DT | 131 072 | 0,691 ± 0,047 | 0,713 ± 0,043 | 0,696 ± 0,043 | 0,691 ± 0,047 |
| Distancia multiclase (0, 2, 20, 40 km) | MLP | 131 072 | 0,665 ± 0,074 | 0,699 ± 0,064 | 0,675 ± 0,078 | 0,670 ± 0,071 |
| Distancia multiclase (0, 2, 20, 40 km) | KNN | 327 680 | 0,804 ± 0,044 | 0,817 ± 0,043 | 0,809 ± 0,040 | 0,806 ± 0,044 |
| One-vs-all: 0 km vs resto | XGBoost | 131 072 | 0,911 ± 0,038 | 0,927 ± 0,031 | 0,918 ± 0,041 | 0,905 ± 0,037 |
| One-vs-all: 0 km vs resto | SVM | 65 536 | 0,887 ± 0,037 | 0,906 ± 0,031 | 0,883 ± 0,036 | 0,893 ± 0,042 |
| One-vs-all: 0 km vs resto | DT | 65 536 | 0,857 ± 0,023 | 0,878 ± 0,019 | 0,848 ± 0,021 | 0,868 ± 0,025 |
| One-vs-all: 0 km vs resto | MLP | 65 536 | 0,833 ± 0,018 | 0,866 ± 0,017 | 0,845 ± 0,030 | 0,824 ± 0,012 |
| One-vs-all: 0 km vs resto | KNN | 65 536 | 0,902 ± 0,030 | 0,922 ± 0,024 | 0,919 ± 0,032 | 0,890 ± 0,034 |
| One-vs-all: 2 km vs resto | XGBoost | 262 144 | 0,952 ± 0,031 | 0,962 ± 0,024 | 0,961 ± 0,021 | 0,945 ± 0,039 |
| One-vs-all: 2 km vs resto | SVM | 327 680 | 0,944 ± 0,023 | 0,955 ± 0,018 | 0,949 ± 0,018 | 0,942 ± 0,034 |
| One-vs-all: 2 km vs resto | DT | 327 680 | 0,898 ± 0,051 | 0,915 ± 0,047 | 0,900 ± 0,053 | 0,903 ± 0,048 |
| One-vs-all: 2 km vs resto | MLP | 327 680 | 0,935 ± 0,031 | 0,947 ± 0,025 | 0,947 ± 0,033 | 0,926 ± 0,032 |
| One-vs-all: 2 km vs resto | KNN | 262 144 | 0,945 ± 0,027 | 0,956 ± 0,020 | 0,961 ± 0,010 | 0,934 ± 0,038 |
| One-vs-all: 20 km vs resto | XGBoost | 262 144 | 0,659 ± 0,021 | 0,828 ± 0,017 | 0,768 ± 0,090 | 0,636 ± 0,024 |
| One-vs-all: 20 km vs resto | SVM | 262 144 | 0,631 ± 0,031 | 0,740 ± 0,037 | 0,633 ± 0,030 | 0,657 ± 0,059 |
| One-vs-all: 20 km vs resto | DT | 327 680 | 0,624 ± 0,061 | 0,717 ± 0,083 | 0,632 ± 0,070 | 0,649 ± 0,034 |
| One-vs-all: 20 km vs resto | MLP | 327 680 | 0,531 ± 0,058 | 0,789 ± 0,034 | 0,627 ± 0,128 | 0,538 ± 0,042 |
| One-vs-all: 20 km vs resto | KNN | 131 072 | 0,700 ± 0,044 | 0,824 ± 0,033 | 0,730 ± 0,057 | 0,685 ± 0,043 |
| One-vs-all: 40 km vs resto | XGBoost | 262 144 | 0,859 ± 0,038 | 0,909 ± 0,020 | 0,882 ± 0,020 | 0,844 ± 0,050 |
| One-vs-all: 40 km vs resto | SVM | 131 072 | 0,779 ± 0,052 | 0,826 ± 0,048 | 0,760 ± 0,046 | 0,826 ± 0,051 |
| One-vs-all: 40 km vs resto | DT | 262 144 | 0,810 ± 0,039 | 0,864 ± 0,023 | 0,799 ± 0,030 | 0,830 ± 0,058 |
| One-vs-all: 40 km vs resto | MLP | 327 680 | 0,631 ± 0,116 | 0,777 ± 0,055 | 0,630 ± 0,145 | 0,643 ± 0,085 |
| One-vs-all: 40 km vs resto | KNN | 131 072 | 0,854 ± 0,037 | 0,895 ± 0,031 | 0,843 ± 0,040 | 0,870 ± 0,033 |

### 5.3 Desempeño completo del barrido de ventanas (7 ventanas × 5 modelos)

Los valores son media ± desviación estándar de los cinco folds externos.

![Desempeño en Nested CV según tamaño de ventana por tarea y modelo](../Data/resultados/nested_cv/figuras/desempeno_nested_cv_ventanas.png)

La gráfica complementaria presenta solo XGBoost, con una curva por tarea. El marcador grande identifica la ventana con mayor F1 macro medio de esa tarea.

![Desempeño de XGBoost por tarea y tamaño de ventana](../Data/resultados/nested_cv/figuras/desempeno_xgboost_tareas_por_ventana.png)

**Ventana de mayor F1 macro medio para XGBoost (ANOVA):**

| Tarea | Ventana (muestras) | F1 macro (media ± DE) | Exactitud (media ± DE) |
|---|---:|---:|---:|
| Fuente (DFB vs USPL) | 327 680 | 0,988 ± 0,012 | 0,989 ± 0,012 |
| Distancia multiclase (0, 2, 20, 40 km) | 131 072 | 0,797 ± 0,009 | 0,817 ± 0,014 |
| One-vs-all: 0 km vs resto | 131 072 | 0,911 ± 0,038 | 0,927 ± 0,031 |
| One-vs-all: 2 km vs resto | 262 144 | 0,952 ± 0,031 | 0,962 ± 0,024 |
| One-vs-all: 20 km vs resto | 262 144 | 0,659 ± 0,021 | 0,828 ± 0,017 |
| One-vs-all: 40 km vs resto | 262 144 | 0,859 ± 0,038 | 0,909 ± 0,020 |

#### Fuente (DFB vs USPL)

| Ventana (muestras) | Modelo | F1 macro (media ± DE) | Exactitud (media ± DE) | Precisión macro (media ± DE) | Recall macro (media ± DE) |
|---:|---|---:|---:|---:|---:|
| 1 024 | XGBoost | 0,705 ± 0,055 | 0,737 ± 0,052 | 0,732 ± 0,068 | 0,698 ± 0,051 |
| 1 024 | SVM | 0,708 ± 0,074 | 0,726 ± 0,077 | 0,715 ± 0,077 | 0,706 ± 0,071 |
| 1 024 | KNN | 0,667 ± 0,039 | 0,712 ± 0,045 | 0,717 ± 0,069 | 0,663 ± 0,035 |
| 1 024 | DT | 0,625 ± 0,044 | 0,639 ± 0,052 | 0,631 ± 0,048 | 0,631 ± 0,041 |
| 1 024 | MLP | 0,659 ± 0,060 | 0,688 ± 0,062 | 0,672 ± 0,070 | 0,655 ± 0,058 |
| 4 096 | XGBoost | 0,781 ± 0,035 | 0,799 ± 0,032 | 0,792 ± 0,034 | 0,775 ± 0,035 |
| 4 096 | SVM | 0,782 ± 0,030 | 0,795 ± 0,025 | 0,784 ± 0,026 | 0,782 ± 0,032 |
| 4 096 | KNN | 0,729 ± 0,031 | 0,769 ± 0,024 | 0,792 ± 0,036 | 0,719 ± 0,030 |
| 4 096 | DT | 0,671 ± 0,020 | 0,686 ± 0,021 | 0,671 ± 0,019 | 0,674 ± 0,019 |
| 4 096 | MLP | 0,710 ± 0,036 | 0,735 ± 0,030 | 0,722 ± 0,032 | 0,706 ± 0,036 |
| 16 384 | XGBoost | 0,890 ± 0,044 | 0,897 ± 0,043 | 0,897 ± 0,050 | 0,887 ± 0,040 |
| 16 384 | SVM | 0,916 ± 0,043 | 0,920 ± 0,041 | 0,915 ± 0,043 | 0,920 ± 0,041 |
| 16 384 | KNN | 0,851 ± 0,020 | 0,864 ± 0,017 | 0,869 ± 0,012 | 0,841 ± 0,023 |
| 16 384 | DT | 0,807 ± 0,023 | 0,815 ± 0,024 | 0,805 ± 0,024 | 0,812 ± 0,019 |
| 16 384 | MLP | 0,814 ± 0,057 | 0,826 ± 0,052 | 0,819 ± 0,054 | 0,815 ± 0,059 |
| 65 536 | XGBoost | 0,965 ± 0,013 | 0,967 ± 0,012 | 0,968 ± 0,016 | 0,964 ± 0,010 |
| 65 536 | SVM | 0,973 ± 0,017 | 0,975 ± 0,016 | 0,973 ± 0,019 | 0,973 ± 0,015 |
| 65 536 | KNN | 0,935 ± 0,027 | 0,940 ± 0,025 | 0,946 ± 0,025 | 0,928 ± 0,028 |
| 65 536 | DT | 0,939 ± 0,021 | 0,942 ± 0,020 | 0,937 ± 0,020 | 0,942 ± 0,024 |
| 65 536 | MLP | 0,920 ± 0,014 | 0,924 ± 0,015 | 0,921 ± 0,019 | 0,922 ± 0,013 |
| 131 072 | XGBoost | 0,975 ± 0,022 | 0,976 ± 0,021 | 0,975 ± 0,023 | 0,975 ± 0,021 |
| 131 072 | SVM | 0,967 ± 0,020 | 0,969 ± 0,019 | 0,968 ± 0,021 | 0,967 ± 0,020 |
| 131 072 | KNN | 0,934 ± 0,036 | 0,940 ± 0,032 | 0,949 ± 0,024 | 0,927 ± 0,044 |
| 131 072 | DT | 0,960 ± 0,011 | 0,962 ± 0,010 | 0,961 ± 0,013 | 0,959 ± 0,012 |
| 131 072 | MLP | 0,934 ± 0,038 | 0,938 ± 0,035 | 0,936 ± 0,037 | 0,934 ± 0,040 |
| 262 144 | XGBoost | 0,983 ± 0,016 | 0,984 ± 0,015 | 0,985 ± 0,013 | 0,981 ± 0,018 |
| 262 144 | SVM | 0,977 ± 0,016 | 0,978 ± 0,015 | 0,977 ± 0,016 | 0,977 ± 0,016 |
| 262 144 | KNN | 0,939 ± 0,026 | 0,944 ± 0,024 | 0,949 ± 0,019 | 0,933 ± 0,031 |
| 262 144 | DT | 0,952 ± 0,026 | 0,955 ± 0,025 | 0,951 ± 0,024 | 0,953 ± 0,030 |
| 262 144 | MLP | 0,913 ± 0,031 | 0,918 ± 0,029 | 0,919 ± 0,033 | 0,909 ± 0,031 |
| 327 680 | XGBoost | 0,988 ± 0,012 | 0,989 ± 0,012 | 0,990 ± 0,011 | 0,988 ± 0,014 |
| 327 680 | SVM | 0,983 ± 0,008 | 0,984 ± 0,008 | 0,983 ± 0,008 | 0,982 ± 0,009 |
| 327 680 | KNN | 0,943 ± 0,020 | 0,947 ± 0,018 | 0,954 ± 0,013 | 0,937 ± 0,025 |
| 327 680 | DT | 0,944 ± 0,019 | 0,947 ± 0,018 | 0,946 ± 0,019 | 0,945 ± 0,020 |
| 327 680 | MLP | 0,950 ± 0,036 | 0,953 ± 0,034 | 0,953 ± 0,036 | 0,947 ± 0,036 |

#### Distancia multiclase (0, 2, 20, 40 km)

| Ventana (muestras) | Modelo | F1 macro (media ± DE) | Exactitud (media ± DE) | Precisión macro (media ± DE) | Recall macro (media ± DE) |
|---:|---|---:|---:|---:|---:|
| 1 024 | XGBoost | 0,360 ± 0,032 | 0,385 ± 0,027 | 0,364 ± 0,033 | 0,366 ± 0,029 |
| 1 024 | SVM | 0,332 ± 0,056 | 0,352 ± 0,066 | 0,340 ± 0,060 | 0,340 ± 0,063 |
| 1 024 | KNN | 0,350 ± 0,035 | 0,379 ± 0,046 | 0,365 ± 0,050 | 0,359 ± 0,041 |
| 1 024 | DT | 0,304 ± 0,037 | 0,320 ± 0,040 | 0,309 ± 0,041 | 0,304 ± 0,036 |
| 1 024 | MLP | 0,313 ± 0,009 | 0,356 ± 0,010 | 0,306 ± 0,017 | 0,337 ± 0,016 |
| 4 096 | XGBoost | 0,419 ± 0,042 | 0,457 ± 0,043 | 0,426 ± 0,049 | 0,430 ± 0,040 |
| 4 096 | SVM | 0,394 ± 0,015 | 0,412 ± 0,024 | 0,397 ± 0,013 | 0,396 ± 0,016 |
| 4 096 | KNN | 0,441 ± 0,034 | 0,457 ± 0,038 | 0,455 ± 0,046 | 0,446 ± 0,036 |
| 4 096 | DT | 0,372 ± 0,046 | 0,379 ± 0,048 | 0,378 ± 0,045 | 0,375 ± 0,046 |
| 4 096 | MLP | 0,384 ± 0,040 | 0,417 ± 0,044 | 0,398 ± 0,053 | 0,398 ± 0,044 |
| 16 384 | XGBoost | 0,567 ± 0,056 | 0,608 ± 0,056 | 0,574 ± 0,063 | 0,579 ± 0,058 |
| 16 384 | SVM | 0,512 ± 0,035 | 0,535 ± 0,033 | 0,522 ± 0,039 | 0,518 ± 0,036 |
| 16 384 | KNN | 0,580 ± 0,052 | 0,595 ± 0,057 | 0,589 ± 0,049 | 0,581 ± 0,056 |
| 16 384 | DT | 0,502 ± 0,077 | 0,501 ± 0,076 | 0,538 ± 0,077 | 0,502 ± 0,075 |
| 16 384 | MLP | 0,490 ± 0,037 | 0,524 ± 0,023 | 0,496 ± 0,044 | 0,498 ± 0,028 |
| 65 536 | XGBoost | 0,758 ± 0,045 | 0,784 ± 0,039 | 0,770 ± 0,041 | 0,762 ± 0,044 |
| 65 536 | SVM | 0,723 ± 0,042 | 0,742 ± 0,040 | 0,729 ± 0,038 | 0,725 ± 0,043 |
| 65 536 | KNN | 0,797 ± 0,057 | 0,806 ± 0,053 | 0,799 ± 0,055 | 0,798 ± 0,058 |
| 65 536 | DT | 0,691 ± 0,036 | 0,706 ± 0,035 | 0,698 ± 0,042 | 0,691 ± 0,032 |
| 65 536 | MLP | 0,642 ± 0,048 | 0,673 ± 0,046 | 0,646 ± 0,050 | 0,646 ± 0,048 |
| 131 072 | XGBoost | 0,797 ± 0,009 | 0,817 ± 0,014 | 0,806 ± 0,010 | 0,799 ± 0,012 |
| 131 072 | SVM | 0,721 ± 0,033 | 0,742 ± 0,033 | 0,725 ± 0,030 | 0,722 ± 0,032 |
| 131 072 | KNN | 0,802 ± 0,032 | 0,811 ± 0,033 | 0,806 ± 0,031 | 0,804 ± 0,030 |
| 131 072 | DT | 0,691 ± 0,047 | 0,713 ± 0,043 | 0,696 ± 0,043 | 0,691 ± 0,047 |
| 131 072 | MLP | 0,665 ± 0,074 | 0,699 ± 0,064 | 0,675 ± 0,078 | 0,670 ± 0,071 |
| 262 144 | XGBoost | 0,780 ± 0,025 | 0,800 ± 0,021 | 0,787 ± 0,022 | 0,783 ± 0,024 |
| 262 144 | SVM | 0,716 ± 0,041 | 0,739 ± 0,033 | 0,725 ± 0,042 | 0,718 ± 0,041 |
| 262 144 | KNN | 0,798 ± 0,029 | 0,813 ± 0,030 | 0,804 ± 0,027 | 0,800 ± 0,027 |
| 262 144 | DT | 0,642 ± 0,016 | 0,659 ± 0,014 | 0,649 ± 0,017 | 0,643 ± 0,015 |
| 262 144 | MLP | 0,642 ± 0,064 | 0,684 ± 0,058 | 0,647 ± 0,065 | 0,652 ± 0,064 |
| 327 680 | XGBoost | 0,786 ± 0,034 | 0,806 ± 0,029 | 0,790 ± 0,035 | 0,788 ± 0,033 |
| 327 680 | SVM | 0,677 ± 0,040 | 0,695 ± 0,040 | 0,689 ± 0,035 | 0,677 ± 0,041 |
| 327 680 | KNN | 0,804 ± 0,044 | 0,817 ± 0,043 | 0,809 ± 0,040 | 0,806 ± 0,044 |
| 327 680 | DT | 0,677 ± 0,018 | 0,690 ± 0,021 | 0,686 ± 0,015 | 0,677 ± 0,019 |
| 327 680 | MLP | 0,644 ± 0,043 | 0,692 ± 0,038 | 0,652 ± 0,041 | 0,657 ± 0,040 |

#### One-vs-all: 0 km vs resto

| Ventana (muestras) | Modelo | F1 macro (media ± DE) | Exactitud (media ± DE) | Precisión macro (media ± DE) | Recall macro (media ± DE) |
|---:|---|---:|---:|---:|---:|
| 1 024 | XGBoost | 0,546 ± 0,044 | 0,691 ± 0,024 | 0,584 ± 0,056 | 0,552 ± 0,035 |
| 1 024 | SVM | 0,535 ± 0,058 | 0,576 ± 0,063 | 0,548 ± 0,056 | 0,555 ± 0,068 |
| 1 024 | KNN | 0,512 ± 0,061 | 0,673 ± 0,035 | 0,542 ± 0,091 | 0,526 ± 0,045 |
| 1 024 | DT | 0,518 ± 0,054 | 0,579 ± 0,065 | 0,524 ± 0,052 | 0,524 ± 0,053 |
| 1 024 | MLP | 0,494 ± 0,038 | 0,663 ± 0,041 | 0,529 ± 0,063 | 0,513 ± 0,029 |
| 4 096 | XGBoost | 0,560 ± 0,051 | 0,699 ± 0,049 | 0,616 ± 0,089 | 0,563 ± 0,044 |
| 4 096 | SVM | 0,608 ± 0,043 | 0,642 ± 0,046 | 0,610 ± 0,038 | 0,628 ± 0,042 |
| 4 096 | KNN | 0,583 ± 0,032 | 0,679 ± 0,014 | 0,595 ± 0,026 | 0,584 ± 0,035 |
| 4 096 | DT | 0,580 ± 0,058 | 0,632 ± 0,063 | 0,582 ± 0,054 | 0,589 ± 0,055 |
| 4 096 | MLP | 0,589 ± 0,035 | 0,708 ± 0,052 | 0,645 ± 0,082 | 0,585 ± 0,031 |
| 16 384 | XGBoost | 0,821 ± 0,046 | 0,858 ± 0,037 | 0,840 ± 0,051 | 0,808 ± 0,044 |
| 16 384 | SVM | 0,770 ± 0,048 | 0,815 ± 0,037 | 0,777 ± 0,046 | 0,764 ± 0,049 |
| 16 384 | KNN | 0,761 ± 0,044 | 0,815 ± 0,032 | 0,782 ± 0,039 | 0,750 ± 0,046 |
| 16 384 | DT | 0,747 ± 0,091 | 0,777 ± 0,086 | 0,741 ± 0,087 | 0,765 ± 0,087 |
| 16 384 | MLP | 0,690 ± 0,039 | 0,777 ± 0,024 | 0,742 ± 0,045 | 0,675 ± 0,034 |
| 65 536 | XGBoost | 0,884 ± 0,032 | 0,906 ± 0,027 | 0,894 ± 0,040 | 0,878 ± 0,033 |
| 65 536 | SVM | 0,887 ± 0,037 | 0,906 ± 0,031 | 0,883 ± 0,036 | 0,893 ± 0,042 |
| 65 536 | KNN | 0,902 ± 0,030 | 0,922 ± 0,024 | 0,919 ± 0,032 | 0,890 ± 0,034 |
| 65 536 | DT | 0,857 ± 0,023 | 0,878 ± 0,019 | 0,848 ± 0,021 | 0,868 ± 0,025 |
| 65 536 | MLP | 0,833 ± 0,018 | 0,866 ± 0,017 | 0,845 ± 0,030 | 0,824 ± 0,012 |
| 131 072 | XGBoost | 0,911 ± 0,038 | 0,927 ± 0,031 | 0,918 ± 0,041 | 0,905 ± 0,037 |
| 131 072 | SVM | 0,876 ± 0,050 | 0,900 ± 0,041 | 0,886 ± 0,050 | 0,869 ± 0,051 |
| 131 072 | KNN | 0,885 ± 0,031 | 0,907 ± 0,026 | 0,898 ± 0,036 | 0,876 ± 0,029 |
| 131 072 | DT | 0,844 ± 0,023 | 0,869 ± 0,021 | 0,844 ± 0,029 | 0,851 ± 0,027 |
| 131 072 | MLP | 0,804 ± 0,062 | 0,847 ± 0,047 | 0,830 ± 0,065 | 0,789 ± 0,060 |
| 262 144 | XGBoost | 0,889 ± 0,032 | 0,911 ± 0,027 | 0,904 ± 0,040 | 0,880 ± 0,030 |
| 262 144 | SVM | 0,857 ± 0,049 | 0,882 ± 0,039 | 0,855 ± 0,044 | 0,860 ± 0,056 |
| 262 144 | KNN | 0,890 ± 0,033 | 0,911 ± 0,026 | 0,898 ± 0,027 | 0,884 ± 0,040 |
| 262 144 | DT | 0,825 ± 0,024 | 0,853 ± 0,023 | 0,826 ± 0,028 | 0,834 ± 0,029 |
| 262 144 | MLP | 0,788 ± 0,073 | 0,837 ± 0,048 | 0,810 ± 0,059 | 0,778 ± 0,075 |
| 327 680 | XGBoost | 0,885 ± 0,027 | 0,907 ± 0,022 | 0,901 ± 0,034 | 0,876 ± 0,032 |
| 327 680 | SVM | 0,844 ± 0,041 | 0,871 ± 0,033 | 0,846 ± 0,042 | 0,846 ± 0,046 |
| 327 680 | KNN | 0,891 ± 0,021 | 0,913 ± 0,018 | 0,905 ± 0,028 | 0,881 ± 0,019 |
| 327 680 | DT | 0,812 ± 0,062 | 0,837 ± 0,053 | 0,802 ± 0,060 | 0,830 ± 0,063 |
| 327 680 | MLP | 0,759 ± 0,058 | 0,817 ± 0,040 | 0,788 ± 0,053 | 0,745 ± 0,059 |

#### One-vs-all: 2 km vs resto

| Ventana (muestras) | Modelo | F1 macro (media ± DE) | Exactitud (media ± DE) | Precisión macro (media ± DE) | Recall macro (media ± DE) |
|---:|---|---:|---:|---:|---:|
| 1 024 | XGBoost | 0,587 ± 0,050 | 0,702 ± 0,038 | 0,616 ± 0,059 | 0,583 ± 0,044 |
| 1 024 | SVM | 0,631 ± 0,036 | 0,662 ± 0,042 | 0,633 ± 0,029 | 0,655 ± 0,031 |
| 1 024 | KNN | 0,598 ± 0,051 | 0,701 ± 0,037 | 0,619 ± 0,056 | 0,593 ± 0,047 |
| 1 024 | DT | 0,558 ± 0,063 | 0,615 ± 0,057 | 0,559 ± 0,062 | 0,565 ± 0,065 |
| 1 024 | MLP | 0,541 ± 0,079 | 0,679 ± 0,023 | 0,541 ± 0,110 | 0,554 ± 0,045 |
| 4 096 | XGBoost | 0,666 ± 0,054 | 0,757 ± 0,027 | 0,706 ± 0,044 | 0,657 ± 0,051 |
| 4 096 | SVM | 0,652 ± 0,019 | 0,695 ± 0,035 | 0,656 ± 0,017 | 0,669 ± 0,019 |
| 4 096 | KNN | 0,611 ± 0,065 | 0,724 ± 0,038 | 0,657 ± 0,072 | 0,608 ± 0,049 |
| 4 096 | DT | 0,586 ± 0,044 | 0,642 ± 0,024 | 0,589 ± 0,042 | 0,600 ± 0,055 |
| 4 096 | MLP | 0,606 ± 0,054 | 0,733 ± 0,034 | 0,673 ± 0,065 | 0,602 ± 0,045 |
| 16 384 | XGBoost | 0,709 ± 0,060 | 0,780 ± 0,027 | 0,735 ± 0,034 | 0,701 ± 0,060 |
| 16 384 | SVM | 0,718 ± 0,023 | 0,753 ± 0,017 | 0,715 ± 0,025 | 0,737 ± 0,041 |
| 16 384 | KNN | 0,731 ± 0,048 | 0,795 ± 0,026 | 0,755 ± 0,032 | 0,721 ± 0,051 |
| 16 384 | DT | 0,641 ± 0,045 | 0,699 ± 0,054 | 0,651 ± 0,056 | 0,647 ± 0,039 |
| 16 384 | MLP | 0,669 ± 0,099 | 0,748 ± 0,042 | 0,696 ± 0,062 | 0,682 ± 0,097 |
| 65 536 | XGBoost | 0,927 ± 0,040 | 0,942 ± 0,030 | 0,939 ± 0,028 | 0,918 ± 0,048 |
| 65 536 | SVM | 0,916 ± 0,019 | 0,931 ± 0,014 | 0,920 ± 0,018 | 0,914 ± 0,029 |
| 65 536 | KNN | 0,880 ± 0,045 | 0,906 ± 0,031 | 0,899 ± 0,024 | 0,869 ± 0,059 |
| 65 536 | DT | 0,890 ± 0,029 | 0,907 ± 0,023 | 0,886 ± 0,025 | 0,900 ± 0,039 |
| 65 536 | MLP | 0,903 ± 0,031 | 0,924 ± 0,023 | 0,928 ± 0,026 | 0,885 ± 0,034 |
| 131 072 | XGBoost | 0,945 ± 0,022 | 0,956 ± 0,017 | 0,960 ± 0,019 | 0,934 ± 0,028 |
| 131 072 | SVM | 0,943 ± 0,035 | 0,953 ± 0,030 | 0,944 ± 0,041 | 0,945 ± 0,036 |
| 131 072 | KNN | 0,940 ± 0,024 | 0,953 ± 0,019 | 0,962 ± 0,017 | 0,924 ± 0,031 |
| 131 072 | DT | 0,878 ± 0,032 | 0,898 ± 0,026 | 0,875 ± 0,030 | 0,882 ± 0,035 |
| 131 072 | MLP | 0,923 ± 0,035 | 0,940 ± 0,026 | 0,947 ± 0,026 | 0,908 ± 0,044 |
| 262 144 | XGBoost | 0,952 ± 0,031 | 0,962 ± 0,024 | 0,961 ± 0,021 | 0,945 ± 0,039 |
| 262 144 | SVM | 0,938 ± 0,041 | 0,949 ± 0,034 | 0,940 ± 0,042 | 0,938 ± 0,041 |
| 262 144 | KNN | 0,945 ± 0,027 | 0,956 ± 0,020 | 0,961 ± 0,010 | 0,934 ± 0,038 |
| 262 144 | DT | 0,880 ± 0,031 | 0,900 ± 0,026 | 0,878 ± 0,034 | 0,884 ± 0,029 |
| 262 144 | MLP | 0,921 ± 0,050 | 0,937 ± 0,039 | 0,932 ± 0,045 | 0,913 ± 0,055 |
| 327 680 | XGBoost | 0,948 ± 0,027 | 0,958 ± 0,021 | 0,960 ± 0,021 | 0,939 ± 0,036 |
| 327 680 | SVM | 0,944 ± 0,023 | 0,955 ± 0,018 | 0,949 ± 0,018 | 0,942 ± 0,034 |
| 327 680 | KNN | 0,941 ± 0,022 | 0,953 ± 0,016 | 0,954 ± 0,015 | 0,932 ± 0,030 |
| 327 680 | DT | 0,898 ± 0,051 | 0,915 ± 0,047 | 0,900 ± 0,053 | 0,903 ± 0,048 |
| 327 680 | MLP | 0,935 ± 0,031 | 0,947 ± 0,025 | 0,947 ± 0,033 | 0,926 ± 0,032 |

#### One-vs-all: 20 km vs resto

| Ventana (muestras) | Modelo | F1 macro (media ± DE) | Exactitud (media ± DE) | Precisión macro (media ± DE) | Recall macro (media ± DE) |
|---:|---|---:|---:|---:|---:|
| 1 024 | XGBoost | 0,466 ± 0,040 | 0,773 ± 0,027 | 0,514 ± 0,145 | 0,497 ± 0,029 |
| 1 024 | SVM | 0,503 ± 0,028 | 0,601 ± 0,060 | 0,524 ± 0,032 | 0,539 ± 0,046 |
| 1 024 | KNN | 0,494 ± 0,060 | 0,746 ± 0,037 | 0,509 ± 0,084 | 0,504 ± 0,049 |
| 1 024 | DT | 0,485 ± 0,050 | 0,632 ± 0,065 | 0,495 ± 0,054 | 0,497 ± 0,057 |
| 1 024 | MLP | 0,503 ± 0,005 | 0,755 ± 0,023 | 0,530 ± 0,024 | 0,513 ± 0,006 |
| 4 096 | XGBoost | 0,489 ± 0,031 | 0,782 ± 0,012 | 0,548 ± 0,093 | 0,513 ± 0,017 |
| 4 096 | SVM | 0,505 ± 0,022 | 0,599 ± 0,056 | 0,532 ± 0,040 | 0,548 ± 0,057 |
| 4 096 | KNN | 0,564 ± 0,069 | 0,780 ± 0,020 | 0,598 ± 0,083 | 0,563 ± 0,053 |
| 4 096 | DT | 0,467 ± 0,027 | 0,646 ± 0,048 | 0,470 ± 0,032 | 0,472 ± 0,026 |
| 4 096 | MLP | 0,487 ± 0,060 | 0,746 ± 0,054 | 0,579 ± 0,198 | 0,500 ± 0,054 |
| 16 384 | XGBoost | 0,533 ± 0,033 | 0,795 ± 0,017 | 0,668 ± 0,140 | 0,541 ± 0,019 |
| 16 384 | SVM | 0,535 ± 0,029 | 0,619 ± 0,049 | 0,551 ± 0,019 | 0,574 ± 0,030 |
| 16 384 | KNN | 0,649 ± 0,069 | 0,819 ± 0,017 | 0,711 ± 0,053 | 0,634 ± 0,061 |
| 16 384 | DT | 0,561 ± 0,053 | 0,670 ± 0,082 | 0,568 ± 0,034 | 0,585 ± 0,045 |
| 16 384 | MLP | 0,475 ± 0,041 | 0,764 ± 0,020 | 0,468 ± 0,072 | 0,501 ± 0,021 |
| 65 536 | XGBoost | 0,573 ± 0,056 | 0,800 ± 0,020 | 0,662 ± 0,074 | 0,568 ± 0,041 |
| 65 536 | SVM | 0,606 ± 0,041 | 0,711 ± 0,070 | 0,610 ± 0,028 | 0,632 ± 0,029 |
| 65 536 | KNN | 0,690 ± 0,048 | 0,824 ± 0,028 | 0,727 ± 0,063 | 0,672 ± 0,045 |
| 65 536 | DT | 0,578 ± 0,036 | 0,681 ± 0,054 | 0,580 ± 0,028 | 0,603 ± 0,030 |
| 65 536 | MLP | 0,498 ± 0,050 | 0,757 ± 0,029 | 0,524 ± 0,088 | 0,510 ± 0,037 |
| 131 072 | XGBoost | 0,553 ± 0,091 | 0,788 ± 0,029 | 0,598 ± 0,108 | 0,557 ± 0,069 |
| 131 072 | SVM | 0,561 ± 0,061 | 0,692 ± 0,043 | 0,560 ± 0,058 | 0,572 ± 0,066 |
| 131 072 | KNN | 0,700 ± 0,044 | 0,824 ± 0,033 | 0,730 ± 0,057 | 0,685 ± 0,043 |
| 131 072 | DT | 0,576 ± 0,050 | 0,690 ± 0,046 | 0,576 ± 0,046 | 0,595 ± 0,055 |
| 131 072 | MLP | 0,486 ± 0,054 | 0,771 ± 0,036 | 0,485 ± 0,087 | 0,513 ± 0,031 |
| 262 144 | XGBoost | 0,659 ± 0,021 | 0,828 ± 0,017 | 0,768 ± 0,090 | 0,636 ± 0,024 |
| 262 144 | SVM | 0,631 ± 0,031 | 0,740 ± 0,037 | 0,633 ± 0,030 | 0,657 ± 0,059 |
| 262 144 | KNN | 0,700 ± 0,066 | 0,838 ± 0,029 | 0,759 ± 0,057 | 0,677 ± 0,061 |
| 262 144 | DT | 0,570 ± 0,073 | 0,675 ± 0,079 | 0,574 ± 0,066 | 0,589 ± 0,076 |
| 262 144 | MLP | 0,462 ± 0,052 | 0,775 ± 0,027 | 0,432 ± 0,075 | 0,501 ± 0,031 |
| 327 680 | XGBoost | 0,595 ± 0,104 | 0,806 ± 0,043 | 0,667 ± 0,142 | 0,585 ± 0,081 |
| 327 680 | SVM | 0,599 ± 0,050 | 0,715 ± 0,040 | 0,597 ± 0,048 | 0,617 ± 0,069 |
| 327 680 | KNN | 0,670 ± 0,030 | 0,811 ± 0,030 | 0,716 ± 0,090 | 0,654 ± 0,019 |
| 327 680 | DT | 0,624 ± 0,061 | 0,717 ± 0,083 | 0,632 ± 0,070 | 0,649 ± 0,034 |
| 327 680 | MLP | 0,531 ± 0,058 | 0,789 ± 0,034 | 0,627 ± 0,128 | 0,538 ± 0,042 |

#### One-vs-all: 40 km vs resto

| Ventana (muestras) | Modelo | F1 macro (media ± DE) | Exactitud (media ± DE) | Precisión macro (media ± DE) | Recall macro (media ± DE) |
|---:|---|---:|---:|---:|---:|
| 1 024 | XGBoost | 0,558 ± 0,033 | 0,762 ± 0,022 | 0,614 ± 0,052 | 0,557 ± 0,025 |
| 1 024 | SVM | 0,601 ± 0,051 | 0,666 ± 0,053 | 0,607 ± 0,044 | 0,646 ± 0,063 |
| 1 024 | KNN | 0,565 ± 0,097 | 0,733 ± 0,074 | 0,586 ± 0,110 | 0,559 ± 0,089 |
| 1 024 | DT | 0,560 ± 0,073 | 0,652 ± 0,075 | 0,566 ± 0,065 | 0,581 ± 0,074 |
| 1 024 | MLP | 0,531 ± 0,058 | 0,748 ± 0,050 | 0,581 ± 0,089 | 0,539 ± 0,040 |
| 4 096 | XGBoost | 0,591 ± 0,021 | 0,788 ± 0,008 | 0,676 ± 0,024 | 0,582 ± 0,016 |
| 4 096 | SVM | 0,576 ± 0,045 | 0,657 ± 0,026 | 0,578 ± 0,043 | 0,605 ± 0,060 |
| 4 096 | KNN | 0,616 ± 0,042 | 0,764 ± 0,023 | 0,638 ± 0,049 | 0,608 ± 0,040 |
| 4 096 | DT | 0,629 ± 0,046 | 0,713 ± 0,036 | 0,624 ± 0,043 | 0,653 ± 0,052 |
| 4 096 | MLP | 0,617 ± 0,030 | 0,773 ± 0,006 | 0,651 ± 0,013 | 0,609 ± 0,029 |
| 16 384 | XGBoost | 0,668 ± 0,027 | 0,795 ± 0,019 | 0,696 ± 0,032 | 0,655 ± 0,026 |
| 16 384 | SVM | 0,677 ± 0,033 | 0,744 ± 0,020 | 0,667 ± 0,031 | 0,715 ± 0,050 |
| 16 384 | KNN | 0,695 ± 0,026 | 0,786 ± 0,019 | 0,692 ± 0,027 | 0,700 ± 0,028 |
| 16 384 | DT | 0,709 ± 0,059 | 0,786 ± 0,045 | 0,699 ± 0,056 | 0,726 ± 0,065 |
| 16 384 | MLP | 0,536 ± 0,044 | 0,742 ± 0,062 | 0,652 ± 0,145 | 0,544 ± 0,030 |
| 65 536 | XGBoost | 0,828 ± 0,030 | 0,884 ± 0,018 | 0,834 ± 0,027 | 0,825 ± 0,041 |
| 65 536 | SVM | 0,778 ± 0,028 | 0,833 ± 0,019 | 0,761 ± 0,024 | 0,810 ± 0,040 |
| 65 536 | KNN | 0,813 ± 0,037 | 0,871 ± 0,020 | 0,810 ± 0,026 | 0,819 ± 0,049 |
| 65 536 | DT | 0,796 ± 0,042 | 0,851 ± 0,030 | 0,785 ± 0,040 | 0,819 ± 0,055 |
| 65 536 | MLP | 0,569 ± 0,103 | 0,777 ± 0,028 | 0,608 ± 0,134 | 0,577 ± 0,075 |
| 131 072 | XGBoost | 0,840 ± 0,053 | 0,895 ± 0,035 | 0,857 ± 0,057 | 0,826 ± 0,050 |
| 131 072 | SVM | 0,779 ± 0,052 | 0,826 ± 0,048 | 0,760 ± 0,046 | 0,826 ± 0,051 |
| 131 072 | KNN | 0,854 ± 0,037 | 0,895 ± 0,031 | 0,843 ± 0,040 | 0,870 ± 0,033 |
| 131 072 | DT | 0,810 ± 0,040 | 0,864 ± 0,038 | 0,806 ± 0,047 | 0,821 ± 0,026 |
| 131 072 | MLP | 0,598 ± 0,090 | 0,793 ± 0,016 | 0,642 ± 0,145 | 0,597 ± 0,056 |
| 262 144 | XGBoost | 0,859 ± 0,038 | 0,909 ± 0,020 | 0,882 ± 0,020 | 0,844 ± 0,050 |
| 262 144 | SVM | 0,745 ± 0,061 | 0,791 ± 0,058 | 0,732 ± 0,053 | 0,801 ± 0,058 |
| 262 144 | KNN | 0,819 ± 0,028 | 0,873 ± 0,023 | 0,815 ± 0,029 | 0,826 ± 0,038 |
| 262 144 | DT | 0,810 ± 0,039 | 0,864 ± 0,023 | 0,799 ± 0,030 | 0,830 ± 0,058 |
| 262 144 | MLP | 0,625 ± 0,116 | 0,777 ± 0,043 | 0,625 ± 0,143 | 0,636 ± 0,093 |
| 327 680 | XGBoost | 0,849 ± 0,054 | 0,902 ± 0,032 | 0,869 ± 0,043 | 0,836 ± 0,062 |
| 327 680 | SVM | 0,759 ± 0,037 | 0,802 ± 0,036 | 0,743 ± 0,031 | 0,823 ± 0,038 |
| 327 680 | KNN | 0,830 ± 0,020 | 0,877 ± 0,018 | 0,818 ± 0,025 | 0,850 ± 0,024 |
| 327 680 | DT | 0,765 ± 0,032 | 0,842 ± 0,022 | 0,778 ± 0,042 | 0,762 ± 0,043 |
| 327 680 | MLP | 0,631 ± 0,116 | 0,777 ± 0,055 | 0,630 ± 0,145 | 0,643 ± 0,085 |

## 6. Importancia de características (ANOVA)

Para cada tarea y modelo se muestran las diez características con mayor |SHAP| y las diez con mayor permutation importance en la ventana de mejor F1 macro de ese modelo. Los valores agregados provienen de los cinco folds externos. El ranking completo se conserva en los CSV por tarea y ventana.

### Fuente (DFB vs USPL)

#### XGBoost — ventana óptima: 327 680 muestras; F1 macro = 0.988; Jaccard@10 = 0.654 ± 0.172

| # | Feature SHAP | SHAP absoluto medio | Feature Permutation | Caída media de F1 |
|---:|---|---:|---|---:|
| 1 | `temporal__I_Negative turning points` | 0.09081 | `temporal__I_Negative turning points` | 0.05119 |
| 2 | `spectral__Q_LPCC_1` | 0.06849 | `spectral__Q_Spectral distance` | 0.02604 |
| 3 | `spectral__I_Max power spectrum` | 0.06616 | `spectral__Q_LPCC_1` | 0.01783 |
| 4 | `spectral__I_Fundamental frequency` | 0.06202 | `spectral__I_LPCC_1` | 0.01774 |
| 5 | `spectral__Q_Max power spectrum` | 0.06014 | `spectral__I_Max power spectrum` | 0.01275 |
| 6 | `spectral__Q_Spectral distance` | 0.05311 | `spectral__I_Fundamental frequency` | 0.008507 |
| 7 | `spectral__I_LPCC_1` | 0.04984 | `spectral__I_Spectral distance` | 0.006572 |
| 8 | `spectral__Q_Fundamental frequency` | 0.02164 | `spectral__Q_Max power spectrum` | 0.006552 |
| 9 | `temporal__Q_Negative turning points` | 0.0164 | `spectral__I_LPCC_11` | 0.003124 |
| 10 | `spectral__I_Spectral distance` | 0.01626 | `spectral__Q_Human range energy` | 0.002723 |

#### SVM — ventana óptima: 327 680 muestras; F1 macro = 0.983; Jaccard@10 = 0.462 ± 0.154

| # | Feature SHAP | SHAP absoluto medio | Feature Permutation | Caída media de F1 |
|---:|---|---:|---|---:|
| 1 | `spectral__I_Max power spectrum` | 0.2995 | `spectral__I_LPCC_11` | 0.0273 |
| 2 | `spectral__Q_Max power spectrum` | 0.2866 | `spectral__I_LPCC_1` | 0.0273 |
| 3 | `temporal__I_Positive turning points` | 0.2765 | `spectral__I_Max power spectrum` | 0.02409 |
| 4 | `temporal__I_Negative turning points` | 0.2686 | `spectral__Q_Max power spectrum` | 0.02407 |
| 5 | `spectral__Q_LPCC_1` | 0.2648 | `temporal__I_Positive turning points` | 0.02297 |
| 6 | `spectral__Q_LPCC_11` | 0.2592 | `temporal__I_Negative turning points` | 0.0226 |
| 7 | `spectral__I_LPCC_11` | 0.2121 | `spectral__Q_LPCC_1` | 0.02016 |
| 8 | `spectral__I_LPCC_1` | 0.2121 | `spectral__Q_LPCC_11` | 0.02016 |
| 9 | `temporal__Q_Negative turning points` | 0.1885 | `temporal__I_Neighbourhood peaks` | 0.01579 |
| 10 | `temporal__Q_Positive turning points` | 0.1876 | `temporal__Q_Zero crossing rate` | 0.01238 |

#### DT — ventana óptima: 131 072 muestras; F1 macro = 0.960; Jaccard@10 = 0.646 ± 0.116

| # | Feature SHAP | SHAP absoluto medio | Feature Permutation | Caída media de F1 |
|---:|---|---:|---|---:|
| 1 | `spectral__I_Max power spectrum` | 0.271 | `spectral__I_Max power spectrum` | 0.2253 |
| 2 | `temporal__I_Negative turning points` | 0.1235 | `temporal__I_Negative turning points` | 0.1205 |
| 3 | `temporal__I_Positive turning points` | 0.08516 | `temporal__I_Positive turning points` | 0.06346 |
| 4 | `spectral__Q_Max power spectrum` | 0.05631 | `spectral__Q_Max power spectrum` | 0.04031 |
| 5 | `spectral__Q_LPCC_1` | 0.03468 | `spectral__Q_LPCC_1` | 0.03651 |
| 6 | `spectral__I_LPCC_11` | 0.02328 | `spectral__I_LPCC_11` | 0.02414 |
| 7 | `spectral__I_Spectral skewness` | 0.02172 | `spectral__I_Spectral skewness` | 0.02325 |
| 8 | `spectral__Q_LPCC_11` | 0.02039 | `spectral__I_LPCC_1` | 0.01772 |
| 9 | `spectral__Q_Spectral skewness` | 0.01206 | `spectral__I_Spectral spread` | 0.01153 |
| 10 | `spectral__I_LPCC_1` | 0.01139 | `spectral__Q_LPCC_11` | 0.01115 |

#### MLP — ventana óptima: 327 680 muestras; F1 macro = 0.950; Jaccard@10 = 0.479 ± 0.128

| # | Feature SHAP | SHAP absoluto medio | Feature Permutation | Caída media de F1 |
|---:|---|---:|---|---:|
| 1 | `spectral__Q_LPCC_1` | 0.04935 | `spectral__I_LPCC_1` | 0.03549 |
| 2 | `spectral__Q_LPCC_11` | 0.04349 | `spectral__Q_LPCC_1` | 0.03463 |
| 3 | `temporal__I_Neighbourhood peaks` | 0.04163 | `spectral__I_LPCC_11` | 0.03133 |
| 4 | `temporal__Q_Neighbourhood peaks` | 0.04153 | `temporal__I_Neighbourhood peaks` | 0.0312 |
| 5 | `spectral__I_LPCC_1` | 0.04074 | `spectral__Q_LPCC_11` | 0.03032 |
| 6 | `spectral__I_LPCC_11` | 0.03971 | `temporal__Q_Neighbourhood peaks` | 0.02775 |
| 7 | `spectral__Q_Max power spectrum` | 0.03007 | `spectral__Q_Max power spectrum` | 0.02401 |
| 8 | `spectral__I_Max power spectrum` | 0.0273 | `spectral__I_Max power spectrum` | 0.02122 |
| 9 | `spectral__Q_Fundamental frequency` | 0.02677 | `spectral__I_Fundamental frequency` | 0.01665 |
| 10 | `spectral__I_Fundamental frequency` | 0.02563 | `spectral__Q_Fundamental frequency` | 0.01587 |

#### KNN — ventana óptima: 327 680 muestras; F1 macro = 0.943; Jaccard@10 = 0.133 ± 0.114

| # | Feature SHAP | SHAP absoluto medio | Feature Permutation | Caída media de F1 |
|---:|---|---:|---|---:|
| 1 | `spectral__Q_LPCC_11` | 0.03233 | `spectral__I_LPCC_11` | 0.008361 |
| 2 | `spectral__Q_LPCC_1` | 0.031 | `spectral__I_LPCC_1` | 0.008361 |
| 3 | `temporal__I_Positive turning points` | 0.0252 | `temporal__Q_Mean absolute diff` | 0.006644 |
| 4 | `temporal__I_Neighbourhood peaks` | 0.024 | `temporal__Q_Sum absolute diff` | 0.006644 |
| 5 | `temporal__Q_Neighbourhood peaks` | 0.02287 | `temporal__I_Sum absolute diff` | 0.005515 |
| 6 | `spectral__I_LPCC_1` | 0.02227 | `temporal__I_Mean absolute diff` | 0.005515 |
| 7 | `spectral__I_LPCC_5` | 0.0218 | `spectral__Q_LPCC_11` | 0.005187 |
| 8 | `temporal__Q_Negative turning points` | 0.02127 | `spectral__Q_LPCC_1` | 0.005187 |
| 9 | `spectral__I_LPCC_11` | 0.02067 | `spectral__I_Max power spectrum` | 0.003517 |
| 10 | `spectral__I_LPCC_7` | 0.01967 | `spectral__Q_Spectral roll-on` | 0.002942 |

### Distancia multiclase (0, 2, 20, 40 km)

#### XGBoost — ventana óptima: 131 072 muestras; F1 macro = 0.797; Jaccard@10 = 0.396 ± 0.109

| # | Feature SHAP | SHAP absoluto medio | Feature Permutation | Caída media de F1 |
|---:|---|---:|---|---:|
| 1 | `spectral__Q_Max power spectrum` | 0.06585 | `spectral__I_Max power spectrum` | 0.03839 |
| 2 | `spectral__I_Max power spectrum` | 0.04238 | `spectral__Q_LPCC_3` | 0.03613 |
| 3 | `spectral__Q_LPCC_3` | 0.04002 | `spectral__Q_Max power spectrum` | 0.03004 |
| 4 | `spectral__Q_Fundamental frequency` | 0.03779 | `spectral__Q_LPCC_10` | 0.02833 |
| 5 | `spectral__Q_LPCC_10` | 0.03079 | `spectral__I_Spectral distance` | 0.02721 |
| 6 | `spectral__I_LPCC_10` | 0.02657 | `spectral__Q_Fundamental frequency` | 0.02101 |
| 7 | `spectral__I_Fundamental frequency` | 0.02624 | `spectral__I_LPCC_3` | 0.0196 |
| 8 | `spectral__I_Spectral distance` | 0.02253 | `spectral__I_Spectral spread` | 0.01745 |
| 9 | `spectral__I_Spectral spread` | 0.01793 | `spectral__I_LPCC_10` | 0.01664 |
| 10 | `spectral__Q_Power bandwidth` | 0.0175 | `temporal__I_Zero crossing rate` | 0.01662 |

#### SVM — ventana óptima: 65 536 muestras; F1 macro = 0.723; Jaccard@10 = 0.290 ± 0.110

| # | Feature SHAP | SHAP absoluto medio | Feature Permutation | Caída media de F1 |
|---:|---|---:|---|---:|
| 1 | `spectral__Q_Spectral distance` | 0.1784 | `spectral__I_Spectral distance` | 0.06529 |
| 2 | `spectral__I_Spectral distance` | 0.1677 | `spectral__Q_Spectral distance` | 0.06043 |
| 3 | `spectral__Q_Max power spectrum` | 0.1644 | `spectral__Q_Max power spectrum` | 0.0576 |
| 4 | `spectral__Q_LPCC_3` | 0.1311 | `spectral__I_Max power spectrum` | 0.03021 |
| 5 | `spectral__I_Max power spectrum` | 0.1308 | `spectral__I_Power bandwidth` | 0.02783 |
| 6 | `spectral__I_Power bandwidth` | 0.1308 | `spectral__Q_LPCC_9` | 0.0267 |
| 7 | `spectral__Q_LPCC_9` | 0.1308 | `spectral__Q_LPCC_3` | 0.0267 |
| 8 | `spectral__I_Spectral spread` | 0.1115 | `temporal__Q_Sum absolute diff` | 0.02627 |
| 9 | `spectral__Q_LPCC_2` | 0.1077 | `temporal__Q_Mean absolute diff` | 0.02627 |
| 10 | `spectral__I_Fundamental frequency` | 0.1065 | `spectral__Q_LPCC_10` | 0.02606 |

#### DT — ventana óptima: 131 072 muestras; F1 macro = 0.691; Jaccard@10 = 0.605 ± 0.181

| # | Feature SHAP | SHAP absoluto medio | Feature Permutation | Caída media de F1 |
|---:|---|---:|---|---:|
| 1 | `spectral__Q_Max power spectrum` | 0.1336 | `spectral__Q_Max power spectrum` | 0.2195 |
| 2 | `spectral__I_Max power spectrum` | 0.05313 | `spectral__I_Max power spectrum` | 0.07026 |
| 3 | `spectral__Q_LPCC_10` | 0.03588 | `spectral__I_LPCC_10` | 0.06801 |
| 4 | `temporal__I_Zero crossing rate` | 0.03326 | `spectral__Q_LPCC_10` | 0.06009 |
| 5 | `spectral__I_LPCC_10` | 0.0295 | `temporal__I_Zero crossing rate` | 0.04148 |
| 6 | `spectral__Q_LPCC_9` | 0.027 | `spectral__I_Fundamental frequency` | 0.04054 |
| 7 | `spectral__Q_Spectral spread` | 0.02415 | `spectral__Q_Fundamental frequency` | 0.02674 |
| 8 | `spectral__Q_LPCC_3` | 0.0233 | `spectral__I_Spectral distance` | 0.02564 |
| 9 | `spectral__I_Fundamental frequency` | 0.02058 | `spectral__Q_LPCC_2` | 0.02548 |
| 10 | `spectral__Q_Spectral distance` | 0.01985 | `spectral__Q_LPCC_3` | 0.02307 |

#### MLP — ventana óptima: 131 072 muestras; F1 macro = 0.665; Jaccard@10 = 0.178 ± 0.049

| # | Feature SHAP | SHAP absoluto medio | Feature Permutation | Caída media de F1 |
|---:|---|---:|---|---:|
| 1 | `spectral__I_Max power spectrum` | 0.02838 | `spectral__Q_LPCC_10` | 0.05278 |
| 2 | `spectral__Q_Max power spectrum` | 0.02759 | `spectral__Q_LPCC_2` | 0.04429 |
| 3 | `spectral__Q_LPCC_2` | 0.02723 | `spectral__I_Max power spectrum` | 0.03179 |
| 4 | `spectral__Q_Fundamental frequency` | 0.02674 | `spectral__Q_Max power spectrum` | 0.02955 |
| 5 | `spectral__Q_LPCC_9` | 0.02669 | `spectral__I_LPCC_10` | 0.02775 |
| 6 | `spectral__Q_LPCC_3` | 0.02413 | `spectral__Q_Power bandwidth` | 0.02723 |
| 7 | `spectral__Q_LPCC_10` | 0.02403 | `spectral__I_Power bandwidth` | 0.02588 |
| 8 | `spectral__I_Fundamental frequency` | 0.02383 | `spectral__I_LPCC_2` | 0.02554 |
| 9 | `spectral__I_Power bandwidth` | 0.02367 | `spectral__I_Spectral positive turning points` | 0.02353 |
| 10 | `spectral__I_LPCC_2` | 0.02276 | `spectral__Q_Spectral kurtosis` | 0.02341 |

#### KNN — ventana óptima: 327 680 muestras; F1 macro = 0.804; Jaccard@10 = 0.181 ± 0.081

| # | Feature SHAP | SHAP absoluto medio | Feature Permutation | Caída media de F1 |
|---:|---|---:|---|---:|
| 1 | `spectral__I_Fundamental frequency` | 0.0271 | `spectral__Q_LPCC_3` | 0.01474 |
| 2 | `spectral__Q_LPCC_3` | 0.02706 | `spectral__Q_LPCC_9` | 0.01474 |
| 3 | `spectral__I_LPCC_10` | 0.02175 | `spectral__Q_Max power spectrum` | 0.0144 |
| 4 | `spectral__Q_LPCC_2` | 0.02164 | `spectral__I_Spectral centroid` | 0.01313 |
| 5 | `spectral__Q_LPCC_9` | 0.0214 | `spectral__I_Max power spectrum` | 0.01132 |
| 6 | `spectral__I_Spectral roll-on` | 0.01998 | `spectral__Q_LPCC_2` | 0.01075 |
| 7 | `spectral__I_LPCC_3` | 0.01979 | `spectral__Q_LPCC_10` | 0.01075 |
| 8 | `spectral__I_LPCC_9` | 0.01956 | `spectral__I_Median frequency` | 0.0106 |
| 9 | `spectral__Q_Fundamental frequency` | 0.01924 | `statistical__I_Max` | 0.009616 |
| 10 | `spectral__I_Max power spectrum` | 0.0192 | `spectral__I_Spectral roll-on` | 0.009462 |

### One-vs-all: 0 km vs resto

#### XGBoost — ventana óptima: 131 072 muestras; F1 macro = 0.911; Jaccard@10 = 0.345 ± 0.143

| # | Feature SHAP | SHAP absoluto medio | Feature Permutation | Caída media de F1 |
|---:|---|---:|---|---:|
| 1 | `spectral__Q_LPCC_1` | 0.08591 | `spectral__I_LPCC_1` | 0.05354 |
| 2 | `spectral__Q_Fundamental frequency` | 0.08534 | `spectral__Q_LPCC_1` | 0.05169 |
| 3 | `spectral__Q_Max power spectrum` | 0.0591 | `spectral__Q_Fundamental frequency` | 0.04998 |
| 4 | `spectral__I_LPCC_1` | 0.05441 | `spectral__Q_Max power spectrum` | 0.03231 |
| 5 | `spectral__I_Fundamental frequency` | 0.03556 | `spectral__I_Max power spectrum` | 0.02969 |
| 6 | `spectral__I_Max power spectrum` | 0.03496 | `spectral__Q_LPCC_10` | 0.01294 |
| 7 | `spectral__Q_LPCC_10` | 0.02601 | `temporal__I_Mean absolute diff` | 0.009508 |
| 8 | `spectral__Q_LPCC_11` | 0.01748 | `spectral__Q_Power bandwidth` | 0.008217 |
| 9 | `spectral__Q_Power bandwidth` | 0.01729 | `spectral__I_LPCC_11` | 0.007876 |
| 10 | `spectral__I_LPCC_10` | 0.01529 | `spectral__Q_Spectral skewness` | 0.007665 |

#### SVM — ventana óptima: 65 536 muestras; F1 macro = 0.887; Jaccard@10 = 0.367 ± 0.173

| # | Feature SHAP | SHAP absoluto medio | Feature Permutation | Caída media de F1 |
|---:|---|---:|---|---:|
| 1 | `spectral__Q_Max power spectrum` | 0.1686 | `spectral__I_Max power spectrum` | 0.02888 |
| 2 | `spectral__I_Max power spectrum` | 0.1435 | `spectral__Q_Max power spectrum` | 0.02866 |
| 3 | `spectral__Q_Fundamental frequency` | 0.1022 | `spectral__Q_Spectral kurtosis` | 0.01738 |
| 4 | `spectral__I_Power bandwidth` | 0.08046 | `spectral__Q_Fundamental frequency` | 0.01615 |
| 5 | `spectral__I_Fundamental frequency` | 0.07122 | `spectral__I_Fundamental frequency` | 0.01297 |
| 6 | `spectral__Q_Spectral roll-on` | 0.06601 | `spectral__I_Power bandwidth` | 0.0127 |
| 7 | `spectral__I_Spectral roll-on` | 0.05589 | `spectral__Q_Spectral skewness` | 0.01155 |
| 8 | `spectral__I_Spectral kurtosis` | 0.05468 | `spectral__Q_Median frequency` | 0.01131 |
| 9 | `spectral__Q_Spectral kurtosis` | 0.05304 | `spectral__Q_Spectral roll-on` | 0.01089 |
| 10 | `spectral__I_LPCC_10` | 0.04791 | `spectral__I_Spectral kurtosis` | 0.009179 |

#### DT — ventana óptima: 65 536 muestras; F1 macro = 0.857; Jaccard@10 = 0.671 ± 0.099

| # | Feature SHAP | SHAP absoluto medio | Feature Permutation | Caída media de F1 |
|---:|---|---:|---|---:|
| 1 | `spectral__Q_Max power spectrum` | 0.1895 | `spectral__Q_Max power spectrum` | 0.1383 |
| 2 | `spectral__I_Max power spectrum` | 0.1197 | `spectral__I_Max power spectrum` | 0.1083 |
| 3 | `spectral__Q_Spectral centroid` | 0.09516 | `spectral__Q_Spectral centroid` | 0.08169 |
| 4 | `spectral__I_LPCC_1` | 0.05157 | `spectral__I_Spectral skewness` | 0.02837 |
| 5 | `spectral__Q_Spectral skewness` | 0.04962 | `spectral__I_LPCC_1` | 0.02617 |
| 6 | `spectral__I_Spectral skewness` | 0.04233 | `spectral__Q_Spectral skewness` | 0.02095 |
| 7 | `spectral__Q_Spectral roll-on` | 0.01825 | `spectral__I_Spectral roll-on` | 0.01556 |
| 8 | `statistical__Q_ECDF Percentile_0` | 0.016 | `spectral__Q_Spectral roll-on` | 0.01486 |
| 9 | `temporal__Q_Positive turning points` | 0.015 | `statistical__I_ECDF Percentile_0` | 0.0137 |
| 10 | `statistical__I_ECDF Percentile_0` | 0.0149 | `spectral__I_Spectral centroid` | 0.0128 |

#### MLP — ventana óptima: 65 536 muestras; F1 macro = 0.833; Jaccard@10 = 0.181 ± 0.081

| # | Feature SHAP | SHAP absoluto medio | Feature Permutation | Caída media de F1 |
|---:|---|---:|---|---:|
| 1 | `spectral__I_Max power spectrum` | 0.03747 | `spectral__I_Fundamental frequency` | 0.01796 |
| 2 | `spectral__Q_Fundamental frequency` | 0.03472 | `spectral__I_Max power spectrum` | 0.01735 |
| 3 | `spectral__Q_Max power spectrum` | 0.02886 | `spectral__I_Median frequency` | 0.01608 |
| 4 | `spectral__I_Fundamental frequency` | 0.02399 | `spectral__Q_Spectral centroid` | 0.01495 |
| 5 | `temporal__I_Median absolute diff` | 0.0194 | `spectral__Q_LPCC_11` | 0.01475 |
| 6 | `spectral__I_Power bandwidth` | 0.01889 | `spectral__Q_Fundamental frequency` | 0.01461 |
| 7 | `spectral__I_LPCC_2` | 0.01879 | `spectral__I_Spectral kurtosis` | 0.01372 |
| 8 | `spectral__I_MFCC_9` | 0.01864 | `statistical__I_Median absolute deviation` | 0.01206 |
| 9 | `spectral__Q_LPCC_6` | 0.01791 | `spectral__Q_LPCC_1` | 0.01206 |
| 10 | `spectral__I_LPCC_10` | 0.01776 | `spectral__Q_Median frequency` | 0.0119 |

#### KNN — ventana óptima: 65 536 muestras; F1 macro = 0.902; Jaccard@10 = 0.165 ± 0.058

| # | Feature SHAP | SHAP absoluto medio | Feature Permutation | Caída media de F1 |
|---:|---|---:|---|---:|
| 1 | `spectral__I_Max power spectrum` | 0.02827 | `spectral__Q_Spectral kurtosis` | 0.01036 |
| 2 | `spectral__Q_Max power spectrum` | 0.026 | `spectral__Q_Max power spectrum` | 0.01032 |
| 3 | `spectral__I_Median frequency` | 0.02347 | `spectral__Q_Fundamental frequency` | 0.009846 |
| 4 | `spectral__Q_Fundamental frequency` | 0.02287 | `spectral__I_LPCC_0` | 0.009659 |
| 5 | `spectral__I_Fundamental frequency` | 0.02247 | `spectral__Q_Spectral spread` | 0.009008 |
| 6 | `spectral__I_LPCC_1` | 0.02107 | `spectral__I_MFCC_9` | 0.007893 |
| 7 | `spectral__Q_Spectral spread` | 0.02067 | `spectral__Q_Spectral centroid` | 0.007661 |
| 8 | `spectral__I_Spectral skewness` | 0.0204 | `spectral__I_Max power spectrum` | 0.007639 |
| 9 | `spectral__Q_LPCC_11` | 0.01833 | `spectral__I_Spectral roll-off` | 0.007379 |
| 10 | `spectral__Q_Median frequency` | 0.0182 | `spectral__I_Maximum frequency` | 0.007379 |

### One-vs-all: 2 km vs resto

#### XGBoost — ventana óptima: 262 144 muestras; F1 macro = 0.952; Jaccard@10 = 0.535 ± 0.201

| # | Feature SHAP | SHAP absoluto medio | Feature Permutation | Caída media de F1 |
|---:|---|---:|---|---:|
| 1 | `spectral__Q_LPCC_3` | 0.09309 | `spectral__Q_LPCC_3` | 0.08529 |
| 2 | `spectral__Q_LPCC_10` | 0.07877 | `spectral__Q_LPCC_10` | 0.06059 |
| 3 | `spectral__I_LPCC_10` | 0.06723 | `spectral__I_LPCC_10` | 0.03312 |
| 4 | `spectral__Q_Power bandwidth` | 0.04583 | `spectral__Q_Power bandwidth` | 0.02179 |
| 5 | `spectral__Q_Fundamental frequency` | 0.02907 | `spectral__I_LPCC_0` | 0.01352 |
| 6 | `spectral__Q_Max power spectrum` | 0.02052 | `spectral__I_LPCC_3` | 0.01145 |
| 7 | `spectral__I_LPCC_0` | 0.01991 | `spectral__I_Spectral spread` | 0.007617 |
| 8 | `temporal__I_Mean absolute diff` | 0.01947 | `spectral__Q_Max power spectrum` | 0.007591 |
| 9 | `temporal__Q_Mean absolute diff` | 0.01835 | `spectral__Q_Fundamental frequency` | 0.007519 |
| 10 | `spectral__I_LPCC_3` | 0.01649 | `temporal__I_Mean absolute diff` | 0.007061 |

#### SVM — ventana óptima: 327 680 muestras; F1 macro = 0.944; Jaccard@10 = 0.649 ± 0.140

| # | Feature SHAP | SHAP absoluto medio | Feature Permutation | Caída media de F1 |
|---:|---|---:|---|---:|
| 1 | `spectral__Q_LPCC_3` | 0.3362 | `spectral__Q_LPCC_3` | 0.03815 |
| 2 | `spectral__Q_LPCC_9` | 0.336 | `spectral__Q_LPCC_9` | 0.03815 |
| 3 | `spectral__Q_Power bandwidth` | 0.2901 | `spectral__Q_LPCC_2` | 0.03808 |
| 4 | `spectral__Q_LPCC_2` | 0.2329 | `spectral__Q_LPCC_10` | 0.03808 |
| 5 | `spectral__Q_LPCC_10` | 0.2296 | `spectral__I_LPCC_10` | 0.02675 |
| 6 | `spectral__I_LPCC_10` | 0.1868 | `spectral__I_LPCC_2` | 0.02675 |
| 7 | `spectral__I_LPCC_2` | 0.183 | `spectral__Q_Power bandwidth` | 0.02347 |
| 8 | `spectral__I_Spectral spread` | 0.1591 | `spectral__I_Spectral spread` | 0.0217 |
| 9 | `spectral__Q_Max power spectrum` | 0.1561 | `spectral__I_LPCC_0` | 0.015 |
| 10 | `spectral__I_Max power spectrum` | 0.1426 | `spectral__I_Maximum frequency` | 0.01041 |

#### DT — ventana óptima: 327 680 muestras; F1 macro = 0.898; Jaccard@10 = 0.671 ± 0.099

| # | Feature SHAP | SHAP absoluto medio | Feature Permutation | Caída media de F1 |
|---:|---|---:|---|---:|
| 1 | `spectral__Q_LPCC_3` | 0.1076 | `spectral__I_LPCC_10` | 0.09115 |
| 2 | `spectral__I_LPCC_10` | 0.09113 | `spectral__Q_LPCC_3` | 0.07901 |
| 3 | `temporal__Q_Mean absolute diff` | 0.06039 | `spectral__I_Fundamental frequency` | 0.05413 |
| 4 | `spectral__I_LPCC_2` | 0.05529 | `temporal__Q_Sum absolute diff` | 0.03788 |
| 5 | `spectral__I_Fundamental frequency` | 0.05335 | `spectral__Q_LPCC_10` | 0.03672 |
| 6 | `temporal__Q_Sum absolute diff` | 0.05317 | `statistical__Q_Min` | 0.03404 |
| 7 | `statistical__Q_Min` | 0.03629 | `temporal__Q_Mean absolute diff` | 0.0336 |
| 8 | `spectral__Q_Power bandwidth` | 0.03434 | `spectral__I_LPCC_2` | 0.02986 |
| 9 | `spectral__Q_Spectral distance` | 0.02905 | `spectral__Q_Power bandwidth` | 0.02955 |
| 10 | `spectral__Q_LPCC_2` | 0.02877 | `spectral__Q_Spectral distance` | 0.02214 |

#### MLP — ventana óptima: 327 680 muestras; F1 macro = 0.935; Jaccard@10 = 0.484 ± 0.156

| # | Feature SHAP | SHAP absoluto medio | Feature Permutation | Caída media de F1 |
|---:|---|---:|---|---:|
| 1 | `spectral__Q_LPCC_9` | 0.04847 | `spectral__I_LPCC_2` | 0.04161 |
| 2 | `spectral__Q_LPCC_3` | 0.04069 | `spectral__I_LPCC_10` | 0.03384 |
| 3 | `spectral__Q_LPCC_2` | 0.04063 | `spectral__Q_LPCC_2` | 0.03075 |
| 4 | `spectral__Q_LPCC_10` | 0.04062 | `spectral__Q_LPCC_9` | 0.03036 |
| 5 | `spectral__I_LPCC_10` | 0.03999 | `spectral__Q_LPCC_3` | 0.02923 |
| 6 | `spectral__I_LPCC_2` | 0.03801 | `spectral__Q_LPCC_10` | 0.02918 |
| 7 | `spectral__I_LPCC_3` | 0.03371 | `spectral__I_LPCC_9` | 0.01442 |
| 8 | `spectral__Q_Power bandwidth` | 0.03245 | `spectral__I_LPCC_3` | 0.01157 |
| 9 | `spectral__I_LPCC_9` | 0.03155 | `spectral__I_LPCC_0` | 0.01023 |
| 10 | `spectral__Q_Max power spectrum` | 0.02077 | `spectral__I_Max power spectrum` | 0.01004 |

#### KNN — ventana óptima: 262 144 muestras; F1 macro = 0.945; Jaccard@10 = 0.407 ± 0.266

| # | Feature SHAP | SHAP absoluto medio | Feature Permutation | Caída media de F1 |
|---:|---|---:|---|---:|
| 1 | `spectral__Q_Power bandwidth` | 0.03746 | `spectral__Q_LPCC_3` | 0.02495 |
| 2 | `spectral__I_LPCC_3` | 0.03555 | `spectral__Q_LPCC_9` | 0.02495 |
| 3 | `spectral__Q_LPCC_9` | 0.0339 | `spectral__Q_Power bandwidth` | 0.0208 |
| 4 | `spectral__I_LPCC_2` | 0.03253 | `spectral__I_LPCC_10` | 0.01484 |
| 5 | `spectral__Q_LPCC_2` | 0.03075 | `spectral__I_LPCC_2` | 0.01484 |
| 6 | `spectral__Q_LPCC_10` | 0.02958 | `spectral__I_LPCC_3` | 0.01308 |
| 7 | `spectral__Q_LPCC_3` | 0.02936 | `spectral__I_LPCC_9` | 0.01308 |
| 8 | `spectral__I_LPCC_9` | 0.02758 | `spectral__Q_LPCC_2` | 0.008408 |
| 9 | `spectral__I_LPCC_10` | 0.02297 | `spectral__Q_LPCC_10` | 0.008408 |
| 10 | `spectral__I_LPCC_0` | 0.0187 | `statistical__Q_Entropy` | 0.00725 |

### One-vs-all: 20 km vs resto

#### XGBoost — ventana óptima: 262 144 muestras; F1 macro = 0.659; Jaccard@10 = 0.308 ± 0.129

| # | Feature SHAP | SHAP absoluto medio | Feature Permutation | Caída media de F1 |
|---:|---|---:|---|---:|
| 1 | `temporal__Q_Centroid` | 0.04309 | `temporal__Q_Centroid` | 0.05883 |
| 2 | `spectral__I_LPCC_3` | 0.02942 | `spectral__I_LPCC_3` | 0.05829 |
| 3 | `spectral__I_Spectral decrease` | 0.02711 | `spectral__Q_LPCC_10` | 0.03766 |
| 4 | `spectral__I_MFCC_1` | 0.02622 | `spectral__I_Spectral decrease` | 0.03379 |
| 5 | `temporal__Q_Mean diff` | 0.02445 | `spectral__Q_LPCC_5` | 0.03125 |
| 6 | `statistical__Q_Histogram mode` | 0.02093 | `temporal__Q_Mean absolute diff` | 0.03077 |
| 7 | `spectral__I_Human range energy` | 0.0193 | `spectral__Q_Spectral decrease` | 0.02538 |
| 8 | `spectral__Q_LPCC_5` | 0.01556 | `spectral__I_Human range energy` | 0.02197 |
| 9 | `spectral__Q_Spectral decrease` | 0.01526 | `spectral__I_LPCC_10` | 0.01654 |
| 10 | `spectral__I_Spectral positive turning points` | 0.01403 | `spectral__I_Spectral spread` | 0.01646 |

#### SVM — ventana óptima: 262 144 muestras; F1 macro = 0.631; Jaccard@10 = 0.207 ± 0.164

| # | Feature SHAP | SHAP absoluto medio | Feature Permutation | Caída media de F1 |
|---:|---|---:|---|---:|
| 1 | `spectral__I_Spectral decrease` | 0.1482 | `spectral__Q_MFCC_10` | 0.01983 |
| 2 | `spectral__I_MFCC_1` | 0.1178 | `spectral__I_MFCC_1` | 0.01602 |
| 3 | `statistical__Q_Histogram mode` | 0.1161 | `spectral__I_MFCC_11` | 0.01526 |
| 4 | `spectral__Q_MFCC_1` | 0.09802 | `spectral__Q_MFCC_8` | 0.01486 |
| 5 | `spectral__Q_LPCC_7` | 0.09571 | `statistical__Q_Histogram mode` | 0.01458 |
| 6 | `spectral__Q_LPCC_5` | 0.0946 | `spectral__I_Spectral decrease` | 0.01402 |
| 7 | `spectral__Q_MFCC_10` | 0.08133 | `spectral__I_Spectral spread` | 0.01263 |
| 8 | `spectral__Q_LPCC_9` | 0.07842 | `spectral__I_LPCC_0` | 0.01217 |
| 9 | `temporal__Q_Mean diff` | 0.07805 | `spectral__Q_Spectral decrease` | 0.009963 |
| 10 | `spectral__Q_LPCC_3` | 0.07739 | `spectral__Q_MFCC_1` | 0.00973 |

#### DT — ventana óptima: 327 680 muestras; F1 macro = 0.624; Jaccard@10 = 0.523 ± 0.120

| # | Feature SHAP | SHAP absoluto medio | Feature Permutation | Caída media de F1 |
|---:|---|---:|---|---:|
| 1 | `spectral__I_Spectral decrease` | 0.0951 | `temporal__Q_Sum absolute diff` | 0.02576 |
| 2 | `spectral__Q_LPCC_9` | 0.05193 | `spectral__Q_LPCC_10` | 0.02387 |
| 3 | `spectral__I_LPCC_9` | 0.04559 | `spectral__Q_LPCC_9` | 0.02062 |
| 4 | `spectral__I_Spectral positive turning points` | 0.04463 | `spectral__I_Spectral decrease` | 0.01747 |
| 5 | `statistical__I_Entropy` | 0.03645 | `spectral__Q_Fundamental frequency` | 0.01601 |
| 6 | `spectral__Q_LPCC_10` | 0.03462 | `spectral__I_LPCC_9` | 0.01512 |
| 7 | `temporal__Q_Sum absolute diff` | 0.02329 | `spectral__I_LPCC_2` | 0.01505 |
| 8 | `temporal__I_Zero crossing rate` | 0.02044 | `temporal__I_Positive turning points` | 0.0143 |
| 9 | `statistical__Q_Kurtosis` | 0.01973 | `temporal__I_Negative turning points` | 0.0109 |
| 10 | `spectral__I_LPCC_3` | 0.01882 | `spectral__I_Power bandwidth` | 0.01039 |

#### MLP — ventana óptima: 327 680 muestras; F1 macro = 0.531; Jaccard@10 = 0.239 ± 0.086

| # | Feature SHAP | SHAP absoluto medio | Feature Permutation | Caída media de F1 |
|---:|---|---:|---|---:|
| 1 | `statistical__I_Standard deviation` | 0.02172 | `spectral__Q_LPCC_0` | 0.01792 |
| 2 | `temporal__Q_Mean absolute diff` | 0.01991 | `temporal__I_Positive turning points` | 0.01674 |
| 3 | `temporal__I_Positive turning points` | 0.0182 | `spectral__I_MFCC_2` | 0.01623 |
| 4 | `statistical__I_Absolute energy` | 0.01778 | `spectral__Q_MFCC_8` | 0.0161 |
| 5 | `spectral__Q_MFCC_2` | 0.01736 | `statistical__Q_Entropy` | 0.01562 |
| 6 | `temporal__Q_Signal distance` | 0.01687 | `statistical__Q_Mean absolute deviation` | 0.01472 |
| 7 | `temporal__I_Sum absolute diff` | 0.01667 | `spectral__Q_LPCC_2` | 0.01388 |
| 8 | `temporal__I_Mean absolute diff` | 0.01615 | `statistical__I_Max` | 0.01326 |
| 9 | `statistical__Q_Entropy` | 0.01571 | `statistical__Q_Max` | 0.01267 |
| 10 | `statistical__Q_Standard deviation` | 0.01566 | `statistical__I_Standard deviation` | 0.01199 |

#### KNN — ventana óptima: 131 072 muestras; F1 macro = 0.700; Jaccard@10 = 0.149 ± 0.139

| # | Feature SHAP | SHAP absoluto medio | Feature Permutation | Caída media de F1 |
|---:|---|---:|---|---:|
| 1 | `spectral__Q_MFCC_1` | 0.02967 | `spectral__I_Spectral spread` | 0.01807 |
| 2 | `spectral__Q_LPCC_3` | 0.026 | `spectral__I_Spectral kurtosis` | 0.01707 |
| 3 | `spectral__Q_MFCC_8` | 0.02367 | `statistical__Q_Kurtosis` | 0.01067 |
| 4 | `spectral__I_LPCC_3` | 0.021 | `statistical__I_Kurtosis` | 0.01067 |
| 5 | `spectral__I_Spectral spread` | 0.02 | `spectral__Q_MFCC_5` | 0.0106 |
| 6 | `spectral__I_Spectral kurtosis` | 0.01967 | `statistical__Q_Histogram mode` | 0.01053 |
| 7 | `spectral__Q_MFCC_6` | 0.01933 | `statistical__I_Interquartile range` | 0.01019 |
| 8 | `spectral__I_LPCC_9` | 0.01933 | `spectral__Q_MFCC_10` | 0.009726 |
| 9 | `spectral__Q_MFCC_9` | 0.019 | `spectral__Q_Spectral roll-on` | 0.009256 |
| 10 | `spectral__Q_LPCC_7` | 0.01867 | `statistical__I_Median absolute deviation` | 0.008791 |

### One-vs-all: 40 km vs resto

#### XGBoost — ventana óptima: 262 144 muestras; F1 macro = 0.859; Jaccard@10 = 0.542 ± 0.084

| # | Feature SHAP | SHAP absoluto medio | Feature Permutation | Caída media de F1 |
|---:|---|---:|---|---:|
| 1 | `spectral__Q_Fundamental frequency` | 0.07071 | `spectral__I_Fundamental frequency` | 0.1031 |
| 2 | `spectral__I_Fundamental frequency` | 0.05932 | `spectral__Q_Fundamental frequency` | 0.06314 |
| 3 | `temporal__I_Mean absolute diff` | 0.03568 | `spectral__Q_Spectral kurtosis` | 0.04151 |
| 4 | `spectral__Q_LPCC_10` | 0.03368 | `temporal__I_Mean absolute diff` | 0.03936 |
| 5 | `spectral__Q_Spectral kurtosis` | 0.02895 | `spectral__Q_Spectral roll-on` | 0.02992 |
| 6 | `spectral__I_Spectral entropy` | 0.02552 | `spectral__I_Spectral entropy` | 0.02841 |
| 7 | `spectral__Q_Human range energy` | 0.0217 | `spectral__Q_Human range energy` | 0.02378 |
| 8 | `spectral__Q_Spectral roll-on` | 0.02016 | `spectral__Q_LPCC_10` | 0.0235 |
| 9 | `spectral__Q_Maximum frequency` | 0.01825 | `spectral__I_Spectral roll-on` | 0.01831 |
| 10 | `spectral__Q_LPCC_1` | 0.01478 | `spectral__I_Median frequency` | 0.01157 |

#### SVM — ventana óptima: 131 072 muestras; F1 macro = 0.779; Jaccard@10 = 0.258 ± 0.113

| # | Feature SHAP | SHAP absoluto medio | Feature Permutation | Caída media de F1 |
|---:|---|---:|---|---:|
| 1 | `spectral__Q_Fundamental frequency` | 0.2594 | `spectral__Q_Spectral roll-on` | 0.04427 |
| 2 | `spectral__Q_Spectral roll-on` | 0.2304 | `temporal__Q_Mean absolute diff` | 0.04228 |
| 3 | `spectral__I_Fundamental frequency` | 0.1909 | `temporal__Q_Sum absolute diff` | 0.04228 |
| 4 | `temporal__Q_Mean absolute diff` | 0.1824 | `spectral__Q_Max power spectrum` | 0.0358 |
| 5 | `spectral__Q_LPCC_10` | 0.1685 | `spectral__I_Spectral roll-on` | 0.03486 |
| 6 | `spectral__Q_LPCC_2` | 0.164 | `spectral__I_Max power spectrum` | 0.02951 |
| 7 | `temporal__Q_Sum absolute diff` | 0.1602 | `spectral__Q_Spectral distance` | 0.02355 |
| 8 | `spectral__I_Spectral roll-on` | 0.156 | `spectral__I_Fundamental frequency` | 0.02253 |
| 9 | `statistical__Q_Entropy` | 0.1507 | `spectral__I_Spectral distance` | 0.02145 |
| 10 | `spectral__Q_Spectral distance` | 0.1357 | `temporal__I_Sum absolute diff` | 0.02027 |

#### DT — ventana óptima: 262 144 muestras; F1 macro = 0.810; Jaccard@10 = 0.516 ± 0.049

| # | Feature SHAP | SHAP absoluto medio | Feature Permutation | Caída media de F1 |
|---:|---|---:|---|---:|
| 1 | `spectral__Q_Fundamental frequency` | 0.1537 | `spectral__Q_Fundamental frequency` | 0.1106 |
| 2 | `spectral__I_Fundamental frequency` | 0.09813 | `spectral__I_Fundamental frequency` | 0.08765 |
| 3 | `spectral__Q_LPCC_2` | 0.07538 | `spectral__Q_Spectral kurtosis` | 0.06328 |
| 4 | `spectral__Q_Spectral kurtosis` | 0.07392 | `spectral__Q_LPCC_2` | 0.04926 |
| 5 | `temporal__I_Mean absolute diff` | 0.0383 | `temporal__I_Mean absolute diff` | 0.04208 |
| 6 | `spectral__I_Spectral skewness` | 0.03109 | `temporal__I_Sum absolute diff` | 0.03972 |
| 7 | `temporal__I_Sum absolute diff` | 0.03022 | `spectral__I_Spectral skewness` | 0.02367 |
| 8 | `spectral__I_Spectral kurtosis` | 0.0159 | `spectral__I_Spectral variation` | 0.02266 |
| 9 | `spectral__I_Spectral entropy` | 0.01478 | `spectral__I_Spectral entropy` | 0.02167 |
| 10 | `statistical__I_Entropy` | 0.01382 | `spectral__Q_Median frequency` | 0.01555 |

#### MLP — ventana óptima: 327 680 muestras; F1 macro = 0.631; Jaccard@10 = 0.202 ± 0.195

| # | Feature SHAP | SHAP absoluto medio | Feature Permutation | Caída media de F1 |
|---:|---|---:|---|---:|
| 1 | `spectral__Q_Fundamental frequency` | 0.03421 | `spectral__I_Spectral roll-on` | 0.04967 |
| 2 | `spectral__I_Fundamental frequency` | 0.02757 | `spectral__Q_Spectral roll-on` | 0.04262 |
| 3 | `spectral__I_Spectral roll-on` | 0.0243 | `spectral__Q_LPCC_2` | 0.0207 |
| 4 | `spectral__Q_LPCC_2` | 0.02378 | `spectral__Q_LPCC_10` | 0.01927 |
| 5 | `spectral__Q_Spectral roll-on` | 0.0232 | `statistical__Q_Root mean square` | 0.01793 |
| 6 | `spectral__Q_LPCC_10` | 0.02262 | `spectral__I_LPCC_2` | 0.01774 |
| 7 | `spectral__Q_Spectral distance` | 0.02135 | `spectral__I_LPCC_10` | 0.01615 |
| 8 | `statistical__I_Root mean square` | 0.01907 | `temporal__Q_Sum absolute diff` | 0.01441 |
| 9 | `statistical__Q_Variance` | 0.019 | `temporal__I_Negative turning points` | 0.01247 |
| 10 | `statistical__Q_Root mean square` | 0.01797 | `spectral__Q_Fundamental frequency` | 0.01238 |

#### KNN — ventana óptima: 131 072 muestras; F1 macro = 0.854; Jaccard@10 = 0.140 ± 0.075

| # | Feature SHAP | SHAP absoluto medio | Feature Permutation | Caída media de F1 |
|---:|---|---:|---|---:|
| 1 | `spectral__Q_Spectral roll-on` | 0.02467 | `spectral__Q_Spectral decrease` | 0.01357 |
| 2 | `spectral__Q_LPCC_10` | 0.02367 | `spectral__I_LPCC_10` | 0.01326 |
| 3 | `spectral__I_LPCC_0` | 0.02233 | `spectral__I_LPCC_2` | 0.01326 |
| 4 | `spectral__Q_LPCC_2` | 0.02233 | `spectral__I_Spectral roll-on` | 0.01269 |
| 5 | `spectral__I_LPCC_7` | 0.02167 | `spectral__I_Max power spectrum` | 0.01233 |
| 6 | `spectral__I_Fundamental frequency` | 0.02133 | `spectral__Q_LPCC_1` | 0.01164 |
| 7 | `spectral__I_Spectral roll-on` | 0.02133 | `spectral__Q_LPCC_11` | 0.01164 |
| 8 | `statistical__Q_Max` | 0.01933 | `statistical__I_Max` | 0.009889 |
| 9 | `spectral__Q_Fundamental frequency` | 0.019 | `spectral__Q_Max power spectrum` | 0.00972 |
| 10 | `spectral__I_Max power spectrum` | 0.019 | `statistical__Q_Entropy` | 0.009516 |


<!-- RANKING_CONSENSO_START -->
### Consenso de importancia entre modelos

Para cada tarea, se tomó la ventana con mayor F1 de cada modelo. Se ordenaron por separado SHAP y Permutation Importance dentro de cada modelo; luego se sumaron y promediaron los rangos entre los cinco modelos. Un rango medio menor indica mayor importancia compartida. La columna `Top 10` cuenta en cuántos modelos aparece cada feature entre las diez primeras.

#### Fuente (DFB vs USPL)

| # | Feature (SHAP) | Rango medio SHAP | Top 10 modelos | Feature (Permutation) | Rango medio Permutation | Top 10 modelos |
|---:|---|---:|---:|---|---:|---:|
| 1 | `spectral__Q_LPCC_1` | 3.0 | 5/5 | `spectral__I_LPCC_1` | 3.0 | 5/5 |
| 2 | `spectral__Q_Max power spectrum` | 6.0 | 4/5 | `spectral__I_LPCC_11` | 4.0 | 5/5 |
| 3 | `spectral__I_Max power spectrum` | 6.2 | 4/5 | `spectral__Q_LPCC_1` | 4.8 | 5/5 |
| 4 | `spectral__Q_LPCC_11` | 6.4 | 4/5 | `spectral__I_Max power spectrum` | 5.2 | 5/5 |
| 5 | `temporal__I_Negative turning points` | 6.8 | 3/5 | `spectral__Q_LPCC_11` | 8.4 | 4/5 |
| 6 | `spectral__I_LPCC_1` | 7.2 | 5/5 | `spectral__Q_Max power spectrum` | 9.8 | 4/5 |
| 7 | `temporal__I_Positive turning points` | 7.4 | 3/5 | `spectral__I_Fundamental frequency` | 15.0 | 2/5 |
| 8 | `spectral__I_LPCC_11` | 8.0 | 4/5 | `temporal__I_Positive turning points` | 16.4 | 2/5 |
| 9 | `temporal__I_Neighbourhood peaks` | 10.4 | 2/5 | `temporal__I_Sum absolute diff` | 16.4 | 1/5 |
| 10 | `temporal__Q_Negative turning points` | 11.0 | 3/5 | `spectral__Q_Fundamental frequency` | 18.4 | 1/5 |

#### Distancia multiclase (0, 2, 20, 40 km)

| # | Feature (SHAP) | Rango medio SHAP | Top 10 modelos | Feature (Permutation) | Rango medio Permutation | Top 10 modelos |
|---:|---|---:|---:|---|---:|---:|
| 1 | `spectral__Q_Max power spectrum` | 3.8 | 4/5 | `spectral__Q_Max power spectrum` | 2.8 | 5/5 |
| 2 | `spectral__I_Max power spectrum` | 4.0 | 5/5 | `spectral__I_Max power spectrum` | 3.0 | 5/5 |
| 3 | `spectral__Q_LPCC_3` | 4.6 | 5/5 | `spectral__Q_LPCC_10` | 5.0 | 5/5 |
| 4 | `spectral__I_Fundamental frequency` | 7.0 | 5/5 | `spectral__Q_LPCC_3` | 6.6 | 4/5 |
| 5 | `spectral__Q_LPCC_10` | 9.0 | 3/5 | `spectral__I_Spectral distance` | 13.4 | 3/5 |
| 6 | `spectral__I_LPCC_10` | 9.6 | 3/5 | `spectral__Q_LPCC_9` | 17.6 | 2/5 |
| 7 | `spectral__Q_LPCC_9` | 10.2 | 4/5 | `spectral__I_Power bandwidth` | 18.4 | 2/5 |
| 8 | `spectral__Q_Fundamental frequency` | 11.0 | 3/5 | `spectral__Q_Spectral spread` | 18.6 | 0/5 |
| 9 | `spectral__Q_LPCC_2` | 12.4 | 3/5 | `spectral__I_LPCC_10` | 19.4 | 3/5 |
| 10 | `spectral__I_LPCC_3` | 14.0 | 1/5 | `spectral__Q_Power bandwidth` | 22.2 | 1/5 |

#### One-vs-all: 0 km vs resto

| # | Feature (SHAP) | Rango medio SHAP | Top 10 modelos | Feature (Permutation) | Rango medio Permutation | Top 10 modelos |
|---:|---|---:|---:|---|---:|---:|
| 1 | `spectral__Q_Max power spectrum` | 2.0 | 5/5 | `spectral__I_Max power spectrum` | 3.6 | 5/5 |
| 2 | `spectral__I_Max power spectrum` | 2.4 | 5/5 | `spectral__Q_Max power spectrum` | 4.8 | 4/5 |
| 3 | `spectral__I_Fundamental frequency` | 7.4 | 4/5 | `spectral__Q_Spectral centroid` | 7.4 | 3/5 |
| 4 | `spectral__Q_Fundamental frequency` | 9.2 | 4/5 | `spectral__I_Spectral skewness` | 13.6 | 1/5 |
| 5 | `spectral__I_Spectral roll-on` | 12.8 | 1/5 | `spectral__Q_Spectral skewness` | 13.6 | 3/5 |
| 6 | `spectral__I_Spectral skewness` | 13.0 | 2/5 | `spectral__I_LPCC_1` | 15.0 | 2/5 |
| 7 | `spectral__I_LPCC_1` | 13.4 | 3/5 | `spectral__Q_Spectral kurtosis` | 16.6 | 2/5 |
| 8 | `spectral__I_LPCC_10` | 16.0 | 3/5 | `spectral__Q_LPCC_1` | 17.0 | 2/5 |
| 9 | `spectral__I_Power bandwidth` | 16.8 | 2/5 | `spectral__I_Fundamental frequency` | 20.4 | 2/5 |
| 10 | `spectral__Q_LPCC_1` | 17.6 | 1/5 | `spectral__I_Spectral roll-on` | 21.2 | 1/5 |

#### One-vs-all: 2 km vs resto

| # | Feature (SHAP) | Rango medio SHAP | Top 10 modelos | Feature (Permutation) | Rango medio Permutation | Top 10 modelos |
|---:|---|---:|---:|---|---:|---:|
| 1 | `spectral__Q_LPCC_3` | 2.4 | 5/5 | `spectral__Q_LPCC_3` | 2.0 | 5/5 |
| 2 | `spectral__Q_Power bandwidth` | 4.8 | 5/5 | `spectral__I_LPCC_10` | 3.0 | 5/5 |
| 3 | `spectral__I_LPCC_10` | 5.0 | 5/5 | `spectral__Q_LPCC_10` | 4.8 | 5/5 |
| 4 | `spectral__Q_LPCC_10` | 5.8 | 4/5 | `spectral__Q_Power bandwidth` | 7.2 | 4/5 |
| 5 | `spectral__I_LPCC_2` | 7.0 | 4/5 | `spectral__I_LPCC_2` | 7.4 | 4/5 |
| 6 | `spectral__Q_LPCC_9` | 7.6 | 3/5 | `spectral__I_LPCC_3` | 9.4 | 3/5 |
| 7 | `spectral__Q_LPCC_2` | 8.4 | 4/5 | `spectral__I_Spectral spread` | 11.8 | 2/5 |
| 8 | `spectral__I_LPCC_3` | 9.2 | 3/5 | `spectral__Q_Max power spectrum` | 12.0 | 1/5 |
| 9 | `spectral__Q_Max power spectrum` | 12.4 | 3/5 | `spectral__Q_LPCC_2` | 12.4 | 3/5 |
| 10 | `spectral__I_LPCC_0` | 14.8 | 2/5 | `spectral__I_LPCC_9` | 14.0 | 2/5 |

#### One-vs-all: 20 km vs resto

| # | Feature (SHAP) | Rango medio SHAP | Top 10 modelos | Feature (Permutation) | Rango medio Permutation | Top 10 modelos |
|---:|---|---:|---:|---|---:|---:|
| 1 | `spectral__I_LPCC_3` | 9.6 | 3/5 | `statistical__Q_Histogram mode` | 9.6 | 2/5 |
| 2 | `statistical__Q_Histogram mode` | 16.8 | 2/5 | `spectral__I_Spectral spread` | 15.0 | 3/5 |
| 3 | `spectral__Q_MFCC_1` | 17.0 | 2/5 | `spectral__Q_MFCC_10` | 16.2 | 2/5 |
| 4 | `spectral__Q_LPCC_3` | 19.6 | 2/5 | `statistical__I_Entropy` | 16.2 | 0/5 |
| 5 | `spectral__Q_LPCC_9` | 21.4 | 2/5 | `statistical__I_Interquartile range` | 25.6 | 1/5 |
| 6 | `temporal__I_Negative turning points` | 22.6 | 0/5 | `spectral__I_Spectral positive turning points` | 25.8 | 0/5 |
| 7 | `spectral__I_LPCC_9` | 23.4 | 2/5 | `temporal__I_Negative turning points` | 26.2 | 1/5 |
| 8 | `spectral__I_Spectral decrease` | 23.4 | 3/5 | `spectral__I_Spectral decrease` | 26.4 | 3/5 |
| 9 | `spectral__Q_MFCC_2` | 23.6 | 1/5 | `temporal__I_Positive turning points` | 26.8 | 2/5 |
| 10 | `spectral__Q_LPCC_5` | 25.4 | 2/5 | `temporal__Q_Mean absolute diff` | 26.8 | 1/5 |

#### One-vs-all: 40 km vs resto

| # | Feature (SHAP) | Rango medio SHAP | Top 10 modelos | Feature (Permutation) | Rango medio Permutation | Top 10 modelos |
|---:|---|---:|---:|---|---:|---:|
| 1 | `spectral__Q_Fundamental frequency` | 2.6 | 5/5 | `spectral__Q_Fundamental frequency` | 7.4 | 3/5 |
| 2 | `spectral__I_Fundamental frequency` | 3.0 | 5/5 | `spectral__I_Spectral roll-on` | 9.0 | 4/5 |
| 3 | `spectral__Q_LPCC_10` | 6.6 | 4/5 | `spectral__Q_Spectral roll-on` | 9.2 | 3/5 |
| 4 | `spectral__Q_LPCC_2` | 7.6 | 4/5 | `spectral__I_Fundamental frequency` | 13.2 | 3/5 |
| 5 | `spectral__Q_Spectral roll-on` | 7.6 | 4/5 | `spectral__I_LPCC_10` | 18.4 | 2/5 |
| 6 | `spectral__I_Spectral roll-on` | 8.2 | 3/5 | `spectral__Q_LPCC_1` | 18.6 | 1/5 |
| 7 | `temporal__I_Mean absolute diff` | 14.8 | 2/5 | `temporal__Q_Negative turning points` | 21.2 | 0/5 |
| 8 | `spectral__Q_LPCC_1` | 18.0 | 1/5 | `spectral__Q_LPCC_10` | 24.4 | 2/5 |
| 9 | `spectral__I_LPCC_10` | 18.6 | 0/5 | `statistical__I_Min` | 24.4 | 0/5 |
| 10 | `spectral__Q_Spectral distance` | 19.2 | 2/5 | `spectral__Q_Max power spectrum` | 25.4 | 2/5 |

### Comparación de los selectores

El F1 se resume como media ± desviación estándar de los cinco folds externos. Para la tabla compacta se toma, por tarea, modelo y selector, su mejor ventana; la tabla completa por selector, tarea, ventana y modelo está en `Data/resultados/nested_cv/comparacion_selectores_desempeno.csv`.

#### Mejor resultado observado en la ablación por tarea

Se muestra el máximo F1 macro medio del barrido para cada tarea, junto con su selector, modelo y ventana. Es una comparación exploratoria sobre las ventanas y modelos evaluados.

| Tarea | Selector | Modelo | Ventana (muestras) | F1 macro (media ± DE) |
|---|---|---|---:|---:|
| Fuente (DFB vs USPL) | chi2 | XGBoost | 327 680 | 0,992 ± 0,012 |
| Distancia multiclase (0, 2, 20, 40 km) | anova | KNN | 327 680 | 0,804 ± 0,044 |
| One-vs-all: 0 km vs resto | mutual_info | XGBoost | 131 072 | 0,919 ± 0,032 |
| One-vs-all: 2 km vs resto | chi2 | SVM | 262 144 | 0,954 ± 0,014 |
| One-vs-all: 20 km vs resto | mutual_info | XGBoost | 262 144 | 0,736 ± 0,024 |
| One-vs-all: 40 km vs resto | chi2 | XGBoost | 327 680 | 0,865 ± 0,057 |

Las curvas completas de todos los modelos y tamaños de ventana se muestran por separado para cada selector:

![Nested CV con ANOVA F](../Data/resultados/nested_cv/figuras/desempeno_nested_cv_ventanas.svg)

![Nested CV con chi²](../Data/resultados/nested_cv/figuras/desempeno_nested_cv_ventanas_chi2.svg)

![Nested CV con información mutua](../Data/resultados/nested_cv/figuras/desempeno_nested_cv_ventanas_mutual_info.svg)

La frecuencia y rango de selección por feature están en [`comparacion_selectores_estabilidad.csv`](../Data/resultados/nested_cv/comparacion_selectores_estabilidad.csv); los solapamientos Jaccard por fold, en [`comparacion_selectores_solapamiento.csv`](../Data/resultados/nested_cv/comparacion_selectores_solapamiento.csv); y el detalle de cada fold y feature seleccionada, en [`comparacion_selectores_features_outer_fold.csv`](../Data/resultados/nested_cv/comparacion_selectores_features_outer_fold.csv). La selección se calcula en los mismos folds externos y usa el pipeline de imputación, varianza y función de puntuación configurado para cada método.

#### Fuente (DFB vs USPL)

| Modelo | ANOVA F: F1 ± DE; exactitud ± DE (ventana) | Chi²: F1 ± DE; exactitud ± DE (ventana) | Información mutua: F1 ± DE; exactitud ± DE (ventana) |
|---|---|---|---|
| XGBoost | 0,988 ± 0,012; 0,989 ± 0,012 (N=327 680) | 0,992 ± 0,012; 0,993 ± 0,012 (N=327 680) | 0,990 ± 0,012; 0,991 ± 0,011 (N=327 680) |
| SVM | 0,983 ± 0,008; 0,984 ± 0,008 (N=327 680) | 0,981 ± 0,018; 0,982 ± 0,017 (N=131 072) | 0,988 ± 0,008; 0,989 ± 0,008 (N=262 144) |
| DT | 0,960 ± 0,011; 0,962 ± 0,010 (N=131 072) | 0,952 ± 0,023; 0,955 ± 0,021 (N=262 144) | 0,962 ± 0,015; 0,964 ± 0,014 (N=131 072) |
| MLP | 0,950 ± 0,036; 0,953 ± 0,034 (N=327 680) | 0,944 ± 0,035; 0,947 ± 0,033 (N=262 144) | 0,961 ± 0,007; 0,964 ± 0,007 (N=131 072) |
| KNN | 0,943 ± 0,020; 0,947 ± 0,018 (N=327 680) | 0,951 ± 0,012; 0,955 ± 0,011 (N=327 680) | 0,950 ± 0,019; 0,953 ± 0,017 (N=327 680) |

Desempeño completo por ventana y modelo para Fuente (DFB vs USPL) (F1 macro medio ± DE; exactitud media ± DE):

| Ventana (muestras) | Modelo | ANOVA F1 | ANOVA exactitud | Chi² F1 | Chi² exactitud | Información mutua F1 | Información mutua exactitud |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 024 | XGBoost | 0,705 ± 0,055 | 0,737 ± 0,052 | 0,701 ± 0,060 | 0,735 ± 0,053 | 0,703 ± 0,040 | 0,742 ± 0,034 |
| 1 024 | SVM | 0,708 ± 0,074 | 0,726 ± 0,077 | 0,703 ± 0,073 | 0,722 ± 0,074 | 0,702 ± 0,062 | 0,719 ± 0,066 |
| 1 024 | DT | 0,625 ± 0,044 | 0,639 ± 0,052 | 0,603 ± 0,041 | 0,619 ± 0,046 | 0,653 ± 0,070 | 0,673 ± 0,076 |
| 1 024 | MLP | 0,659 ± 0,060 | 0,688 ± 0,062 | 0,589 ± 0,108 | 0,621 ± 0,095 | 0,633 ± 0,061 | 0,662 ± 0,067 |
| 1 024 | KNN | 0,667 ± 0,039 | 0,712 ± 0,045 | 0,662 ± 0,054 | 0,715 ± 0,048 | 0,708 ± 0,047 | 0,751 ± 0,039 |
| 4 096 | XGBoost | 0,781 ± 0,035 | 0,799 ± 0,032 | 0,756 ± 0,028 | 0,777 ± 0,026 | 0,835 ± 0,045 | 0,849 ± 0,041 |
| 4 096 | SVM | 0,782 ± 0,030 | 0,795 ± 0,025 | 0,770 ± 0,033 | 0,782 ± 0,033 | 0,776 ± 0,035 | 0,791 ± 0,032 |
| 4 096 | DT | 0,671 ± 0,020 | 0,686 ± 0,021 | 0,701 ± 0,058 | 0,715 ± 0,054 | 0,732 ± 0,025 | 0,744 ± 0,021 |
| 4 096 | MLP | 0,710 ± 0,036 | 0,735 ± 0,030 | 0,720 ± 0,053 | 0,744 ± 0,051 | 0,740 ± 0,056 | 0,764 ± 0,052 |
| 4 096 | KNN | 0,729 ± 0,031 | 0,769 ± 0,024 | 0,719 ± 0,038 | 0,764 ± 0,030 | 0,738 ± 0,023 | 0,784 ± 0,017 |
| 16 384 | XGBoost | 0,890 ± 0,044 | 0,897 ± 0,043 | 0,888 ± 0,033 | 0,895 ± 0,033 | 0,922 ± 0,024 | 0,927 ± 0,023 |
| 16 384 | SVM | 0,916 ± 0,043 | 0,920 ± 0,041 | 0,907 ± 0,028 | 0,911 ± 0,027 | 0,908 ± 0,026 | 0,913 ± 0,025 |
| 16 384 | DT | 0,807 ± 0,023 | 0,815 ± 0,024 | 0,781 ± 0,060 | 0,793 ± 0,054 | 0,859 ± 0,053 | 0,866 ± 0,051 |
| 16 384 | MLP | 0,814 ± 0,057 | 0,826 ± 0,052 | 0,826 ± 0,047 | 0,835 ± 0,045 | 0,859 ± 0,069 | 0,866 ± 0,067 |
| 16 384 | KNN | 0,851 ± 0,020 | 0,864 ± 0,017 | 0,855 ± 0,040 | 0,868 ± 0,034 | 0,858 ± 0,034 | 0,873 ± 0,029 |
| 65 536 | XGBoost | 0,965 ± 0,013 | 0,967 ± 0,012 | 0,969 ± 0,019 | 0,971 ± 0,017 | 0,969 ± 0,008 | 0,971 ± 0,008 |
| 65 536 | SVM | 0,973 ± 0,017 | 0,975 ± 0,016 | 0,956 ± 0,026 | 0,958 ± 0,025 | 0,963 ± 0,016 | 0,965 ± 0,015 |
| 65 536 | DT | 0,939 ± 0,021 | 0,942 ± 0,020 | 0,931 ± 0,017 | 0,935 ± 0,016 | 0,927 ± 0,021 | 0,931 ± 0,019 |
| 65 536 | MLP | 0,920 ± 0,014 | 0,924 ± 0,015 | 0,919 ± 0,024 | 0,924 ± 0,022 | 0,932 ± 0,025 | 0,935 ± 0,025 |
| 65 536 | KNN | 0,935 ± 0,027 | 0,940 ± 0,025 | 0,912 ± 0,031 | 0,918 ± 0,029 | 0,929 ± 0,024 | 0,935 ± 0,021 |
| 131 072 | XGBoost | 0,975 ± 0,022 | 0,976 ± 0,021 | 0,973 ± 0,021 | 0,975 ± 0,020 | 0,981 ± 0,025 | 0,982 ± 0,023 |
| 131 072 | SVM | 0,967 ± 0,020 | 0,969 ± 0,019 | 0,981 ± 0,018 | 0,982 ± 0,017 | 0,985 ± 0,015 | 0,985 ± 0,014 |
| 131 072 | DT | 0,960 ± 0,011 | 0,962 ± 0,010 | 0,949 ± 0,027 | 0,951 ± 0,026 | 0,962 ± 0,015 | 0,964 ± 0,014 |
| 131 072 | MLP | 0,934 ± 0,038 | 0,938 ± 0,035 | 0,916 ± 0,025 | 0,920 ± 0,024 | 0,961 ± 0,007 | 0,964 ± 0,007 |
| 131 072 | KNN | 0,934 ± 0,036 | 0,940 ± 0,032 | 0,924 ± 0,022 | 0,929 ± 0,020 | 0,939 ± 0,013 | 0,944 ± 0,012 |
| 262 144 | XGBoost | 0,983 ± 0,016 | 0,984 ± 0,015 | 0,983 ± 0,016 | 0,984 ± 0,015 | 0,985 ± 0,009 | 0,985 ± 0,008 |
| 262 144 | SVM | 0,977 ± 0,016 | 0,978 ± 0,015 | 0,965 ± 0,015 | 0,967 ± 0,014 | 0,988 ± 0,008 | 0,989 ± 0,008 |
| 262 144 | DT | 0,952 ± 0,026 | 0,955 ± 0,025 | 0,952 ± 0,023 | 0,955 ± 0,021 | 0,948 ± 0,031 | 0,951 ± 0,029 |
| 262 144 | MLP | 0,913 ± 0,031 | 0,918 ± 0,029 | 0,944 ± 0,035 | 0,947 ± 0,033 | 0,951 ± 0,041 | 0,953 ± 0,039 |
| 262 144 | KNN | 0,939 ± 0,026 | 0,944 ± 0,024 | 0,949 ± 0,023 | 0,953 ± 0,021 | 0,945 ± 0,016 | 0,949 ± 0,015 |
| 327 680 | XGBoost | 0,988 ± 0,012 | 0,989 ± 0,012 | 0,992 ± 0,012 | 0,993 ± 0,012 | 0,990 ± 0,012 | 0,991 ± 0,011 |
| 327 680 | SVM | 0,983 ± 0,008 | 0,984 ± 0,008 | 0,979 ± 0,008 | 0,980 ± 0,008 | 0,977 ± 0,020 | 0,978 ± 0,019 |
| 327 680 | DT | 0,944 ± 0,019 | 0,947 ± 0,018 | 0,935 ± 0,016 | 0,938 ± 0,015 | 0,960 ± 0,013 | 0,962 ± 0,012 |
| 327 680 | MLP | 0,950 ± 0,036 | 0,953 ± 0,034 | 0,942 ± 0,026 | 0,946 ± 0,025 | 0,930 ± 0,037 | 0,935 ± 0,034 |
| 327 680 | KNN | 0,943 ± 0,020 | 0,947 ± 0,018 | 0,951 ± 0,012 | 0,955 ± 0,011 | 0,950 ± 0,019 | 0,953 ± 0,017 |

Solapamiento de features en la ventana de referencia de XGBoost con ANOVA (327 680 muestras):

| Par de selectores | Jaccard medio ± DE | Features compartidas (media) |
|---|---:|---:|
| anova vs chi2 | 0.875 ± 0.027 | 67.2 |
| anova vs mutual_info | 0.611 ± 0.028 | 54.6 |
| chi2 vs mutual_info | 0.602 ± 0.056 | 54.0 |

Features seleccionadas por los tres métodos: 53.0 ± 1.6 por fold externo; presentes en los cinco folds: `spectral__I_Fundamental frequency`, `spectral__I_LPCC_1`, `spectral__I_LPCC_11`, `spectral__I_Max power spectrum`, `spectral__I_Spectral distance`, `spectral__I_Spectral entropy`, `spectral__I_Spectral variation`, `spectral__Q_Fundamental frequency`, `spectral__Q_LPCC_1`, `spectral__Q_LPCC_11`, `spectral__Q_Max power spectrum`, `spectral__Q_Spectral distance`, `spectral__Q_Spectral entropy`, `spectral__Q_Spectral variation`, `statistical__I_Absolute energy`, `statistical__I_Average power`, `statistical__I_ECDF Percentile_0`, `statistical__I_ECDF Percentile_1`, `statistical__I_Entropy`, `statistical__I_Interquartile range`, `statistical__I_Kurtosis`, `statistical__I_Mean absolute deviation`, `statistical__I_Median absolute deviation`, `statistical__I_Root mean square`, `statistical__I_Standard deviation`, `statistical__I_Variance`, `statistical__Q_Absolute energy`, `statistical__Q_Average power`, `statistical__Q_ECDF Percentile_0`, `statistical__Q_ECDF Percentile_1`, `statistical__Q_Entropy`, `statistical__Q_Interquartile range`, `statistical__Q_Kurtosis`, `statistical__Q_Mean absolute deviation`, `statistical__Q_Median absolute deviation`, `statistical__Q_Root mean square`, `statistical__Q_Standard deviation`, `statistical__Q_Variance`, `temporal__I_Area under the curve`, `temporal__I_Mean absolute diff`, `temporal__I_Positive turning points`, `temporal__I_Signal distance`, `temporal__I_Sum absolute diff`, `temporal__I_Zero crossing rate`, `temporal__Q_Area under the curve`, `temporal__Q_Negative turning points`, `temporal__Q_Positive turning points`, `temporal__Q_Signal distance`, `temporal__Q_Zero crossing rate`


Features más persistentes entre folds externos en esa misma ventana (seleccionadas en al menos 4/5 folds):
- **anova:** `spectral__Q_LPCC_11` (5/5), `spectral__Q_LPCC_1` (5/5), `temporal__Q_Positive turning points` (5/5), `temporal__I_Positive turning points` (5/5), `temporal__I_Negative turning points` (5/5)
- **chi2:** `spectral__Q_Fundamental frequency` (5/5), `spectral__I_Fundamental frequency` (5/5), `spectral__I_Max power spectrum` (5/5), `spectral__Q_Max power spectrum` (5/5), `spectral__I_Spectral entropy` (5/5)
- **mutual_info:** `spectral__I_Max power spectrum` (5/5), `spectral__Q_Max power spectrum` (5/5), `spectral__I_Fundamental frequency` (5/5), `spectral__Q_Fundamental frequency` (5/5), `statistical__I_Kurtosis` (5/5)

#### Distancia multiclase (0, 2, 20, 40 km)

| Modelo | ANOVA F: F1 ± DE; exactitud ± DE (ventana) | Chi²: F1 ± DE; exactitud ± DE (ventana) | Información mutua: F1 ± DE; exactitud ± DE (ventana) |
|---|---|---|---|
| XGBoost | 0,797 ± 0,009; 0,817 ± 0,014 (N=131 072) | 0,782 ± 0,018; 0,800 ± 0,013 (N=327 680) | 0,802 ± 0,014; 0,822 ± 0,010 (N=327 680) |
| SVM | 0,723 ± 0,042; 0,742 ± 0,040 (N=65 536) | 0,704 ± 0,048; 0,724 ± 0,045 (N=131 072) | 0,753 ± 0,024; 0,773 ± 0,025 (N=131 072) |
| DT | 0,691 ± 0,047; 0,713 ± 0,043 (N=131 072) | 0,692 ± 0,042; 0,710 ± 0,034 (N=131 072) | 0,716 ± 0,048; 0,733 ± 0,043 (N=131 072) |
| MLP | 0,665 ± 0,074; 0,699 ± 0,064 (N=131 072) | 0,645 ± 0,044; 0,681 ± 0,038 (N=131 072) | 0,713 ± 0,037; 0,748 ± 0,037 (N=262 144) |
| KNN | 0,804 ± 0,044; 0,817 ± 0,043 (N=327 680) | 0,792 ± 0,032; 0,804 ± 0,033 (N=262 144) | 0,767 ± 0,047; 0,782 ± 0,047 (N=131 072) |

Desempeño completo por ventana y modelo para Distancia multiclase (0, 2, 20, 40 km) (F1 macro medio ± DE; exactitud media ± DE):

| Ventana (muestras) | Modelo | ANOVA F1 | ANOVA exactitud | Chi² F1 | Chi² exactitud | Información mutua F1 | Información mutua exactitud |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 024 | XGBoost | 0,360 ± 0,032 | 0,385 ± 0,027 | 0,353 ± 0,026 | 0,381 ± 0,021 | 0,362 ± 0,028 | 0,388 ± 0,038 |
| 1 024 | SVM | 0,332 ± 0,056 | 0,352 ± 0,066 | 0,351 ± 0,037 | 0,372 ± 0,045 | 0,337 ± 0,028 | 0,361 ± 0,037 |
| 1 024 | DT | 0,304 ± 0,037 | 0,320 ± 0,040 | 0,318 ± 0,049 | 0,332 ± 0,049 | 0,341 ± 0,025 | 0,348 ± 0,020 |
| 1 024 | MLP | 0,313 ± 0,009 | 0,356 ± 0,010 | 0,328 ± 0,044 | 0,361 ± 0,041 | 0,311 ± 0,045 | 0,339 ± 0,041 |
| 1 024 | KNN | 0,350 ± 0,035 | 0,379 ± 0,046 | 0,350 ± 0,025 | 0,394 ± 0,025 | 0,348 ± 0,028 | 0,383 ± 0,033 |
| 4 096 | XGBoost | 0,419 ± 0,042 | 0,457 ± 0,043 | 0,400 ± 0,033 | 0,434 ± 0,032 | 0,398 ± 0,027 | 0,434 ± 0,022 |
| 4 096 | SVM | 0,394 ± 0,015 | 0,412 ± 0,024 | 0,392 ± 0,031 | 0,412 ± 0,032 | 0,386 ± 0,052 | 0,408 ± 0,045 |
| 4 096 | DT | 0,372 ± 0,046 | 0,379 ± 0,048 | 0,322 ± 0,033 | 0,325 ± 0,033 | 0,347 ± 0,037 | 0,359 ± 0,042 |
| 4 096 | MLP | 0,384 ± 0,040 | 0,417 ± 0,044 | 0,354 ± 0,044 | 0,397 ± 0,039 | 0,353 ± 0,034 | 0,390 ± 0,042 |
| 4 096 | KNN | 0,441 ± 0,034 | 0,457 ± 0,038 | 0,435 ± 0,028 | 0,454 ± 0,011 | 0,408 ± 0,055 | 0,432 ± 0,048 |
| 16 384 | XGBoost | 0,567 ± 0,056 | 0,608 ± 0,056 | 0,549 ± 0,055 | 0,583 ± 0,060 | 0,556 ± 0,052 | 0,599 ± 0,054 |
| 16 384 | SVM | 0,512 ± 0,035 | 0,535 ± 0,033 | 0,492 ± 0,048 | 0,517 ± 0,042 | 0,515 ± 0,060 | 0,532 ± 0,058 |
| 16 384 | DT | 0,502 ± 0,077 | 0,501 ± 0,076 | 0,521 ± 0,045 | 0,528 ± 0,054 | 0,482 ± 0,055 | 0,492 ± 0,050 |
| 16 384 | MLP | 0,490 ± 0,037 | 0,524 ± 0,023 | 0,407 ± 0,062 | 0,447 ± 0,064 | 0,486 ± 0,039 | 0,519 ± 0,042 |
| 16 384 | KNN | 0,580 ± 0,052 | 0,595 ± 0,057 | 0,550 ± 0,025 | 0,572 ± 0,029 | 0,535 ± 0,031 | 0,552 ± 0,036 |
| 65 536 | XGBoost | 0,758 ± 0,045 | 0,784 ± 0,039 | 0,746 ± 0,038 | 0,771 ± 0,032 | 0,763 ± 0,021 | 0,788 ± 0,019 |
| 65 536 | SVM | 0,723 ± 0,042 | 0,742 ± 0,040 | 0,686 ± 0,042 | 0,712 ± 0,035 | 0,746 ± 0,047 | 0,768 ± 0,039 |
| 65 536 | DT | 0,691 ± 0,036 | 0,706 ± 0,035 | 0,679 ± 0,038 | 0,691 ± 0,038 | 0,686 ± 0,074 | 0,702 ± 0,078 |
| 65 536 | MLP | 0,642 ± 0,048 | 0,673 ± 0,046 | 0,628 ± 0,038 | 0,661 ± 0,028 | 0,706 ± 0,055 | 0,739 ± 0,042 |
| 65 536 | KNN | 0,797 ± 0,057 | 0,806 ± 0,053 | 0,728 ± 0,020 | 0,737 ± 0,024 | 0,728 ± 0,058 | 0,744 ± 0,058 |
| 131 072 | XGBoost | 0,797 ± 0,009 | 0,817 ± 0,014 | 0,780 ± 0,036 | 0,802 ± 0,036 | 0,784 ± 0,033 | 0,808 ± 0,027 |
| 131 072 | SVM | 0,721 ± 0,033 | 0,742 ± 0,033 | 0,704 ± 0,048 | 0,724 ± 0,045 | 0,753 ± 0,024 | 0,773 ± 0,025 |
| 131 072 | DT | 0,691 ± 0,047 | 0,713 ± 0,043 | 0,692 ± 0,042 | 0,710 ± 0,034 | 0,716 ± 0,048 | 0,733 ± 0,043 |
| 131 072 | MLP | 0,665 ± 0,074 | 0,699 ± 0,064 | 0,645 ± 0,044 | 0,681 ± 0,038 | 0,675 ± 0,027 | 0,715 ± 0,025 |
| 131 072 | KNN | 0,802 ± 0,032 | 0,811 ± 0,033 | 0,748 ± 0,038 | 0,764 ± 0,037 | 0,767 ± 0,047 | 0,782 ± 0,047 |
| 262 144 | XGBoost | 0,780 ± 0,025 | 0,800 ± 0,021 | 0,778 ± 0,029 | 0,799 ± 0,024 | 0,801 ± 0,021 | 0,818 ± 0,015 |
| 262 144 | SVM | 0,716 ± 0,041 | 0,739 ± 0,033 | 0,693 ± 0,041 | 0,711 ± 0,046 | 0,740 ± 0,049 | 0,760 ± 0,046 |
| 262 144 | DT | 0,642 ± 0,016 | 0,659 ± 0,014 | 0,668 ± 0,044 | 0,679 ± 0,043 | 0,644 ± 0,061 | 0,662 ± 0,061 |
| 262 144 | MLP | 0,642 ± 0,064 | 0,684 ± 0,058 | 0,630 ± 0,033 | 0,663 ± 0,030 | 0,713 ± 0,037 | 0,748 ± 0,037 |
| 262 144 | KNN | 0,798 ± 0,029 | 0,813 ± 0,030 | 0,792 ± 0,032 | 0,804 ± 0,033 | 0,741 ± 0,025 | 0,760 ± 0,018 |
| 327 680 | XGBoost | 0,786 ± 0,034 | 0,806 ± 0,029 | 0,782 ± 0,018 | 0,800 ± 0,013 | 0,802 ± 0,014 | 0,822 ± 0,010 |
| 327 680 | SVM | 0,677 ± 0,040 | 0,695 ± 0,040 | 0,692 ± 0,042 | 0,710 ± 0,043 | 0,705 ± 0,058 | 0,728 ± 0,057 |
| 327 680 | DT | 0,677 ± 0,018 | 0,690 ± 0,021 | 0,646 ± 0,053 | 0,661 ± 0,056 | 0,676 ± 0,066 | 0,693 ± 0,070 |
| 327 680 | MLP | 0,644 ± 0,043 | 0,692 ± 0,038 | 0,642 ± 0,037 | 0,679 ± 0,033 | 0,701 ± 0,033 | 0,733 ± 0,032 |
| 327 680 | KNN | 0,804 ± 0,044 | 0,817 ± 0,043 | 0,789 ± 0,026 | 0,802 ± 0,023 | 0,745 ± 0,018 | 0,762 ± 0,021 |

Solapamiento de features en la ventana de referencia de XGBoost con ANOVA (131 072 muestras):

| Par de selectores | Jaccard medio ± DE | Features compartidas (media) |
|---|---:|---:|
| anova vs chi2 | 0.802 ± 0.025 | 63.2 |
| anova vs mutual_info | 0.736 ± 0.018 | 60.2 |
| chi2 vs mutual_info | 0.671 ± 0.031 | 57.0 |

Features seleccionadas por los tres métodos: 56.2 ± 0.8 por fold externo; presentes en los cinco folds: `spectral__I_Fundamental frequency`, `spectral__I_LPCC_10`, `spectral__I_LPCC_2`, `spectral__I_LPCC_3`, `spectral__I_LPCC_9`, `spectral__I_Max power spectrum`, `spectral__I_Spectral distance`, `spectral__I_Spectral entropy`, `spectral__I_Spectral positive turning points`, `spectral__I_Spectral variation`, `spectral__Q_Fundamental frequency`, `spectral__Q_LPCC_10`, `spectral__Q_LPCC_2`, `spectral__Q_LPCC_3`, `spectral__Q_LPCC_9`, `spectral__Q_Max power spectrum`, `spectral__Q_Spectral distance`, `spectral__Q_Spectral entropy`, `spectral__Q_Spectral positive turning points`, `spectral__Q_Spectral variation`, `statistical__I_Absolute energy`, `statistical__I_Average power`, `statistical__I_ECDF Percentile_0`, `statistical__I_ECDF Percentile_1`, `statistical__I_Entropy`, `statistical__I_Interquartile range`, `statistical__I_Kurtosis`, `statistical__I_Mean absolute deviation`, `statistical__I_Median absolute deviation`, `statistical__I_Root mean square`, `statistical__I_Standard deviation`, `statistical__I_Variance`, `statistical__Q_Absolute energy`, `statistical__Q_Average power`, `statistical__Q_ECDF Percentile_0`, `statistical__Q_ECDF Percentile_1`, `statistical__Q_Entropy`, `statistical__Q_Interquartile range`, `statistical__Q_Kurtosis`, `statistical__Q_Mean absolute deviation`, `statistical__Q_Median absolute deviation`, `statistical__Q_Root mean square`, `statistical__Q_Standard deviation`, `statistical__Q_Variance`, `temporal__I_Area under the curve`, `temporal__I_Negative turning points`, `temporal__I_Positive turning points`, `temporal__I_Signal distance`, `temporal__I_Zero crossing rate`, `temporal__Q_Area under the curve`, `temporal__Q_Signal distance`, `temporal__Q_Zero crossing rate`


Features más persistentes entre folds externos en esa misma ventana (seleccionadas en al menos 4/5 folds):
- **anova:** `spectral__Q_LPCC_10` (5/5), `spectral__Q_LPCC_2` (5/5), `spectral__I_Max power spectrum` (5/5), `spectral__I_LPCC_2` (5/5), `spectral__I_LPCC_10` (5/5)
- **chi2:** `spectral__I_Fundamental frequency` (5/5), `spectral__Q_Fundamental frequency` (5/5), `spectral__I_Max power spectrum` (5/5), `spectral__Q_Max power spectrum` (5/5), `spectral__Q_LPCC_2` (5/5)
- **mutual_info:** `statistical__I_Kurtosis` (5/5), `statistical__Q_Kurtosis` (5/5), `spectral__I_Spectral variation` (5/5), `statistical__I_Interquartile range` (5/5), `statistical__I_Mean absolute deviation` (5/5)

#### One-vs-all: 0 km vs resto

| Modelo | ANOVA F: F1 ± DE; exactitud ± DE (ventana) | Chi²: F1 ± DE; exactitud ± DE (ventana) | Información mutua: F1 ± DE; exactitud ± DE (ventana) |
|---|---|---|---|
| XGBoost | 0,911 ± 0,038; 0,927 ± 0,031 (N=131 072) | 0,895 ± 0,046; 0,915 ± 0,038 (N=131 072) | 0,919 ± 0,032; 0,935 ± 0,026 (N=131 072) |
| SVM | 0,887 ± 0,037; 0,906 ± 0,031 (N=65 536) | 0,862 ± 0,044; 0,887 ± 0,035 (N=262 144) | 0,898 ± 0,035; 0,915 ± 0,030 (N=65 536) |
| DT | 0,857 ± 0,023; 0,878 ± 0,019 (N=65 536) | 0,852 ± 0,020; 0,877 ± 0,016 (N=131 072) | 0,846 ± 0,031; 0,873 ± 0,027 (N=131 072) |
| MLP | 0,833 ± 0,018; 0,866 ± 0,017 (N=65 536) | 0,801 ± 0,047; 0,844 ± 0,039 (N=65 536) | 0,856 ± 0,056; 0,886 ± 0,044 (N=65 536) |
| KNN | 0,902 ± 0,030; 0,922 ± 0,024 (N=65 536) | 0,893 ± 0,024; 0,915 ± 0,019 (N=65 536) | 0,911 ± 0,033; 0,927 ± 0,027 (N=65 536) |

Desempeño completo por ventana y modelo para One-vs-all: 0 km vs resto (F1 macro medio ± DE; exactitud media ± DE):

| Ventana (muestras) | Modelo | ANOVA F1 | ANOVA exactitud | Chi² F1 | Chi² exactitud | Información mutua F1 | Información mutua exactitud |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 024 | XGBoost | 0,546 ± 0,044 | 0,691 ± 0,024 | 0,546 ± 0,045 | 0,699 ± 0,037 | 0,521 ± 0,089 | 0,681 ± 0,048 |
| 1 024 | SVM | 0,535 ± 0,058 | 0,576 ± 0,063 | 0,527 ± 0,024 | 0,572 ± 0,033 | 0,552 ± 0,035 | 0,590 ± 0,045 |
| 1 024 | DT | 0,518 ± 0,054 | 0,579 ± 0,065 | 0,513 ± 0,027 | 0,595 ± 0,017 | 0,533 ± 0,063 | 0,606 ± 0,039 |
| 1 024 | MLP | 0,494 ± 0,038 | 0,663 ± 0,041 | 0,510 ± 0,055 | 0,659 ± 0,036 | 0,466 ± 0,031 | 0,657 ± 0,035 |
| 1 024 | KNN | 0,512 ± 0,061 | 0,673 ± 0,035 | 0,553 ± 0,053 | 0,695 ± 0,037 | 0,544 ± 0,025 | 0,677 ± 0,037 |
| 4 096 | XGBoost | 0,560 ± 0,051 | 0,699 ± 0,049 | 0,581 ± 0,048 | 0,711 ± 0,041 | 0,545 ± 0,047 | 0,691 ± 0,036 |
| 4 096 | SVM | 0,608 ± 0,043 | 0,642 ± 0,046 | 0,599 ± 0,059 | 0,642 ± 0,059 | 0,586 ± 0,053 | 0,635 ± 0,039 |
| 4 096 | DT | 0,580 ± 0,058 | 0,632 ± 0,063 | 0,574 ± 0,056 | 0,632 ± 0,067 | 0,552 ± 0,041 | 0,601 ± 0,067 |
| 4 096 | MLP | 0,589 ± 0,035 | 0,708 ± 0,052 | 0,565 ± 0,040 | 0,691 ± 0,044 | 0,518 ± 0,047 | 0,688 ± 0,044 |
| 4 096 | KNN | 0,583 ± 0,032 | 0,679 ± 0,014 | 0,580 ± 0,045 | 0,684 ± 0,031 | 0,612 ± 0,056 | 0,706 ± 0,045 |
| 16 384 | XGBoost | 0,821 ± 0,046 | 0,858 ± 0,037 | 0,805 ± 0,047 | 0,848 ± 0,037 | 0,810 ± 0,042 | 0,855 ± 0,033 |
| 16 384 | SVM | 0,770 ± 0,048 | 0,815 ± 0,037 | 0,757 ± 0,046 | 0,810 ± 0,036 | 0,768 ± 0,041 | 0,813 ± 0,036 |
| 16 384 | DT | 0,747 ± 0,091 | 0,777 ± 0,086 | 0,751 ± 0,064 | 0,789 ± 0,060 | 0,717 ± 0,056 | 0,755 ± 0,046 |
| 16 384 | MLP | 0,690 ± 0,039 | 0,777 ± 0,024 | 0,667 ± 0,038 | 0,751 ± 0,032 | 0,731 ± 0,025 | 0,799 ± 0,021 |
| 16 384 | KNN | 0,761 ± 0,044 | 0,815 ± 0,032 | 0,744 ± 0,054 | 0,806 ± 0,047 | 0,792 ± 0,039 | 0,837 ± 0,028 |
| 65 536 | XGBoost | 0,884 ± 0,032 | 0,906 ± 0,027 | 0,876 ± 0,014 | 0,900 ± 0,011 | 0,881 ± 0,037 | 0,904 ± 0,029 |
| 65 536 | SVM | 0,887 ± 0,037 | 0,906 ± 0,031 | 0,860 ± 0,036 | 0,884 ± 0,030 | 0,898 ± 0,035 | 0,915 ± 0,030 |
| 65 536 | DT | 0,857 ± 0,023 | 0,878 ± 0,019 | 0,805 ± 0,020 | 0,837 ± 0,019 | 0,832 ± 0,056 | 0,862 ± 0,041 |
| 65 536 | MLP | 0,833 ± 0,018 | 0,866 ± 0,017 | 0,801 ± 0,047 | 0,844 ± 0,039 | 0,856 ± 0,056 | 0,886 ± 0,044 |
| 65 536 | KNN | 0,902 ± 0,030 | 0,922 ± 0,024 | 0,893 ± 0,024 | 0,915 ± 0,019 | 0,911 ± 0,033 | 0,927 ± 0,027 |
| 131 072 | XGBoost | 0,911 ± 0,038 | 0,927 ± 0,031 | 0,895 ± 0,046 | 0,915 ± 0,038 | 0,919 ± 0,032 | 0,935 ± 0,026 |
| 131 072 | SVM | 0,876 ± 0,050 | 0,900 ± 0,041 | 0,840 ± 0,053 | 0,866 ± 0,047 | 0,884 ± 0,032 | 0,902 ± 0,028 |
| 131 072 | DT | 0,844 ± 0,023 | 0,869 ± 0,021 | 0,852 ± 0,020 | 0,877 ± 0,016 | 0,846 ± 0,031 | 0,873 ± 0,027 |
| 131 072 | MLP | 0,804 ± 0,062 | 0,847 ± 0,047 | 0,783 ± 0,058 | 0,829 ± 0,051 | 0,847 ± 0,026 | 0,878 ± 0,021 |
| 131 072 | KNN | 0,885 ± 0,031 | 0,907 ± 0,026 | 0,887 ± 0,040 | 0,909 ± 0,035 | 0,898 ± 0,017 | 0,918 ± 0,016 |
| 262 144 | XGBoost | 0,889 ± 0,032 | 0,911 ± 0,027 | 0,893 ± 0,038 | 0,913 ± 0,032 | 0,887 ± 0,023 | 0,909 ± 0,018 |
| 262 144 | SVM | 0,857 ± 0,049 | 0,882 ± 0,039 | 0,862 ± 0,044 | 0,887 ± 0,035 | 0,884 ± 0,032 | 0,902 ± 0,028 |
| 262 144 | DT | 0,825 ± 0,024 | 0,853 ± 0,023 | 0,842 ± 0,028 | 0,867 ± 0,025 | 0,841 ± 0,032 | 0,866 ± 0,030 |
| 262 144 | MLP | 0,788 ± 0,073 | 0,837 ± 0,048 | 0,778 ± 0,064 | 0,828 ± 0,043 | 0,816 ± 0,078 | 0,851 ± 0,056 |
| 262 144 | KNN | 0,890 ± 0,033 | 0,911 ± 0,026 | 0,887 ± 0,037 | 0,909 ± 0,032 | 0,896 ± 0,037 | 0,918 ± 0,030 |
| 327 680 | XGBoost | 0,885 ± 0,027 | 0,907 ± 0,022 | 0,889 ± 0,035 | 0,911 ± 0,027 | 0,897 ± 0,022 | 0,918 ± 0,017 |
| 327 680 | SVM | 0,844 ± 0,041 | 0,871 ± 0,033 | 0,832 ± 0,036 | 0,862 ± 0,033 | 0,874 ± 0,046 | 0,893 ± 0,041 |
| 327 680 | DT | 0,812 ± 0,062 | 0,837 ± 0,053 | 0,833 ± 0,051 | 0,858 ± 0,042 | 0,818 ± 0,057 | 0,844 ± 0,049 |
| 327 680 | MLP | 0,759 ± 0,058 | 0,817 ± 0,040 | 0,769 ± 0,061 | 0,815 ± 0,048 | 0,830 ± 0,074 | 0,864 ± 0,057 |
| 327 680 | KNN | 0,891 ± 0,021 | 0,913 ± 0,018 | 0,884 ± 0,036 | 0,906 ± 0,031 | 0,893 ± 0,037 | 0,916 ± 0,028 |

Solapamiento de features en la ventana de referencia de XGBoost con ANOVA (131 072 muestras):

| Par de selectores | Jaccard medio ± DE | Features compartidas (media) |
|---|---:|---:|
| anova vs chi2 | 0.794 ± 0.059 | 62.8 |
| anova vs mutual_info | 0.464 ± 0.078 | 44.8 |
| chi2 vs mutual_info | 0.455 ± 0.071 | 44.2 |

Features seleccionadas por los tres métodos: 41.2 ± 4.8 por fold externo; presentes en los cinco folds: `spectral__I_Fundamental frequency`, `spectral__I_LPCC_1`, `spectral__I_LPCC_10`, `spectral__I_LPCC_11`, `spectral__I_LPCC_2`, `spectral__I_Max power spectrum`, `spectral__I_Spectral spread`, `spectral__Q_Fundamental frequency`, `spectral__Q_LPCC_1`, `spectral__Q_LPCC_10`, `spectral__Q_LPCC_11`, `spectral__Q_LPCC_2`, `spectral__Q_LPCC_3`, `spectral__Q_LPCC_9`, `spectral__Q_Max power spectrum`, `statistical__I_Kurtosis`, `statistical__Q_ECDF Percentile_0`, `statistical__Q_Kurtosis`, `temporal__I_Zero crossing rate`, `temporal__Q_Zero crossing rate`


Features más persistentes entre folds externos en esa misma ventana (seleccionadas en al menos 4/5 folds):
- **anova:** `spectral__I_Max power spectrum` (5/5), `spectral__I_Fundamental frequency` (5/5), `spectral__Q_Fundamental frequency` (5/5), `spectral__Q_Max power spectrum` (5/5), `spectral__Q_LPCC_10` (5/5)
- **chi2:** `spectral__I_Fundamental frequency` (5/5), `spectral__Q_Fundamental frequency` (5/5), `spectral__I_Max power spectrum` (5/5), `spectral__Q_Max power spectrum` (5/5), `spectral__Q_LPCC_10` (5/5)
- **mutual_info:** `statistical__I_Kurtosis` (5/5), `statistical__Q_Kurtosis` (5/5), `statistical__Q_Median absolute deviation` (5/5), `statistical__Q_Mean absolute deviation` (5/5), `temporal__Q_Area under the curve` (5/5)

#### One-vs-all: 2 km vs resto

| Modelo | ANOVA F: F1 ± DE; exactitud ± DE (ventana) | Chi²: F1 ± DE; exactitud ± DE (ventana) | Información mutua: F1 ± DE; exactitud ± DE (ventana) |
|---|---|---|---|
| XGBoost | 0,952 ± 0,031; 0,962 ± 0,024 (N=262 144) | 0,951 ± 0,028; 0,960 ± 0,023 (N=131 072) | 0,952 ± 0,025; 0,962 ± 0,020 (N=262 144) |
| SVM | 0,944 ± 0,023; 0,955 ± 0,018 (N=327 680) | 0,954 ± 0,014; 0,962 ± 0,012 (N=262 144) | 0,945 ± 0,024; 0,955 ± 0,019 (N=327 680) |
| DT | 0,898 ± 0,051; 0,915 ± 0,047 (N=327 680) | 0,885 ± 0,051; 0,906 ± 0,041 (N=327 680) | 0,896 ± 0,029; 0,913 ± 0,026 (N=131 072) |
| MLP | 0,935 ± 0,031; 0,947 ± 0,025 (N=327 680) | 0,946 ± 0,031; 0,956 ± 0,025 (N=327 680) | 0,938 ± 0,028; 0,951 ± 0,021 (N=327 680) |
| KNN | 0,945 ± 0,027; 0,956 ± 0,020 (N=262 144) | 0,931 ± 0,019; 0,946 ± 0,014 (N=262 144) | 0,904 ± 0,040; 0,926 ± 0,028 (N=327 680) |

Desempeño completo por ventana y modelo para One-vs-all: 2 km vs resto (F1 macro medio ± DE; exactitud media ± DE):

| Ventana (muestras) | Modelo | ANOVA F1 | ANOVA exactitud | Chi² F1 | Chi² exactitud | Información mutua F1 | Información mutua exactitud |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 024 | XGBoost | 0,587 ± 0,050 | 0,702 ± 0,038 | 0,576 ± 0,042 | 0,699 ± 0,045 | 0,579 ± 0,057 | 0,704 ± 0,042 |
| 1 024 | SVM | 0,631 ± 0,036 | 0,662 ± 0,042 | 0,631 ± 0,021 | 0,662 ± 0,018 | 0,636 ± 0,031 | 0,664 ± 0,033 |
| 1 024 | DT | 0,558 ± 0,063 | 0,615 ± 0,057 | 0,541 ± 0,064 | 0,601 ± 0,068 | 0,544 ± 0,071 | 0,588 ± 0,051 |
| 1 024 | MLP | 0,541 ± 0,079 | 0,679 ± 0,023 | 0,571 ± 0,009 | 0,701 ± 0,024 | 0,556 ± 0,044 | 0,695 ± 0,015 |
| 1 024 | KNN | 0,598 ± 0,051 | 0,701 ± 0,037 | 0,615 ± 0,026 | 0,717 ± 0,011 | 0,607 ± 0,038 | 0,710 ± 0,028 |
| 4 096 | XGBoost | 0,666 ± 0,054 | 0,757 ± 0,027 | 0,659 ± 0,037 | 0,751 ± 0,018 | 0,641 ± 0,057 | 0,748 ± 0,033 |
| 4 096 | SVM | 0,652 ± 0,019 | 0,695 ± 0,035 | 0,659 ± 0,038 | 0,702 ± 0,023 | 0,645 ± 0,042 | 0,688 ± 0,035 |
| 4 096 | DT | 0,586 ± 0,044 | 0,642 ± 0,024 | 0,549 ± 0,057 | 0,590 ± 0,033 | 0,564 ± 0,051 | 0,608 ± 0,026 |
| 4 096 | MLP | 0,606 ± 0,054 | 0,733 ± 0,034 | 0,629 ± 0,049 | 0,731 ± 0,023 | 0,587 ± 0,095 | 0,717 ± 0,034 |
| 4 096 | KNN | 0,611 ± 0,065 | 0,724 ± 0,038 | 0,660 ± 0,046 | 0,744 ± 0,039 | 0,615 ± 0,064 | 0,730 ± 0,024 |
| 16 384 | XGBoost | 0,709 ± 0,060 | 0,780 ± 0,027 | 0,735 ± 0,065 | 0,800 ± 0,032 | 0,731 ± 0,045 | 0,790 ± 0,035 |
| 16 384 | SVM | 0,718 ± 0,023 | 0,753 ± 0,017 | 0,713 ± 0,036 | 0,739 ± 0,032 | 0,686 ± 0,048 | 0,717 ± 0,041 |
| 16 384 | DT | 0,641 ± 0,045 | 0,699 ± 0,054 | 0,669 ± 0,067 | 0,715 ± 0,055 | 0,709 ± 0,051 | 0,748 ± 0,067 |
| 16 384 | MLP | 0,669 ± 0,099 | 0,748 ± 0,042 | 0,703 ± 0,072 | 0,775 ± 0,046 | 0,679 ± 0,045 | 0,762 ± 0,033 |
| 16 384 | KNN | 0,731 ± 0,048 | 0,795 ± 0,026 | 0,740 ± 0,028 | 0,804 ± 0,014 | 0,700 ± 0,048 | 0,775 ± 0,019 |
| 65 536 | XGBoost | 0,927 ± 0,040 | 0,942 ± 0,030 | 0,921 ± 0,028 | 0,937 ± 0,022 | 0,923 ± 0,025 | 0,938 ± 0,019 |
| 65 536 | SVM | 0,916 ± 0,019 | 0,931 ± 0,014 | 0,907 ± 0,013 | 0,924 ± 0,010 | 0,917 ± 0,021 | 0,931 ± 0,017 |
| 65 536 | DT | 0,890 ± 0,029 | 0,907 ± 0,023 | 0,877 ± 0,026 | 0,898 ± 0,021 | 0,880 ± 0,034 | 0,900 ± 0,031 |
| 65 536 | MLP | 0,903 ± 0,031 | 0,924 ± 0,023 | 0,906 ± 0,038 | 0,926 ± 0,027 | 0,883 ± 0,034 | 0,908 ± 0,028 |
| 65 536 | KNN | 0,880 ± 0,045 | 0,906 ± 0,031 | 0,840 ± 0,045 | 0,878 ± 0,032 | 0,860 ± 0,025 | 0,891 ± 0,017 |
| 131 072 | XGBoost | 0,945 ± 0,022 | 0,956 ± 0,017 | 0,951 ± 0,028 | 0,960 ± 0,023 | 0,948 ± 0,027 | 0,958 ± 0,022 |
| 131 072 | SVM | 0,943 ± 0,035 | 0,953 ± 0,030 | 0,939 ± 0,021 | 0,949 ± 0,017 | 0,915 ± 0,035 | 0,929 ± 0,028 |
| 131 072 | DT | 0,878 ± 0,032 | 0,898 ± 0,026 | 0,879 ± 0,025 | 0,898 ± 0,022 | 0,896 ± 0,029 | 0,913 ± 0,026 |
| 131 072 | MLP | 0,923 ± 0,035 | 0,940 ± 0,026 | 0,897 ± 0,067 | 0,922 ± 0,044 | 0,904 ± 0,046 | 0,926 ± 0,032 |
| 131 072 | KNN | 0,940 ± 0,024 | 0,953 ± 0,019 | 0,900 ± 0,035 | 0,920 ± 0,027 | 0,892 ± 0,038 | 0,915 ± 0,029 |
| 262 144 | XGBoost | 0,952 ± 0,031 | 0,962 ± 0,024 | 0,936 ± 0,027 | 0,949 ± 0,021 | 0,952 ± 0,025 | 0,962 ± 0,020 |
| 262 144 | SVM | 0,938 ± 0,041 | 0,949 ± 0,034 | 0,954 ± 0,014 | 0,962 ± 0,012 | 0,927 ± 0,039 | 0,940 ± 0,033 |
| 262 144 | DT | 0,880 ± 0,031 | 0,900 ± 0,026 | 0,873 ± 0,028 | 0,895 ± 0,023 | 0,895 ± 0,024 | 0,913 ± 0,021 |
| 262 144 | MLP | 0,921 ± 0,050 | 0,937 ± 0,039 | 0,917 ± 0,045 | 0,931 ± 0,038 | 0,904 ± 0,061 | 0,920 ± 0,050 |
| 262 144 | KNN | 0,945 ± 0,027 | 0,956 ± 0,020 | 0,931 ± 0,019 | 0,946 ± 0,014 | 0,898 ± 0,034 | 0,920 ± 0,025 |
| 327 680 | XGBoost | 0,948 ± 0,027 | 0,958 ± 0,021 | 0,937 ± 0,028 | 0,949 ± 0,023 | 0,946 ± 0,020 | 0,956 ± 0,016 |
| 327 680 | SVM | 0,944 ± 0,023 | 0,955 ± 0,018 | 0,949 ± 0,036 | 0,958 ± 0,029 | 0,945 ± 0,024 | 0,955 ± 0,019 |
| 327 680 | DT | 0,898 ± 0,051 | 0,915 ± 0,047 | 0,885 ± 0,051 | 0,906 ± 0,041 | 0,884 ± 0,049 | 0,902 ± 0,043 |
| 327 680 | MLP | 0,935 ± 0,031 | 0,947 ± 0,025 | 0,946 ± 0,031 | 0,956 ± 0,025 | 0,938 ± 0,028 | 0,951 ± 0,021 |
| 327 680 | KNN | 0,941 ± 0,022 | 0,953 ± 0,016 | 0,923 ± 0,039 | 0,940 ± 0,029 | 0,904 ± 0,040 | 0,926 ± 0,028 |

Solapamiento de features en la ventana de referencia de XGBoost con ANOVA (262 144 muestras):

| Par de selectores | Jaccard medio ± DE | Features compartidas (media) |
|---|---:|---:|
| anova vs chi2 | 0.791 ± 0.020 | 63.6 |
| anova vs mutual_info | 0.703 ± 0.034 | 59.4 |
| chi2 vs mutual_info | 0.618 ± 0.013 | 55.0 |

Features seleccionadas por los tres métodos: 52.8 ± 1.5 por fold externo; presentes en los cinco folds: `spectral__I_Fundamental frequency`, `spectral__I_LPCC_10`, `spectral__I_LPCC_2`, `spectral__I_LPCC_3`, `spectral__I_LPCC_9`, `spectral__I_Max power spectrum`, `spectral__I_Spectral entropy`, `spectral__I_Spectral variation`, `spectral__Q_Fundamental frequency`, `spectral__Q_LPCC_10`, `spectral__Q_LPCC_2`, `spectral__Q_LPCC_3`, `spectral__Q_LPCC_9`, `spectral__Q_Max power spectrum`, `spectral__Q_Spectral distance`, `spectral__Q_Spectral entropy`, `spectral__Q_Spectral skewness`, `spectral__Q_Spectral variation`, `statistical__I_Absolute energy`, `statistical__I_Average power`, `statistical__I_ECDF Percentile_0`, `statistical__I_ECDF Percentile_1`, `statistical__I_Interquartile range`, `statistical__I_Kurtosis`, `statistical__I_Mean absolute deviation`, `statistical__I_Median absolute deviation`, `statistical__I_Root mean square`, `statistical__I_Standard deviation`, `statistical__I_Variance`, `statistical__Q_Absolute energy`, `statistical__Q_Average power`, `statistical__Q_ECDF Percentile_0`, `statistical__Q_ECDF Percentile_1`, `statistical__Q_Interquartile range`, `statistical__Q_Kurtosis`, `statistical__Q_Mean absolute deviation`, `statistical__Q_Median absolute deviation`, `statistical__Q_Root mean square`, `statistical__Q_Standard deviation`, `statistical__Q_Variance`, `temporal__I_Area under the curve`, `temporal__I_Signal distance`, `temporal__Q_Area under the curve`, `temporal__Q_Signal distance`


Features más persistentes entre folds externos en esa misma ventana (seleccionadas en al menos 4/5 folds):
- **anova:** `spectral__Q_LPCC_10` (5/5), `spectral__Q_LPCC_2` (5/5), `spectral__I_LPCC_10` (5/5), `spectral__I_LPCC_2` (5/5), `spectral__Q_LPCC_3` (5/5)
- **chi2:** `spectral__Q_LPCC_2` (5/5), `spectral__Q_Fundamental frequency` (5/5), `spectral__Q_LPCC_10` (5/5), `spectral__I_Fundamental frequency` (5/5), `spectral__I_LPCC_2` (5/5)
- **mutual_info:** `statistical__I_Kurtosis` (5/5), `statistical__Q_Kurtosis` (5/5), `spectral__I_Spectral entropy` (5/5), `spectral__Q_LPCC_10` (5/5), `spectral__I_LPCC_10` (5/5)

#### One-vs-all: 20 km vs resto

| Modelo | ANOVA F: F1 ± DE; exactitud ± DE (ventana) | Chi²: F1 ± DE; exactitud ± DE (ventana) | Información mutua: F1 ± DE; exactitud ± DE (ventana) |
|---|---|---|---|
| XGBoost | 0,659 ± 0,021; 0,828 ± 0,017 (N=262 144) | 0,689 ± 0,052; 0,838 ± 0,023 (N=262 144) | 0,736 ± 0,024; 0,862 ± 0,018 (N=262 144) |
| SVM | 0,631 ± 0,031; 0,740 ± 0,037 (N=262 144) | 0,646 ± 0,056; 0,759 ± 0,034 (N=65 536) | 0,715 ± 0,049; 0,797 ± 0,043 (N=262 144) |
| DT | 0,624 ± 0,061; 0,717 ± 0,083 (N=327 680) | 0,676 ± 0,051; 0,766 ± 0,054 (N=262 144) | 0,645 ± 0,070; 0,762 ± 0,056 (N=131 072) |
| MLP | 0,531 ± 0,058; 0,789 ± 0,034 (N=327 680) | 0,541 ± 0,050; 0,784 ± 0,019 (N=262 144) | 0,632 ± 0,126; 0,817 ± 0,045 (N=262 144) |
| KNN | 0,700 ± 0,044; 0,824 ± 0,033 (N=131 072) | 0,729 ± 0,063; 0,835 ± 0,041 (N=262 144) | 0,727 ± 0,023; 0,840 ± 0,019 (N=131 072) |

Desempeño completo por ventana y modelo para One-vs-all: 20 km vs resto (F1 macro medio ± DE; exactitud media ± DE):

| Ventana (muestras) | Modelo | ANOVA F1 | ANOVA exactitud | Chi² F1 | Chi² exactitud | Información mutua F1 | Información mutua exactitud |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 024 | XGBoost | 0,466 ± 0,040 | 0,773 ± 0,027 | 0,452 ± 0,048 | 0,760 ± 0,019 | 0,499 ± 0,056 | 0,790 ± 0,019 |
| 1 024 | SVM | 0,503 ± 0,028 | 0,601 ± 0,060 | 0,493 ± 0,029 | 0,601 ± 0,034 | 0,516 ± 0,048 | 0,639 ± 0,060 |
| 1 024 | DT | 0,485 ± 0,050 | 0,632 ± 0,065 | 0,507 ± 0,062 | 0,653 ± 0,049 | 0,475 ± 0,056 | 0,597 ± 0,064 |
| 1 024 | MLP | 0,503 ± 0,005 | 0,755 ± 0,023 | 0,472 ± 0,017 | 0,730 ± 0,049 | 0,473 ± 0,027 | 0,764 ± 0,036 |
| 1 024 | KNN | 0,494 ± 0,060 | 0,746 ± 0,037 | 0,467 ± 0,023 | 0,751 ± 0,023 | 0,512 ± 0,055 | 0,775 ± 0,014 |
| 4 096 | XGBoost | 0,489 ± 0,031 | 0,782 ± 0,012 | 0,493 ± 0,043 | 0,779 ± 0,031 | 0,499 ± 0,032 | 0,775 ± 0,016 |
| 4 096 | SVM | 0,505 ± 0,022 | 0,599 ± 0,056 | 0,516 ± 0,040 | 0,635 ± 0,058 | 0,541 ± 0,048 | 0,661 ± 0,054 |
| 4 096 | DT | 0,467 ± 0,027 | 0,646 ± 0,048 | 0,470 ± 0,046 | 0,615 ± 0,030 | 0,508 ± 0,047 | 0,608 ± 0,059 |
| 4 096 | MLP | 0,487 ± 0,060 | 0,746 ± 0,054 | 0,447 ± 0,033 | 0,764 ± 0,022 | 0,478 ± 0,077 | 0,760 ± 0,047 |
| 4 096 | KNN | 0,564 ± 0,069 | 0,780 ± 0,020 | 0,571 ± 0,076 | 0,789 ± 0,023 | 0,559 ± 0,073 | 0,768 ± 0,028 |
| 16 384 | XGBoost | 0,533 ± 0,033 | 0,795 ± 0,017 | 0,530 ± 0,041 | 0,793 ± 0,020 | 0,543 ± 0,047 | 0,793 ± 0,017 |
| 16 384 | SVM | 0,535 ± 0,029 | 0,619 ± 0,049 | 0,549 ± 0,033 | 0,633 ± 0,041 | 0,537 ± 0,044 | 0,635 ± 0,052 |
| 16 384 | DT | 0,561 ± 0,053 | 0,670 ± 0,082 | 0,587 ± 0,050 | 0,713 ± 0,031 | 0,520 ± 0,064 | 0,648 ± 0,060 |
| 16 384 | MLP | 0,475 ± 0,041 | 0,764 ± 0,020 | 0,490 ± 0,021 | 0,773 ± 0,014 | 0,522 ± 0,040 | 0,753 ± 0,042 |
| 16 384 | KNN | 0,649 ± 0,069 | 0,819 ± 0,017 | 0,626 ± 0,070 | 0,798 ± 0,027 | 0,651 ± 0,058 | 0,813 ± 0,021 |
| 65 536 | XGBoost | 0,573 ± 0,056 | 0,800 ± 0,020 | 0,593 ± 0,068 | 0,809 ± 0,023 | 0,682 ± 0,075 | 0,837 ± 0,029 |
| 65 536 | SVM | 0,606 ± 0,041 | 0,711 ± 0,070 | 0,646 ± 0,056 | 0,759 ± 0,034 | 0,659 ± 0,029 | 0,750 ± 0,016 |
| 65 536 | DT | 0,578 ± 0,036 | 0,681 ± 0,054 | 0,617 ± 0,083 | 0,722 ± 0,064 | 0,636 ± 0,052 | 0,746 ± 0,047 |
| 65 536 | MLP | 0,498 ± 0,050 | 0,757 ± 0,029 | 0,500 ± 0,032 | 0,768 ± 0,038 | 0,506 ± 0,100 | 0,771 ± 0,015 |
| 65 536 | KNN | 0,690 ± 0,048 | 0,824 ± 0,028 | 0,673 ± 0,051 | 0,824 ± 0,015 | 0,716 ± 0,040 | 0,835 ± 0,025 |
| 131 072 | XGBoost | 0,553 ± 0,091 | 0,788 ± 0,029 | 0,654 ± 0,037 | 0,831 ± 0,016 | 0,730 ± 0,035 | 0,862 ± 0,007 |
| 131 072 | SVM | 0,561 ± 0,061 | 0,692 ± 0,043 | 0,608 ± 0,047 | 0,699 ± 0,050 | 0,701 ± 0,051 | 0,782 ± 0,052 |
| 131 072 | DT | 0,576 ± 0,050 | 0,690 ± 0,046 | 0,642 ± 0,033 | 0,735 ± 0,035 | 0,645 ± 0,070 | 0,762 ± 0,056 |
| 131 072 | MLP | 0,486 ± 0,054 | 0,771 ± 0,036 | 0,483 ± 0,049 | 0,750 ± 0,027 | 0,481 ± 0,064 | 0,795 ± 0,011 |
| 131 072 | KNN | 0,700 ± 0,044 | 0,824 ± 0,033 | 0,690 ± 0,062 | 0,826 ± 0,027 | 0,727 ± 0,023 | 0,840 ± 0,019 |
| 262 144 | XGBoost | 0,659 ± 0,021 | 0,828 ± 0,017 | 0,689 ± 0,052 | 0,838 ± 0,023 | 0,736 ± 0,024 | 0,862 ± 0,018 |
| 262 144 | SVM | 0,631 ± 0,031 | 0,740 ± 0,037 | 0,623 ± 0,033 | 0,755 ± 0,031 | 0,715 ± 0,049 | 0,797 ± 0,043 |
| 262 144 | DT | 0,570 ± 0,073 | 0,675 ± 0,079 | 0,676 ± 0,051 | 0,766 ± 0,054 | 0,626 ± 0,043 | 0,764 ± 0,023 |
| 262 144 | MLP | 0,462 ± 0,052 | 0,775 ± 0,027 | 0,541 ± 0,050 | 0,784 ± 0,019 | 0,632 ± 0,126 | 0,817 ± 0,045 |
| 262 144 | KNN | 0,700 ± 0,066 | 0,838 ± 0,029 | 0,729 ± 0,063 | 0,835 ± 0,041 | 0,700 ± 0,022 | 0,831 ± 0,011 |
| 327 680 | XGBoost | 0,595 ± 0,104 | 0,806 ± 0,043 | 0,666 ± 0,124 | 0,844 ± 0,046 | 0,692 ± 0,033 | 0,844 ± 0,021 |
| 327 680 | SVM | 0,599 ± 0,050 | 0,715 ± 0,040 | 0,629 ± 0,074 | 0,728 ± 0,060 | 0,643 ± 0,043 | 0,750 ± 0,037 |
| 327 680 | DT | 0,624 ± 0,061 | 0,717 ± 0,083 | 0,647 ± 0,034 | 0,766 ± 0,015 | 0,634 ± 0,023 | 0,742 ± 0,040 |
| 327 680 | MLP | 0,531 ± 0,058 | 0,789 ± 0,034 | 0,526 ± 0,063 | 0,780 ± 0,018 | 0,515 ± 0,050 | 0,764 ± 0,021 |
| 327 680 | KNN | 0,670 ± 0,030 | 0,811 ± 0,030 | 0,677 ± 0,024 | 0,815 ± 0,008 | 0,709 ± 0,058 | 0,831 ± 0,027 |

Solapamiento de features en la ventana de referencia de XGBoost con ANOVA (262 144 muestras):

| Par de selectores | Jaccard medio ± DE | Features compartidas (media) |
|---|---:|---:|
| anova vs chi2 | 0.780 ± 0.070 | 63.0 |
| anova vs mutual_info | 0.488 ± 0.035 | 47.2 |
| chi2 vs mutual_info | 0.495 ± 0.050 | 47.6 |

Features seleccionadas por los tres métodos: 43.0 ± 5.0 por fold externo; presentes en los cinco folds: `spectral__I_LPCC_3`, `statistical__I_Absolute energy`, `statistical__I_Average power`, `statistical__I_ECDF Percentile_0`, `statistical__I_Entropy`, `statistical__I_Interquartile range`, `statistical__I_Kurtosis`, `statistical__I_Mean absolute deviation`, `statistical__I_Median absolute deviation`, `statistical__I_Root mean square`, `statistical__I_Standard deviation`, `statistical__I_Variance`, `statistical__Q_Absolute energy`, `statistical__Q_Average power`, `statistical__Q_ECDF Percentile_0`, `statistical__Q_Entropy`, `statistical__Q_Interquartile range`, `statistical__Q_Kurtosis`, `statistical__Q_Mean absolute deviation`, `statistical__Q_Median absolute deviation`, `statistical__Q_Root mean square`, `statistical__Q_Standard deviation`, `statistical__Q_Variance`, `temporal__I_Area under the curve`, `temporal__I_Signal distance`, `temporal__Q_Area under the curve`, `temporal__Q_Negative turning points`, `temporal__Q_Positive turning points`


Features más persistentes entre folds externos en esa misma ventana (seleccionadas en al menos 4/5 folds):
- **anova:** `spectral__Q_LPCC_10` (5/5), `spectral__I_LPCC_2` (5/5), `spectral__Q_LPCC_2` (5/5), `spectral__I_LPCC_10` (5/5), `spectral__I_LPCC_3` (5/5)
- **chi2:** `spectral__Q_LPCC_2` (5/5), `spectral__Q_LPCC_10` (5/5), `spectral__I_LPCC_2` (5/5), `spectral__I_LPCC_10` (5/5), `statistical__Q_Histogram mode` (5/5)
- **mutual_info:** `statistical__I_Kurtosis` (5/5), `statistical__Q_Kurtosis` (5/5), `statistical__I_Interquartile range` (5/5), `statistical__I_Mean absolute deviation` (5/5), `temporal__I_Area under the curve` (5/5)

#### One-vs-all: 40 km vs resto

| Modelo | ANOVA F: F1 ± DE; exactitud ± DE (ventana) | Chi²: F1 ± DE; exactitud ± DE (ventana) | Información mutua: F1 ± DE; exactitud ± DE (ventana) |
|---|---|---|---|
| XGBoost | 0,859 ± 0,038; 0,909 ± 0,020 (N=262 144) | 0,865 ± 0,057; 0,911 ± 0,036 (N=327 680) | 0,845 ± 0,052; 0,900 ± 0,033 (N=262 144) |
| SVM | 0,779 ± 0,052; 0,826 ± 0,048 (N=131 072) | 0,766 ± 0,034; 0,817 ± 0,026 (N=262 144) | 0,812 ± 0,046; 0,853 ± 0,040 (N=131 072) |
| DT | 0,810 ± 0,039; 0,864 ± 0,023 (N=262 144) | 0,819 ± 0,013; 0,873 ± 0,009 (N=327 680) | 0,800 ± 0,025; 0,849 ± 0,029 (N=262 144) |
| MLP | 0,631 ± 0,116; 0,777 ± 0,055 (N=327 680) | 0,662 ± 0,046; 0,793 ± 0,028 (N=131 072) | 0,668 ± 0,031; 0,799 ± 0,027 (N=131 072) |
| KNN | 0,854 ± 0,037; 0,895 ± 0,031 (N=131 072) | 0,830 ± 0,028; 0,880 ± 0,023 (N=131 072) | 0,807 ± 0,042; 0,864 ± 0,036 (N=262 144) |

Desempeño completo por ventana y modelo para One-vs-all: 40 km vs resto (F1 macro medio ± DE; exactitud media ± DE):

| Ventana (muestras) | Modelo | ANOVA F1 | ANOVA exactitud | Chi² F1 | Chi² exactitud | Información mutua F1 | Información mutua exactitud |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 024 | XGBoost | 0,558 ± 0,033 | 0,762 ± 0,022 | 0,541 ± 0,027 | 0,757 ± 0,030 | 0,518 ± 0,036 | 0,757 ± 0,014 |
| 1 024 | SVM | 0,601 ± 0,051 | 0,666 ± 0,053 | 0,605 ± 0,049 | 0,677 ± 0,051 | 0,593 ± 0,068 | 0,680 ± 0,070 |
| 1 024 | DT | 0,560 ± 0,073 | 0,652 ± 0,075 | 0,569 ± 0,078 | 0,673 ± 0,077 | 0,545 ± 0,061 | 0,663 ± 0,055 |
| 1 024 | MLP | 0,531 ± 0,058 | 0,748 ± 0,050 | 0,583 ± 0,034 | 0,757 ± 0,053 | 0,520 ± 0,011 | 0,700 ± 0,067 |
| 1 024 | KNN | 0,565 ± 0,097 | 0,733 ± 0,074 | 0,659 ± 0,070 | 0,791 ± 0,038 | 0,573 ± 0,035 | 0,733 ± 0,040 |
| 4 096 | XGBoost | 0,591 ± 0,021 | 0,788 ± 0,008 | 0,563 ± 0,056 | 0,775 ± 0,023 | 0,553 ± 0,026 | 0,760 ± 0,018 |
| 4 096 | SVM | 0,576 ± 0,045 | 0,657 ± 0,026 | 0,594 ± 0,014 | 0,664 ± 0,018 | 0,586 ± 0,047 | 0,643 ± 0,029 |
| 4 096 | DT | 0,629 ± 0,046 | 0,713 ± 0,036 | 0,594 ± 0,042 | 0,690 ± 0,037 | 0,611 ± 0,024 | 0,693 ± 0,035 |
| 4 096 | MLP | 0,617 ± 0,030 | 0,773 ± 0,006 | 0,572 ± 0,039 | 0,777 ± 0,027 | 0,512 ± 0,052 | 0,704 ± 0,014 |
| 4 096 | KNN | 0,616 ± 0,042 | 0,764 ± 0,023 | 0,611 ± 0,072 | 0,764 ± 0,043 | 0,641 ± 0,089 | 0,789 ± 0,039 |
| 16 384 | XGBoost | 0,668 ± 0,027 | 0,795 ± 0,019 | 0,686 ± 0,042 | 0,808 ± 0,017 | 0,665 ± 0,059 | 0,804 ± 0,032 |
| 16 384 | SVM | 0,677 ± 0,033 | 0,744 ± 0,020 | 0,690 ± 0,027 | 0,742 ± 0,023 | 0,688 ± 0,054 | 0,748 ± 0,052 |
| 16 384 | DT | 0,709 ± 0,059 | 0,786 ± 0,045 | 0,671 ± 0,064 | 0,740 ± 0,067 | 0,683 ± 0,033 | 0,755 ± 0,034 |
| 16 384 | MLP | 0,536 ± 0,044 | 0,742 ± 0,062 | 0,567 ± 0,066 | 0,746 ± 0,054 | 0,564 ± 0,068 | 0,760 ± 0,024 |
| 16 384 | KNN | 0,695 ± 0,026 | 0,786 ± 0,019 | 0,701 ± 0,019 | 0,784 ± 0,025 | 0,698 ± 0,012 | 0,788 ± 0,012 |
| 65 536 | XGBoost | 0,828 ± 0,030 | 0,884 ± 0,018 | 0,828 ± 0,033 | 0,891 ± 0,020 | 0,822 ± 0,033 | 0,886 ± 0,023 |
| 65 536 | SVM | 0,778 ± 0,028 | 0,833 ± 0,019 | 0,749 ± 0,040 | 0,809 ± 0,036 | 0,772 ± 0,021 | 0,829 ± 0,022 |
| 65 536 | DT | 0,796 ± 0,042 | 0,851 ± 0,030 | 0,812 ± 0,029 | 0,864 ± 0,022 | 0,772 ± 0,045 | 0,831 ± 0,046 |
| 65 536 | MLP | 0,569 ± 0,103 | 0,777 ± 0,028 | 0,544 ± 0,065 | 0,777 ± 0,023 | 0,643 ± 0,080 | 0,806 ± 0,026 |
| 65 536 | KNN | 0,813 ± 0,037 | 0,871 ± 0,020 | 0,793 ± 0,011 | 0,853 ± 0,015 | 0,798 ± 0,044 | 0,862 ± 0,027 |
| 131 072 | XGBoost | 0,840 ± 0,053 | 0,895 ± 0,035 | 0,831 ± 0,060 | 0,891 ± 0,037 | 0,802 ± 0,036 | 0,873 ± 0,020 |
| 131 072 | SVM | 0,779 ± 0,052 | 0,826 ± 0,048 | 0,740 ± 0,032 | 0,797 ± 0,026 | 0,812 ± 0,046 | 0,853 ± 0,040 |
| 131 072 | DT | 0,810 ± 0,040 | 0,864 ± 0,038 | 0,796 ± 0,018 | 0,853 ± 0,012 | 0,760 ± 0,078 | 0,833 ± 0,058 |
| 131 072 | MLP | 0,598 ± 0,090 | 0,793 ± 0,016 | 0,662 ± 0,046 | 0,793 ± 0,028 | 0,668 ± 0,031 | 0,799 ± 0,027 |
| 131 072 | KNN | 0,854 ± 0,037 | 0,895 ± 0,031 | 0,830 ± 0,028 | 0,880 ± 0,023 | 0,763 ± 0,082 | 0,848 ± 0,040 |
| 262 144 | XGBoost | 0,859 ± 0,038 | 0,909 ± 0,020 | 0,836 ± 0,031 | 0,891 ± 0,020 | 0,845 ± 0,052 | 0,900 ± 0,033 |
| 262 144 | SVM | 0,745 ± 0,061 | 0,791 ± 0,058 | 0,766 ± 0,034 | 0,817 ± 0,026 | 0,790 ± 0,041 | 0,835 ± 0,030 |
| 262 144 | DT | 0,810 ± 0,039 | 0,864 ± 0,023 | 0,810 ± 0,057 | 0,864 ± 0,038 | 0,800 ± 0,025 | 0,849 ± 0,029 |
| 262 144 | MLP | 0,625 ± 0,116 | 0,777 ± 0,043 | 0,623 ± 0,069 | 0,784 ± 0,041 | 0,652 ± 0,111 | 0,799 ± 0,037 |
| 262 144 | KNN | 0,819 ± 0,028 | 0,873 ± 0,023 | 0,807 ± 0,027 | 0,864 ± 0,019 | 0,807 ± 0,042 | 0,864 ± 0,036 |
| 327 680 | XGBoost | 0,849 ± 0,054 | 0,902 ± 0,032 | 0,865 ± 0,057 | 0,911 ± 0,036 | 0,844 ± 0,072 | 0,900 ± 0,036 |
| 327 680 | SVM | 0,759 ± 0,037 | 0,802 ± 0,036 | 0,760 ± 0,042 | 0,806 ± 0,039 | 0,807 ± 0,049 | 0,851 ± 0,042 |
| 327 680 | DT | 0,765 ± 0,032 | 0,842 ± 0,022 | 0,819 ± 0,013 | 0,873 ± 0,009 | 0,762 ± 0,070 | 0,829 ± 0,053 |
| 327 680 | MLP | 0,631 ± 0,116 | 0,777 ± 0,055 | 0,661 ± 0,122 | 0,797 ± 0,052 | 0,611 ± 0,111 | 0,795 ± 0,020 |
| 327 680 | KNN | 0,830 ± 0,020 | 0,877 ± 0,018 | 0,815 ± 0,017 | 0,866 ± 0,017 | 0,800 ± 0,033 | 0,862 ± 0,025 |

Solapamiento de features en la ventana de referencia de XGBoost con ANOVA (262 144 muestras):

| Par de selectores | Jaccard medio ± DE | Features compartidas (media) |
|---|---:|---:|
| anova vs chi2 | 0.810 ± 0.057 | 64.4 |
| anova vs mutual_info | 0.753 ± 0.059 | 61.8 |
| chi2 vs mutual_info | 0.708 ± 0.059 | 59.6 |

Features seleccionadas por los tres métodos: 56.0 ± 3.1 por fold externo; presentes en los cinco folds: `spectral__I_Fundamental frequency`, `spectral__I_Spectral centroid`, `spectral__I_Spectral distance`, `spectral__I_Spectral entropy`, `spectral__I_Spectral skewness`, `spectral__I_Spectral variation`, `spectral__Q_Fundamental frequency`, `spectral__Q_LPCC_10`, `spectral__Q_LPCC_2`, `spectral__Q_Spectral centroid`, `spectral__Q_Spectral distance`, `spectral__Q_Spectral entropy`, `spectral__Q_Spectral variation`, `statistical__I_Absolute energy`, `statistical__I_Average power`, `statistical__I_ECDF Percentile_0`, `statistical__I_ECDF Percentile_1`, `statistical__I_Entropy`, `statistical__I_Interquartile range`, `statistical__I_Kurtosis`, `statistical__I_Mean absolute deviation`, `statistical__I_Median absolute deviation`, `statistical__I_Root mean square`, `statistical__I_Standard deviation`, `statistical__I_Variance`, `statistical__Q_Absolute energy`, `statistical__Q_Average power`, `statistical__Q_ECDF Percentile_0`, `statistical__Q_ECDF Percentile_1`, `statistical__Q_Entropy`, `statistical__Q_Interquartile range`, `statistical__Q_Kurtosis`, `statistical__Q_Mean absolute deviation`, `statistical__Q_Median absolute deviation`, `statistical__Q_Peak to peak distance`, `statistical__Q_Root mean square`, `statistical__Q_Standard deviation`, `statistical__Q_Variance`, `temporal__I_Area under the curve`, `temporal__I_Negative turning points`, `temporal__I_Positive turning points`, `temporal__I_Signal distance`, `temporal__I_Zero crossing rate`, `temporal__Q_Area under the curve`, `temporal__Q_Signal distance`, `temporal__Q_Zero crossing rate`


Features más persistentes entre folds externos en esa misma ventana (seleccionadas en al menos 4/5 folds):
- **anova:** `spectral__Q_Spectral variation` (5/5), `spectral__I_Spectral variation` (5/5), `spectral__Q_Spectral entropy` (5/5), `spectral__I_Spectral entropy` (5/5), `statistical__Q_Entropy` (5/5)
- **chi2:** `spectral__I_Spectral entropy` (5/5), `spectral__Q_Spectral entropy` (5/5), `spectral__Q_Spectral variation` (5/5), `spectral__I_Spectral variation` (5/5), `spectral__I_Fundamental frequency` (5/5)
- **mutual_info:** `statistical__I_Kurtosis` (5/5), `statistical__Q_Kurtosis` (5/5), `statistical__Q_Median absolute deviation` (5/5), `statistical__Q_Interquartile range` (5/5), `statistical__Q_Mean absolute deviation` (5/5)

<!-- RANKING_CONSENSO_END -->

## 7. Lectura general y archivos fuente

- La clasificación de fuente (`DFB` vs `USPL`) alcanza un desempeño casi perfecto (**F1 macro = 0,989**) en la ventana de señal completa (`327 680` muestras) con **XGBoost** y **SVM** (`0,983`).
- En distancia multiclase (`0, 2, 20, 40 km`), **XGBoost** (`0,807`) y **KNN** (`0,802`) lideran en la ventana de `131 072` muestras, con una mejora pronunciada al pasar de ventanas cortas (`1 024`–`16 384`) a ventanas largas (`>= 65 536`).
- En one-vs-all, los alcances cortos (`2 km`: **0,946** y `0 km`: **0,910**) y el alcance extremo (`40 km`: **0,852**) se separan con alta precisión mediante **XGBoost**, mientras que **`20 km` es la clase más difícil** (mejor F1 macro = **0,710** con **KNN** en `131 072` muestras, pese a una exactitud de **0,835** debido al desbalance 1-vs-3).
- Los rankings SHAP y Permutation muestran una coincidencia moderada a alta en modelos basados en árboles y tareas bien separadas (hasta **Jaccard@10 = 0,738** en DT para Fuente y **0,727** en DT para `2 km`), pero divergen notablemente en modelos de vecinos/redes y clases difíciles (`0,093`–`0,190`), confirmando la complementariedad de ambos métodos.
- Todos los CSV originales por tarea, ventana y fold se encuentran en [`Data/resultados/nested_cv/`](../Data/resultados/nested_cv/); las métricas comparativas están en `comparacion_selectores_desempeno.csv`, la configuración específica de cada método en `selector_<método>/barrida_config.csv`, y las figuras SVG/PNG se generan con [`src/visualization/graficar_acuerdo_shap_permutation.py`](../src/visualization/graficar_acuerdo_shap_permutation.py) en [`Data/resultados/nested_cv/figuras/`](../Data/resultados/nested_cv/figuras/).
