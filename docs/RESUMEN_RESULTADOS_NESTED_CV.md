# Reporte de resultados: Nested Cross-Validation

Este documento resume de forma concisa el conjunto de datos, la extracción y selección de características, el esquema de validación cruzada anidada, el desempeño por tamaño de ventana y modelo, y la explicabilidad global de la última corrida. Los resultados detallados por fold, selector, ventana y modelo se conservan en [`Data/resultados/nested_cv/`](../Data/resultados/nested_cv/).

---

## 1. Tamaño del conjunto de datos

- **Manifiesto activo:** [`Data/Dataset/manifest.csv`](../Data/Dataset/manifest.csv) con **8 archivos `.npz`** (4 de fuente `DFB` y 4 de fuente `USPL` para alcances de **0, 2, 20 y 40 km**, adquiridos a **0 dBm**, **650 MHz** y **88 Mbps**).
- **Tamaño en disco:** **1,219 GiB** (1 247,86 MiB) para los 8 archivos activos (`Base_de_datos/Dataset` ocupa 15 GiB en total por otras potencias fuera del manifiesto).
- **Capturas y muestras:** **551 capturas IQ complejas** (`complex64`) de **327 680 muestras** cada una (**180 551 680 muestras complejas IQ** en total).
  - **Por fuente:** `DFB` = **340** capturas (61,7 %) y `USPL` = **211** capturas (38,3 %).
  - **Por distancia:** `0 km` = **160**, `2 km` = **160**, `20 km` = **110** y `40 km` = **121** capturas.

---

## 2. Extracción de características

- **Herramienta y muestreo:** `tsfel` v0.3.0 ([`src/feature_pipeline.py`](../src/feature_pipeline.py)) con frecuencia de muestreo **`fs = 937 500 Hz` (`937,5 kHz`)**.
- **Canales:** cada señal compleja se separa en dos canales reales (`float64`): componente en fase (**`I`**) y componente en cuadratura (**`Q`**).
- **Barrido de ventanas:** **1 024, 4 096, 16 384, 65 536, 131 072, 262 144 y 327 680 muestras**. Se extraen hasta 4 ventanas uniformemente espaciadas por captura (`windows_per_capture = 4`; 1 ventana efectiva en 327 680) y se agregan mediante la **mediana**.
- **Total extraído:** **238 características por captura** (119 por canal): **62 estadísticas**, **28 temporales** y **148 espectrales** (excluyendo `Wavelet*`).

---

## 3. Preprocesamiento, normalización y eliminación de características

Todo el preprocesamiento se ejecuta dentro de un `sklearn.pipeline.Pipeline` ajustado **exclusivamente con el entrenamiento de cada fold** para evitar fuga de información:

1. **Imputación y varianza nula:** `SimpleImputer(strategy="median")` seguido de `VarianceThreshold(threshold=1e-12)`, que descarta de forma consistente **95–97 características** constantes o de varianza casi nula (típicamente **96 eliminadas**, quedando **142 características**).
2. **Diagnósticos estadísticos exploratorios:** sobre las 238 características en [`Data/resultados/auditoria_caracteristicas/`](../Data/resultados/auditoria_caracteristicas/), la prueba de **Shapiro–Wilk** rechaza normalidad ($p < 0{,}05$) en **128 a 204 características** según la ventana (solo **8 a 82** no la rechazan y **26–28** son constantes), y la matriz de **correlación de Pearson** registra desde **611 pares** con $|r| \ge 0{,}7$ en 1 024 muestras hasta **6 871 pares** en 327 680 muestras. Esto confirma alta colinealidad y distribuciones no gaussianas.
3. **Ablación de umbrales de correlación vs. selectores supervisados:**
   - **Filtro de correlación de Pearson** (`[0.5, 0.6, 0.7, 0.8, 0.9]` elegidos en la CV interna): la búsqueda interna seleccionó predominantemente el umbral **0,9** (**660 de 1 050** combinaciones = 62,9 %, y 145/175 en Fuente), mostrando que una poda agresiva por colinealidad penaliza el desempeño.
   - **Selectores univariados supervisados** (retienen el **50 % superior**, ~71 características): **ANOVA F** (`f_classif`), **Chi²** (`chi2` con `MinMaxScaler` en entrenamiento) e **Información Mutua** (`mutual_info_classif`).
   - **Desempeño global por selector** (media ± DE de F1-macro sobre las 6 tareas, 5 modelos y 7 ventanas): **Información Mutua** (`0,720 ± 0,167`) > **ANOVA F** (`0,712 ± 0,169`) ≈ **Chi²** (`0,711 ± 0,166`) > **Filtro de correlación** (`0,673 ± 0,161`).

| Tarea | Umbral 0,5 | 0,6 | 0,7 | 0,8 | 0,9 |
|---|---:|---:|---:|---:|---:|
| Fuente (DFB vs. USPL) | 3 | 4 | 7 | 16 | **145** |
| Distancia multiclase (0, 2, 20, 40 km) | 5 | 8 | 9 | 34 | **119** |
| One-vs-all: 0 km vs. resto | 6 | 10 | 16 | 33 | **110** |
| One-vs-all: 2 km vs. resto | 4 | 8 | 17 | 39 | **107** |
| One-vs-all: 20 km vs. resto | 26 | 14 | 26 | 47 | **62** |
| One-vs-all: 40 km vs. resto | 19 | 3 | 10 | 26 | **117** |

**Mejor desempeño por método de selección de características** *(para cada selector se reporta la combinación `(ventana, modelo)` que maximiza el F1-macro promedio entre las 6 tareas; media ± DE sobre las 6 tareas)*:

| Método de selección | Mejor modelo | Ventana óptima (muestras) | F1-macro | Accuracy |
|---|---|---:|---:|---:|
| **Información Mutua** (`mutual_info_classif`) | **XGBoost** | 262 144 | **0,868 ± 0,093** | **0,906** |
| Chi² (`chi2`) | XGBoost | 327 680 | 0,855 ± 0,117 | 0,901 |
| ANOVA F (`f_classif`) | XGBoost | 262 144 | 0,854 ± 0,119 | 0,899 |
| Filtro de correlación (Pearson) | XGBoost | 327 680 | 0,842 ± 0,106 | 0,891 |

4. **Normalización:** `StandardScaler` (media 0, varianza 1) aplicado únicamente a **KNN, SVM y MLP** (los modelos de árboles **DT** y **XGBoost** operan sin escalado).

---

## 4. Entrenamiento de modelos, Nested CV y explicabilidad

- **Tareas evaluadas (6):** Clasificación de fuente (`DFB` vs. `USPL`), Distancia multiclase (`0, 2, 20, 40 km`) y 4 tareas binarias One-vs-All (`0`, `2`, `20` y `40 km vs. resto`).
- **Modelos y búsqueda:** **XGBoost**, **SVM**, **KNN**, **DT** y **MLP**, ajustados con `GridSearchCV(..., cv=5, scoring="f1_macro", refit=True)`.
- **Validación cruzada anidada:** `StratifiedGroupKFold` de **5 folds externos × 5 folds internos** (`seed = 2026`), agrupando por captura (`npz|captura`) para garantizar independencia total entre entrenamiento y prueba.
- **Importancia de características:** evaluada en los 5 folds externos para los 4 selectores y las 6 tareas mediante **SHAP** (`shap.PermutationExplainer`, 10 muestras de fondo y 10 de prueba por fold) y **Permutation Importance** (`n_repeats=5`, `scoring="f1_macro"` sobre el fold externo completo), midiendo su concordancia con el índice **Jaccard top-$k$**.

---

## 5. Tamaños de ventana, mejor modelo por tarea y mejor modelo general

### Efecto del tamaño de ventana

El desempeño crece de forma sostenida al aumentar la longitud de ventana desde **1 024** hasta **65 536 muestras** y alcanza su meseta o máximo entre **131 072 y 327 680 muestras** (140–350 ms a 937,5 kHz). Las ventanas más largas mejoran la resolución frecuencial de los coeficientes cepstrales (LPCC), la frecuencia fundamental y el espectro de potencia.

**Mejor desempeño por tamaño de ventana** *(para cada longitud de ventana se reporta la combinación `(selector, modelo)` que maximiza el F1-macro promedio entre las 6 tareas; media ± DE sobre las 6 tareas)*:

| Ventana (muestras) | Duración (ms) | Mejor selector | Mejor modelo | F1-macro | Accuracy |
|---:|---:|---|---|---:|---:|
| 1 024 | 1,09 | Información Mutua | SVM | 0,556 ± 0,125 | 0,609 |
| 4 096 | 4,37 | Chi² | KNN | 0,596 ± 0,096 | 0,700 |
| 16 384 | 17,48 | ANOVA F | KNN | 0,711 ± 0,094 | 0,779 |
| 65 536 | 69,91 | Información Mutua | XGBoost | 0,840 ± 0,106 | 0,887 |
| 131 072 | 139,81 | Información Mutua | XGBoost | 0,861 ± 0,102 | 0,903 |
| **262 144** | **279,62** | **Información Mutua** | **XGBoost** | **0,868 ± 0,093** | **0,906** |
| 327 680 | 349,53 | Información Mutua | XGBoost | 0,862 ± 0,107 | 0,905 |

### Mejor modelo por tarea y desempeño global

| Tarea | Mejor selector | Mejor modelo | Ventana óptima (muestras) | F1-macro (media ± DE) |
|---|---|---|---:|---:|
| Fuente (`DFB` vs. `USPL`) | Chi² | **XGBoost** | 327 680 | **0,992 ± 0,012** |
| Distancia multiclase (`0, 2, 20, 40 km`) | ANOVA F | **KNN** | 327 680 | **0,804 ± 0,044** |
| One-vs-all: `0 km` vs. resto | Información mutua | **XGBoost** | 131 072 | **0,919 ± 0,032** |
| One-vs-all: `2 km` vs. resto | Chi² | **SVM** | 262 144 | **0,954 ± 0,014** |
| One-vs-all: `20 km` vs. resto | Información mutua | **XGBoost** | 262 144 | **0,736 ± 0,024** |
| One-vs-all: `40 km` vs. resto | Chi² | **XGBoost** | 327 680 | **0,865 ± 0,057** |

- **Mejor modelo general:** **XGBoost** obtiene el mayor F1-macro tanto en su configuración óptima (**0,868 ± 0,093** con Información Mutua y `262 144` muestras), como promediando las ventanas óptimas por tarea y selector (**0,861 ± 0,102**, frente a KNN `0,823`, SVM `0,818`, DT `0,807` y MLP `0,754`). Además, con el mejor selector (**Información mutua**), XGBoost es el mejor modelo en **las 6 tareas**.

**Mejor desempeño por modelo** *(para cada modelo se reporta la combinación `(selector, ventana)` que maximiza el F1-macro promedio entre las 6 tareas; media ± DE sobre las 6 tareas)*:

| Modelo | Mejor selector | Ventana óptima (muestras) | F1-macro | Accuracy |
|---|---|---:|---:|---:|
| **XGBoost** | **Información Mutua** | 262 144 | **0,868 ± 0,093** | **0,906** |
| KNN | ANOVA F | 131 072 | 0,852 ± 0,091 | 0,888 |
| SVM | Información Mutua | 131 072 | 0,842 ± 0,106 | 0,871 |
| DT | Información Mutua | 131 072 | 0,804 ± 0,118 | 0,846 |
| MLP | Información Mutua | 262 144 | 0,778 ± 0,133 | 0,848 |

### Matriz completa de desempeño (`selector × ventana × modelo`)

Cada celda reporta el **F1-macro promedio entre las 6 tareas** para esa combinación exacta de método de selección, tamaño de ventana y modelo (los tres cuadros anteriores se obtienen directamente tomando el máximo por selector, por ventana o por modelo en esta matriz):

- <span style="background-color:#86efac; color:#052e16; padding:1px 6px;"><b>Verde intenso</b></span>: máximo global de toda la matriz (**0,868**, `Información Mutua` + `XGBoost` en `262 144` muestras).
- <span style="background-color:#dcfce7; color:#166534; padding:1px 6px;"><b>Verde claro</b></span>: mejor modelo para esa combinación `(selector, ventana)`.

<table>
  <thead>
    <tr>
      <th>Selector</th>
      <th align="right">Ventana (muestras)</th>
      <th align="right">DT</th>
      <th align="right">KNN</th>
      <th align="right">MLP</th>
      <th align="right">SVM</th>
      <th align="right">XGBoost</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="7"><b>Información Mutua</b></td>
      <td align="right">1 024</td>
      <td align="right">0,515</td>
      <td align="right">0,549</td>
      <td align="right">0,493</td>
      <td align="right" style="background-color:#dcfce7; color:#166534; font-weight:bold;"><b>0,556</b></td>
      <td align="right">0,530</td>
    </tr>
    <tr>
      <td align="right">4 096</td>
      <td align="right">0,552</td>
      <td align="right" style="background-color:#dcfce7; color:#166534; font-weight:bold;"><b>0,596</b></td>
      <td align="right">0,531</td>
      <td align="right">0,587</td>
      <td align="right">0,578</td>
    </tr>
    <tr>
      <td align="right">16 384</td>
      <td align="right">0,662</td>
      <td align="right" style="background-color:#dcfce7; color:#166534; font-weight:bold;"><b>0,706</b></td>
      <td align="right">0,640</td>
      <td align="right">0,684</td>
      <td align="right">0,705</td>
    </tr>
    <tr>
      <td align="right">65 536</td>
      <td align="right">0,789</td>
      <td align="right">0,824</td>
      <td align="right">0,754</td>
      <td align="right">0,826</td>
      <td align="right" style="background-color:#dcfce7; color:#166534; font-weight:bold;"><b>0,840</b></td>
    </tr>
    <tr>
      <td align="right">131 072</td>
      <td align="right">0,804</td>
      <td align="right">0,831</td>
      <td align="right">0,756</td>
      <td align="right">0,842</td>
      <td align="right" style="background-color:#dcfce7; color:#166534; font-weight:bold;"><b>0,861</b></td>
    </tr>
    <tr>
      <td align="right">262 144</td>
      <td align="right">0,792</td>
      <td align="right">0,831</td>
      <td align="right">0,778</td>
      <td align="right">0,840</td>
      <td align="right" style="background-color:#86efac; color:#052e16; font-weight:bold;"><b>0,868</b></td>
    </tr>
    <tr>
      <td align="right">327 680</td>
      <td align="right">0,789</td>
      <td align="right">0,834</td>
      <td align="right">0,754</td>
      <td align="right">0,825</td>
      <td align="right" style="background-color:#dcfce7; color:#166534; font-weight:bold;"><b>0,862</b></td>
    </tr>
    <tr>
      <td rowspan="7"><b>ANOVA F</b></td>
      <td align="right">1 024</td>
      <td align="right">0,508</td>
      <td align="right">0,531</td>
      <td align="right">0,507</td>
      <td align="right" style="background-color:#dcfce7; color:#166534; font-weight:bold;"><b>0,552</b></td>
      <td align="right">0,537</td>
    </tr>
    <tr>
      <td align="right">4 096</td>
      <td align="right">0,551</td>
      <td align="right" style="background-color:#dcfce7; color:#166534; font-weight:bold;"><b>0,591</b></td>
      <td align="right">0,565</td>
      <td align="right">0,586</td>
      <td align="right">0,584</td>
    </tr>
    <tr>
      <td align="right">16 384</td>
      <td align="right">0,661</td>
      <td align="right" style="background-color:#dcfce7; color:#166534; font-weight:bold;"><b>0,711</b></td>
      <td align="right">0,612</td>
      <td align="right">0,688</td>
      <td align="right">0,698</td>
    </tr>
    <tr>
      <td align="right">65 536</td>
      <td align="right">0,792</td>
      <td align="right" style="background-color:#dcfce7; color:#166534; font-weight:bold;"><b>0,836</b></td>
      <td align="right">0,727</td>
      <td align="right">0,814</td>
      <td align="right">0,822</td>
    </tr>
    <tr>
      <td align="right">131 072</td>
      <td align="right">0,793</td>
      <td align="right" style="background-color:#dcfce7; color:#166534; font-weight:bold;"><b>0,852</b></td>
      <td align="right">0,735</td>
      <td align="right">0,808</td>
      <td align="right">0,837</td>
    </tr>
    <tr>
      <td align="right">262 144</td>
      <td align="right">0,780</td>
      <td align="right">0,848</td>
      <td align="right">0,725</td>
      <td align="right">0,811</td>
      <td align="right" style="background-color:#dcfce7; color:#166534; font-weight:bold;"><b>0,854</b></td>
    </tr>
    <tr>
      <td align="right">327 680</td>
      <td align="right">0,787</td>
      <td align="right" style="background-color:#dcfce7; color:#166534; font-weight:bold;"><b>0,847</b></td>
      <td align="right">0,742</td>
      <td align="right">0,801</td>
      <td align="right">0,842</td>
    </tr>
    <tr>
      <td rowspan="7"><b>Chi²</b></td>
      <td align="right">1 024</td>
      <td align="right">0,508</td>
      <td align="right">0,551</td>
      <td align="right">0,509</td>
      <td align="right" style="background-color:#dcfce7; color:#166534; font-weight:bold;"><b>0,552</b></td>
      <td align="right">0,528</td>
    </tr>
    <tr>
      <td align="right">4 096</td>
      <td align="right">0,535</td>
      <td align="right" style="background-color:#dcfce7; color:#166534; font-weight:bold;"><b>0,596</b></td>
      <td align="right">0,548</td>
      <td align="right">0,588</td>
      <td align="right">0,575</td>
    </tr>
    <tr>
      <td align="right">16 384</td>
      <td align="right">0,663</td>
      <td align="right" style="background-color:#dcfce7; color:#166534; font-weight:bold;"><b>0,703</b></td>
      <td align="right">0,610</td>
      <td align="right">0,685</td>
      <td align="right">0,699</td>
    </tr>
    <tr>
      <td align="right">65 536</td>
      <td align="right">0,787</td>
      <td align="right">0,807</td>
      <td align="right">0,716</td>
      <td align="right">0,801</td>
      <td align="right" style="background-color:#dcfce7; color:#166534; font-weight:bold;"><b>0,822</b></td>
    </tr>
    <tr>
      <td align="right">131 072</td>
      <td align="right">0,802</td>
      <td align="right">0,830</td>
      <td align="right">0,731</td>
      <td align="right">0,802</td>
      <td align="right" style="background-color:#dcfce7; color:#166534; font-weight:bold;"><b>0,847</b></td>
    </tr>
    <tr>
      <td align="right">262 144</td>
      <td align="right">0,803</td>
      <td align="right">0,849</td>
      <td align="right">0,739</td>
      <td align="right">0,811</td>
      <td align="right" style="background-color:#dcfce7; color:#166534; font-weight:bold;"><b>0,852</b></td>
    </tr>
    <tr>
      <td align="right">327 680</td>
      <td align="right">0,794</td>
      <td align="right">0,840</td>
      <td align="right">0,748</td>
      <td align="right">0,807</td>
      <td align="right" style="background-color:#dcfce7; color:#166534; font-weight:bold;"><b>0,855</b></td>
    </tr>
    <tr>
      <td rowspan="7"><b>Correlación (Pearson)</b></td>
      <td align="right">1 024</td>
      <td align="right">0,502</td>
      <td align="right">0,493</td>
      <td align="right">0,491</td>
      <td align="right" style="background-color:#dcfce7; color:#166534; font-weight:bold;"><b>0,532</b></td>
      <td align="right">0,516</td>
    </tr>
    <tr>
      <td align="right">4 096</td>
      <td align="right">0,535</td>
      <td align="right">0,537</td>
      <td align="right">0,554</td>
      <td align="right" style="background-color:#dcfce7; color:#166534; font-weight:bold;"><b>0,581</b></td>
      <td align="right">0,563</td>
    </tr>
    <tr>
      <td align="right">16 384</td>
      <td align="right">0,626</td>
      <td align="right">0,628</td>
      <td align="right">0,617</td>
      <td align="right">0,672</td>
      <td align="right" style="background-color:#dcfce7; color:#166534; font-weight:bold;"><b>0,690</b></td>
    </tr>
    <tr>
      <td align="right">65 536</td>
      <td align="right">0,760</td>
      <td align="right">0,718</td>
      <td align="right">0,698</td>
      <td align="right">0,755</td>
      <td align="right" style="background-color:#dcfce7; color:#166534; font-weight:bold;"><b>0,824</b></td>
    </tr>
    <tr>
      <td align="right">131 072</td>
      <td align="right">0,762</td>
      <td align="right">0,710</td>
      <td align="right">0,671</td>
      <td align="right">0,754</td>
      <td align="right" style="background-color:#dcfce7; color:#166534; font-weight:bold;"><b>0,819</b></td>
    </tr>
    <tr>
      <td align="right">262 144</td>
      <td align="right">0,780</td>
      <td align="right">0,720</td>
      <td align="right">0,677</td>
      <td align="right">0,764</td>
      <td align="right" style="background-color:#dcfce7; color:#166534; font-weight:bold;"><b>0,839</b></td>
    </tr>
    <tr>
      <td align="right">327 680</td>
      <td align="right">0,786</td>
      <td align="right">0,706</td>
      <td align="right">0,691</td>
      <td align="right">0,755</td>
      <td align="right" style="background-color:#dcfce7; color:#166534; font-weight:bold;"><b>0,842</b></td>
    </tr>
  </tbody>
</table>

![XGBoost macro F1-score vs window size by task](../Data/resultados/nested_cv/figuras/xgboost_window_vs_f1_by_task.png)

---

## 6. Características más importantes (SHAP vs. Permutation)

Promediando el rango de importancia en la ventana óptima a través de **todas las tareas (6), todos los modelos (5) y todos los selectores (4)** (120 evaluaciones por característica), las variables físicas espectrales de los canales `I` y `Q` dominan ambos métodos de explicabilidad, con **7/10 características compartidas** en el Top 10 (**Jaccard = 0,54**):

| Top | Ranking SHAP (promedio global) | Rango medio SHAP | Ranking Permutation (promedio global) | Rango medio Perm. |
|---:|---|---:|---|---:|
| 1 | In-phase fundamental frequency | 15,18 | In-phase fundamental frequency | 24,46 |
| 2 | In-phase peak spectral power | 26,62 | Quadrature peak spectral power | 25,53 |
| 3 | In-phase LPCC-10 | 27,23 | Quadrature fundamental frequency | 30,34 |
| 4 | Quadrature peak spectral power | 27,39 | In-phase peak spectral power | 30,79 |
| 5 | Quadrature LPCC-10 | 28,00 | Quadrature LPCC-1 | 32,81 |
| 6 | Quadrature LPCC-3 | 28,55 | Quadrature LPCC-10 | 34,23 |
| 7 | Quadrature fundamental frequency | 32,23 | In-phase LPCC-10 | 36,29 |
| 8 | In-phase negative turning points | 35,26 | Quadrature LPCC-3 | 36,69 |
| 9 | In-phase LPCC-3 | 36,81 | In-phase LPCC-1 | 37,34 |
| 10 | In-phase zero-crossing rate | 37,80 | Quadrature LPCC-11 | 43,18 |

![Global SHAP vs Permutation top-10 agreement](../Data/resultados/nested_cv/figuras/global_shap_vs_permutation.png)

---

## 7. Archivos fuente

- Desempeño comparativo de selectores: [`comparacion_selectores_desempeno.csv`](../Data/resultados/nested_cv/comparacion_selectores_desempeno.csv)
- Ablación de umbrales de correlación: [`comparacion_correlacion_umbrales.csv`](../Data/resultados/nested_cv/comparacion_correlacion_umbrales.csv)
- Consenso de importancias y resultados por selector: [`Data/resultados/nested_cv/`](../Data/resultados/nested_cv/)
- Auditoría exploratoria de correlación y normalidad: [`Data/resultados/auditoria_caracteristicas/`](../Data/resultados/auditoria_caracteristicas/)
