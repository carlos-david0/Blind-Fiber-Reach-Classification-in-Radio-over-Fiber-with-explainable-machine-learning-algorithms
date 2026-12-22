# Cola de Tareas y Especificaciones (`docs/CHANGES.md`)

> **Instrucción para el Agente:** Lee únicamente este archivo y los archivos explícitamente indicados en la tarea que se te asignó. **NO** leas todo el repositorio ni ejecutes entrenamientos completos a menos que el usuario te lo pida expresamente. Respeta siempre los contratos de `docs/ARCHITECTURE.md` y marca tu tarea como `[x]` al finalizar.

---

## 1. Ubicaciones Clave
- **Arquitectura y contratos:** `docs/ARCHITECTURE.md`
- **Reporte de resultados:** `docs/entrenar y evaluar por separado paraRESUMEN_RESULTADOS_NESTED_CV.md`
- **Manuscrito LaTeX (Optica):** `paper/` (`paper/Optica-template.tex`, figuras en `paper/figs/`)
- **Resultados y CSV intermedios:** `results/` (`results/nested_cv/`)
- **Datos físicos (solo lectura):** `Base_de_datos/Dataset/` (`manifest.csv`)
- **Código fuente:**
  - `src/entrenamiento/` (`feature_pipeline.py`, `barrida_tamanos_completa.py`)
  - `src/comparativas/` (`comparar_selectores.py`, `recalcular_importancias_ventanas_optimas.py`)
  - `src/visualizacion/` (`generar_figuras_articulo.py`, `generar_figuras_reporte.py`, `graficar_acuerdo_shap_permutation.py`)
- **Pruebas unitarias:** `PYTHONPATH=src .venv/bin/python -m unittest discover -s tests`

---

## 2. Reglas Globales y Advertencias
1. **No romper contratos:** No alteres el esquema de `metricas_outer_fold.csv`, `resumen_modelos.csv`, `shap_permutation_resumen.csv` ni `ranking_consenso_importancias_modelos.csv`. Todo archivo nuevo debe escribirse con un nombre distinto.
2. **Conservación:** No borres ni reescribas secciones existentes que no correspondan a tu tarea. Añade nuevas secciones o archivos en lugar de sobrescribir.
3. **Estilo del artículo (`paper/`):**
   - Mantén un hilo conductor claro; no menciones conceptos o siglas que no hayan sido definidos previamente.
   - Evita redundancia y usa las siglas ya definidas.
   - Todas las figuras nuevas deben ir **sin título**, en **inglés**, con *captions* descriptivos y en tamaño compacto (PDF) listo para escalar en LaTeX.
   - Todas las figuras, tablas y ecuaciones deben quedar referenciadas en el texto.
4. **Ahorro de contexto:** Al terminar tu tarea, muestra un resumen breve de las líneas o funciones modificadas y marca la casilla `[x]` correspondiente en este archivo.

---

## 3. Tareas de Código y Datos (`src/`)

### - [x] `[C-1]` Evaluar distancia multiclase con fuente conocida (`DFB` / `USPL`) y combinada
- **Archivo a modificar:** `src/entrenamiento/barrida_tamanos_completa.py`
- **Modelo sugerido:** `Claude Sonnet 5.5` (1 solo archivo)
- **Objetivo:** Permitir evaluar la tarea `distancia_multiclase` en dos escenarios controlados:
  1. Sin conocer la fuente (ambas fuentes combinadas — flujo actual).
  2. Conociendo la fuente (añadir `DFB` y para `USPL` como feature adicional).
- **Criterios de aceptación:**
  - Guardar los resultados por fuente en subcarpetas/etiquetas diferenciadas dentro de `results/nested_cv/` para **no** sobrescribir el benchmark combinado.
  - Mantener `StratifiedGroupKFold` agrupado por captura y el mismo protocolo Nested CV 5×5.

### - [x] `[C-2]` Persistir desempeño por cada umbral de correlación (`0.5`–`0.9`)
- **Archivo a modificar:** `src/entrenamiento/barrida_tamanos_completa.py`
- **Modelo sugerido:** `Claude Sonnet 5.5` (1 solo archivo)
- **Objetivo:** Cuando `selector == "correlation"`, extraer de `GridSearchCV.cv_results_` el desempeño (`f1_macro` medio y desviación estándar) para cada umbral probado (`0.5, 0.6, 0.7, 0.8, 0.9`).
- **Criterios de aceptación:**
  - Guardar las métricas en un archivo nuevo (ej. `correlacion_umbrales_cv_results.csv`) dentro de cada carpeta de ejecución y/o agregarlas en `results/nested_cv/`.
  - No modificar el esquema de `metricas_outer_fold.csv` ni `resumen_modelos.csv`.

### - [x] `[C-3]` Separar interpretabilidad de fuente vs. distancia
- **Archivo a modificar:** `src/comparativas/comparar_selectores.py`
- **Modelo sugerido:** `Gemini Hydrogen`
- **Objetivo:** Generar rankings y archivos de acuerdo SHAP–Permutation por separado para:
  1. `clasificacion_fuente` (detectar `USPL` vs `DFB`).
  2. Tareas de distancia (`distancia_multiclase` y `distancia_one_vs_all`).
- **Criterios de aceptación:**
  - Escribir nuevos CSV separados (ej. `ranking_consenso_fuente.csv` y `ranking_consenso_distancia.csv`) en `results/nested_cv/`.
  - No eliminar ni alterar `ranking_consenso_importancias_modelos.csv`.

### - [x] `[V-1]` Gráfica de desempeño vs. umbral de correlación (`0.5`–`0.9`)
- **Archivo a modificar:** `src/visualizacion/generar_figuras_articulo.py`
- **Dependencia:** Requiere `[C-2]` ejecutado.
- **Modelo sugerido:** `Gemini Hydrogen`
- **Objetivo:** Generar una figura en formato PDF en `paper/figs/` (ej. `fig_correlation_threshold_performance.pdf`) que muestre cómo varía el `F1-macro` en función del umbral de correlación (`0.5` a `0.9`).
- **Criterios de aceptación:**
  - Sin título, en inglés, tamaño compacto listo para LaTeX, usando únicamente los CSV de `results/nested_cv/` sin reentrenar modelos.
  - No modificar las figuras existentes.

---

## 4. Tareas de Reporte (`docs/RESUMEN_RESULTADOS_NESTED_CV.md`)

### - [ ] `[C-4]` Actualizar el reporte de resultados
- **Archivo a modificar:** `docs/RESUMEN_RESULTADOS_NESTED_CV.md`
- **Dependencia:** `[C-1]`, `[C-2]`, `[C-3]`.
- **Modelo sugerido:** `Gemini Neon`
- **Objetivo:** Incorporar en el reporte los nuevos resultados:
  - Comparativa de distancia con fuente conocida (`DFB` / `USPL`) vs. combinada.
  - Tabla de desempeño por umbral de correlación (`0.5`–`0.9`).
  - Rankings de explicabilidad (SHAP y Permutation) separados para fuente y para distancia.

---

## 5. Tareas del Artículo Q1 (`paper/`)

> **Nota:** Ejecutar estas tareas **después** de completar `[C-1]`–`[C-4]` y `[V-1]`.

- [ ] **`[R-1]` Aclarar el alcance de cada análisis:** Distinguir resultados históricos por fuente (DFB o USPL por separado) del benchmark actual combinado y de la nueva comparativa controlada con fuente conocida (`[C-1]`). *(Modelo: `Claude Opus 5.5`)*
- [ ] **`[R-2]` Reconciliar cifras del dataset y características:** Confirmar que el benchmark actual usa **551 capturas de 327 680 muestras** y **238 características** (62 estadísticas + 28 temporales + 148 espectrales = 238 en total; corregir cualquier mención inconsistente que atribuya 119 por canal). Diferenciar claramente las cifras históricas (50 000 muestras, 156 características, 73 seleccionadas). *(Modelo: `Gemini Neon`)*
- [ ] **`[R-3]` Reportar desempeño por umbral de correlación:** Insertar la tabla y referenciar la gráfica `fig_correlation_threshold_performance.pdf` (`[V-1]`) para todos los umbrales `0.5`–`0.9`, no solo la frecuencia de selección interna. *(Modelo: `Gemini Hydrogen`)*
- [ ] **`[R-4]` Separar resultados por tarea y selector:** Presentar el mejor resultado por tarea junto al promedio agregado. Dejar claro que Información Mutua lidera el promedio global por selector, que correlación se elige por bajo costo computacional, y que XGBoost lidera en agregado pero KNN lidera distancia multiclase y SVM lidera 2 km *one-vs-all*. *(Modelo: `Gemini Neon` + `Claude Opus 5.5`)*
- [ ] **`[R-5]` Desglosar la explicabilidad:** Reportar por separado qué características explican la clasificación de fuente y cuáles explican las tareas de distancia (`[C-3]`). *(Modelo: `Claude Opus 5.5`)*
- [ ] **`[R-6]` Matizar la interpretación física:** Distinguir observaciones respaldadas por las importancias de hipótesis sobre dispersión, ruido o comportamiento físico de las fuentes, evitando mezclar conclusiones de tareas distintas. *(Modelo: `Claude Opus 5.5`)*

- Mostrar resultados con XGBoost
- Mostrar resultados con filtro de correlación
- Mostrar todo con ventanda de 65k
- Correr y calcular ROC curves y AUC

---

## 6. Prompt Corto para Invocar cualquier Tarea

```text
Lee `docs/CHANGES.md` y ejecuta únicamente la tarea `[ID]`. Sigue las reglas globales y marca `[ID]` como `[x]` al terminar.
```