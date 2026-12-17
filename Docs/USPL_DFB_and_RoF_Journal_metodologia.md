# Metodología del artículo sobre clasificación de alcance en RoF

**Documento analizado:** `USPL_DFB_and_RoF_Journal.pdf`  
**Título:** *Blind Fiber-Reach Classification in Radio-over-Fiber with machine learning algorithms*

## 1. Objetivo y planteamiento

El trabajo propone estimar **a cuál de cuatro distancias discretas** pertenece una señal recibida en un enlace de radio sobre fibra (RoF): **0 km (back-to-back), 2 km, 20 km o 40 km**. Es una clasificación multiclase supervisada y “ciega”: el modelo recibe únicamente características de la señal recibida, sin conocer los símbolos transmitidos. No estima una distancia continua.

Se entrenan modelos independientes para cada fuente óptica —láser **DFB** y láser **USPL**— porque producen señales con características y degradaciones diferentes. Por tanto, en el uso del método se presupone que se conoce cuál fuente se utilizó.

## 2. Adquisición de señales y datos

El montaje experimental usa una señal **QPSK de 650 MHz**, generada con un USRP, que modula externamente la fuente óptica mediante un modulador Mach–Zehnder (MZM). Se añade ruido ASE controlado mediante una rama con EDFA y un atenuador óptico variable (VOA), para emular distintas condiciones de OSNR. Se monitoriza una fracción de la potencia óptica con una derivación 90/10 y un analizador de espectro óptico.

Se evalúan cuatro alcances en fibra monomodo estándar (SSMF): B2B/0, 2, 20 y 40 km. En el receptor, un fotodetector convierte la señal óptica a eléctrica; luego se amplifica con un LNA, se guarda para procesamiento offline y se etiqueta con la distancia correspondiente.

El artículo no informa el número total de capturas, cuántas observaciones hay por clase ni si las clases están balanceadas. Cada captura se organiza en segmentos de **50 000 muestras**; cada segmento constituye una observación del conjunto de datos.

## 3. Extracción de características

Se usa **TSFEL** (Time Series Feature Extraction Library para Python) con su catálogo predeterminado y se activan los dominios estadístico, temporal y espectral. Para cada segmento de 50 000 muestras, TSFEL calcula descriptores deterministas —no se ajusta un modelo en esta etapa— y concatena sus valores en un vector asociado a la etiqueta de alcance.

- **Estadísticas:** describen la distribución de amplitudes, sin depender del orden de las muestras. El artículo da como ejemplos media, varianza, asimetría, curtosis y entropía.
- **Temporales:** describen forma y evolución temporal. Ejemplos citados: energía, autocorrelación, tasa de cruces por cero y distancia pico a pico.
- **Espectrales:** se calculan a partir de la transformada de Fourier. Ejemplos: centroide, dispersión, roll-off, frecuencia máxima y coeficientes cepstrales. Se proporciona a TSFEL una frecuencia de muestreo de **650 MHz** para expresar en unidades físicas las características dependientes de frecuencia.

La extracción inicial produce **156 características por observación**. El artículo no enumera los 156 nombres ni detalla parámetros adicionales del catálogo de TSFEL.

## 4. Selección de características y escalado

### Filtrado por correlación

Después de separar entrenamiento y prueba, se calcula en el conjunto de entrenamiento la correlación de Pearson entre cada pareja de características:

\[
\rho_{X,Y} = \frac{\operatorname{cov}(X,Y)}{\sigma_X \sigma_Y}
\]

Si \(|\rho_{X,Y}| \ge 0.7\), se elimina la característica que aparece después en el orden de columnas. Se repite el procedimiento hasta que ninguna pareja retenida supere ese umbral. La selección se determina solo con entrenamiento y la misma lista de columnas se aplica a prueba.

El texto afirma que quedan **70 características**, pero la tabla de composición presenta 8 estadísticas + 12 temporales + 53 espectrales = **73** y también registra 73 en la fila total. El documento no resuelve esta discrepancia; el número final de características es, por tanto, ambiguo.

### Min-max

Se aplica escalado **min-max** antes del entrenamiento para llevar las variables a escalas comparables. El texto dice que la partición precede a la selección y al escalado, pero no especifica con precisión cómo se ajustó el escalador dentro de cada fold ni proporciona los mínimos y máximos. No se debe asumir una implementación concreta más allá de lo indicado.

## 5. Partición, entrenamiento e hiperparámetros

Para cada fuente óptica se usa una partición **80/20** entre entrenamiento y prueba. La optimización se hace solo con entrenamiento mediante **validación cruzada de 5 folds**. El artículo describe una búsqueda en dos etapas: búsqueda en rejilla y luego optimización bayesiana con **Optuna**, ejecutadas de forma independiente para cada clasificador y para cada fuente.

### Clasificadores

1. **Random Forest (RF):** conjunto de árboles entrenados con muestras bootstrap y subconjuntos aleatorios de características; combina sus predicciones por votación mayoritaria.
2. **Support Vector Machine (SVM):** SVM de clasificación con kernel **RBF**, que separa clases mediante márgenes en un espacio no lineal.
3. **XGBoost (XGB/EGB):** árboles de decisión potenciados secuencialmente; cada árbol contribuye a corregir errores previos y el modelo incluye regularización explícita.

### Configuraciones óptimas reportadas

| Modelo | Parámetro | DFB | USPL |
|---|---|---:|---:|
| RF | `n_estimators` | 136 | 269 |
| RF | `max_depth` | 15 | 13 |
| RF | `min_samples_split` | 4 | No reportado |
| RF | `min_samples_leaf` | No reportado | 5 |
| RF | `max_features` | 2 | 2 |
| SVM | `C` | 2.3475 | 16.222365 |
| SVM | `gamma` | 0.0143 | 0.0052574 |
| SVM | `kernel` | RBF | RBF |
| XGBoost | `learning_rate` | 0.07731 | 0.0603485 |
| XGBoost | `n_estimators` | 300 | 100 |
| XGBoost | `max_depth` | 3 | 3 |
| XGBoost | `subsample` | 0.771757 | 0.980917 |
| XGBoost | `colsample_bytree` | 0.77153 | 0.73523031 |
| XGBoost | `min_child_weight` | 1 | 10 |
| XGBoost | `gamma` | 0.232135 | 1.683935 |
| XGBoost | `reg_alpha` | 5.773948 × 10⁻⁸ | 3.707909 × 10⁻⁸ |
| XGBoost | `reg_lambda` | 0.008117 | 2.2138412 × 10⁻⁵ |

“No reportado” significa que la tabla del artículo muestra un guion; no permite concluir si se usó el valor predeterminado de la biblioteca o si ese parámetro no se incluyó en la configuración.

**Iteraciones y reproducibilidad:** se informan cinco folds y el uso de grid search más Optuna, pero no el número de folds repetidos, el número de trials de Optuna, los rangos de búsqueda, la semilla aleatoria, el criterio exacto usado para seleccionar el mejor modelo ni versiones de bibliotecas. Tampoco se detalla claramente si las métricas finales proceden de los folds de validación o de una evaluación posterior sobre el 20 % reservado: la tabla de resultados las llama métricas de validación cruzada.

## 6. Métricas reportadas

### Rendimiento de clasificación

- **Accuracy** y **F1-score**, presentados como media ± desviación estándar a través de los cinco folds.
- **ROC-AUC one-vs-rest** para cada clase (0, 2, 20 y 40 km) y **macro-promedio**.

| Fuente | Modelo | Accuracy | F1-score |
|---|---|---:|---:|
| DFB | RF | 0.8232 ± 0.0220 | 0.7742 ± 0.0255 |
| DFB | SVM | 0.7750 ± 0.0169 | 0.7474 ± 0.0160 |
| DFB | XGBoost | **0.8839 ± 0.0209** | **0.8652 ± 0.0274** |
| USPL | RF | 0.5348 ± 0.0568 | 0.5219 ± 0.0407 |
| USPL | SVM | 0.5378 ± 0.0144 | 0.5290 ± 0.0115 |
| USPL | XGBoost | **0.6222 ± 0.0234** | **0.6091 ± 0.0298** |

XGBoost obtiene la mejor accuracy y F1 para ambas fuentes. En AUC macro, DFB también favorece a XGBoost (0.98); para USPL, SVM tiene el mayor valor (0.83, frente a 0.78 para RF y XGBoost). El artículo no especifica si el F1 es macro, micro o ponderado.

| Fuente | Modelo | AUC 0 km | AUC 2 km | AUC 20 km | AUC 40 km | AUC macro |
|---|---|---:|---:|---:|---:|---:|
| DFB | RF | 0.98 | 0.99 | 0.89 | 0.99 | 0.96 |
| DFB | SVM | 0.98 | 0.99 | 0.88 | 0.97 | 0.95 |
| DFB | XGBoost | 0.99 | 0.99 | 0.95 | 0.99 | 0.98 |
| USPL | RF | 0.85 | 0.80 | 0.74 | 0.73 | 0.78 |
| USPL | SVM | 0.89 | 0.93 | 0.75 | 0.73 | 0.83 |
| USPL | XGBoost | 0.84 | 0.82 | 0.72 | 0.72 | 0.78 |

### Separabilidad de los datos

El trabajo calcula cuatro índices internos de agrupamiento por escenario de fuente y distancia:

- **Davies–Bouldin (DBI):** menor es mejor.
- **Calinski–Harabasz (CH):** mayor es mejor.
- **Dunn:** mayor es mejor.
- **Silhouette:** mayor indica grupos más compactos y separados.

Se presentan como media ± desviación estándar. No sustituyen las métricas supervisadas: describen estructura/compactación dentro del escenario, no directamente cuán separadas están dos clases de distancia entre sí.

| Fuente | Distancia | DBI (↓) | CH (↑) | Dunn (↑) | Silhouette (↑) |
|---|---:|---:|---:|---:|---:|
| DFB | 0 km | 6.03 ± 21.0 | 6.19 × 10⁵ ± 6.71 × 10⁵ | 0.00787 ± 0.0230 | 0.370 ± 0.366 |
| DFB | 2 km | 0.339 ± 0.113 | 1.39 × 10⁶ ± 4.72 × 10⁵ | 0.0287 ± 0.0471 | 0.739 ± 0.0865 |
| DFB | 20 km | 1.97 ± 3.86 | 8.37 × 10⁵ ± 6.17 × 10⁵ | 0.00776 ± 0.0188 | 0.526 ± 0.319 |
| DFB | 40 km | 4.76 ± 10.1 | 5.00 × 10⁵ ± 5.52 × 10⁵ | 0.00104 ± 0.00248 | 0.338 ± 0.356 |
| USPL | 0 km | 2.65 ± 4.57 | 8.60 × 10⁵ ± 6.98 × 10⁵ | 0.00738 ± 0.0235 | 0.473 ± 0.373 |
| USPL | 2 km | 23.1 ± 75.6 | 4.11 × 10⁵ ± 4.91 × 10⁵ | 2.5 × 10⁻⁴ ± 5.3 × 10⁻⁴ | 0.294 ± 0.345 |
| USPL | 20 km | 76.7 ± 176 | 3.27 × 10⁵ ± 4.23 × 10⁵ | 9.3 × 10⁻⁵ ± 1.9 × 10⁻⁴ | 0.264 ± 0.331 |
| USPL | 40 km | 82.7 ± 178 | 6.7 × 10⁴ ± 1.9 × 10⁵ | 5.7 × 10⁻⁶ ± 1.8 × 10⁻⁵ | 0.058 ± 0.189 |

### Calibración de probabilidades

El apéndice incluye **ECE**, **MCE** y **Brier score**, además de diagramas de confiabilidad por clase. Menores ECE/MCE indican menor error de calibración; para Brier, menor es mejor.

| Fuente | Modelo | ECE | MCE | Brier |
|---|---|---:|---:|---:|
| DFB | RF | 0.2455 | 0.3136 | 0.3119 |
| DFB | SVM | 0.0336 | 0.1679 | 0.3465 |
| DFB | XGBoost | 0.0270 | 0.3757 | 0.1999 |
| USPL | RF | 0.0583 | 0.2916 | 0.5726 |
| USPL | SVM | 0.1656 | 0.3302 | 0.6121 |
| USPL | XGBoost | 0.0593 | 0.2957 | 0.5620 |

## 7. Explicabilidad

El artículo **no reporta un método de explicabilidad de modelos** como SHAP, LIME, importancia por permutación, importancia de características de los árboles ni análisis de coeficientes. El filtrado por correlación es una reducción de redundancia, no una explicación de las predicciones. La proyección de características, los índices de agrupamiento y las curvas ROC sirven para inspeccionar datos o rendimiento, pero no atribuyen una predicción individual a variables concretas.

## 8. Gráficas y visualizaciones descritas

- **Figura 1 — Montaje experimental:** esquema de la generación, modulación, propagación por fibra y recepción de la señal RoF.
- **Figura 2 — Flujo de procesamiento:** adquisición/etiquetado, extracción, selección, escalado, entrenamiento/optimización y evaluación.
- **Figura 3 — Dispersión de características:** seis ejemplos de proyecciones bidimensionales de pares de características (I/Q según el pie de figura) para combinaciones fuente-distancia. El texto dice que se analizaron aproximadamente mil dispersiones y que el conjunto completo está en material suplementario.
- **Figura 4 — Ejemplo de una característica (MAD):** el pie describe tres paneles: valores por muestra, histograma y dispersión coloreada por distancia.
- **Figuras 5 y 6 — Curvas ROC one-vs-rest:** tres paneles por figura (RF, SVM y XGBoost), respectivamente para DFB y USPL; una curva por clase.
- **Figura 7 — Gráficos radar:** comparan RF, SVM y XGBoost en accuracy, F1-score y AUC macro, con un radar para cada fuente.
- **Histogramas adicionales:** se describe el análisis de distribuciones marginales por escenario y se indica que el material suplementario contiene el conjunto completo. La referencia en el PDF aparece como “Figura ??” y no se puede identificar con certeza.
- **Figuras de calibración:** diagramas de confiabilidad por clase para RF, SVM y XGBoost, separados por fuente.

## 9. Lectura de resultados y límites

El contraste principal es la dependencia de la fuente: DFB alcanza hasta 88.39 % de accuracy con XGBoost, mientras que el máximo USPL es 62.22 %. El análisis interno también muestra deterioro de la separabilidad USPL al aumentar la fibra; por ejemplo, su Silhouette baja de 0.473 en 0 km a 0.058 en 40 km. Para DFB, los índices son mejores en conjunto, aunque no predicen directamente qué clase será más fácil para el clasificador.

La evidencia se limita a una configuración experimental, QPSK de 650 MHz, una clase de fibra y cuatro alcances discretos. No demuestra generalización a otros formatos, hardware, fibras o distancias intermedias. Además, dado que se ajusta un modelo distinto por fuente, no se ha demostrado transferencia entre DFB y USPL.

## 10. Ambigüedades del documento fuente

1. **Número de características:** se afirma que la selección deja 70; el desglose de la tabla suma 73.
2. **Evaluación:** se describe una partición 80/20 y CV de cinco folds, pero no queda inequívocamente documentado si los resultados tabulados son de CV o del conjunto de prueba reservado.
3. **Figuras:** hay referencias cruzadas inconsistentes en la sección de calibración (el texto menciona figuras 7 y 8, mientras que los pies identifican figuras 8 y 9); la figura de histogramas aparece como “Figura ??”.
4. **Reproducción:** faltan tamaños del dataset, semilla, número de pruebas de Optuna, rangos de búsqueda y lista completa de nombres de características.

## 11. Factores de mejora propuestos

Las siguientes son recomendaciones para fortalecer el estudio; **no son procedimientos que el artículo afirme haber realizado**.

1. **Añadir explicabilidad.** Calcular importancia por permutación y explicaciones SHAP globales y locales para los modelos de árboles; para SVM, usar permutación o un método de atribución compatible. Comprobar si las características importantes son estables entre folds y fuentes. Estas explicaciones describirían asociaciones aprendidas por el modelo, no causalidad física.