# Guía del análisis

## Tareas

El barrido ejecuta estas tres tareas sobre las mismas capturas DFB y USPL:

| Tarea | Etiqueta objetivo | Evaluación |
|---|---|---|
| Clasificación de fuente | DFB o USPL | Binaria |
| Distancia multiclase | 0, 2, 20 o 40 km | Cuatro clases simultáneas |
| Distancia one-vs-all | Una distancia frente a las otras tres | Cuatro clasificadores binarios |

La distancia se trata como etiqueta de clase; no se ajusta regresión ni se
predicen distancias intermedias.

## Nested CV

Cada tarea usa cinco folds externos para evaluar y generar predicciones
out-of-fold. En cada fold externo, una búsqueda agrupada de cinco folds
selecciona hiperparámetros solo con su partición de entrenamiento. El grupo es
la captura identificada por archivo NPZ y clave; ninguna captura se divide
entre entrenamiento y validación. Imputación, eliminación de columnas
constantes, selección de características y escalado están dentro de los
pipelines y se ajustan dentro de cada fold.

Se comparan KNN, árbol de decisión, SVM, MLP y XGBoost. XGBoost usa una rejilla
de ocho combinaciones para mantener el cálculo acotado. Para los cinco modelos
se calcula SHAP mediante PermutationExplainer: usa `predict_proba` cuando está
disponible y la función de decisión para SVM. Se explican diez filas del fold
externo con diez filas de fondo del fold de entrenamiento. La permutation
importance independiente usa todo el fold externo y cinco repeticiones;
también se guarda el acuerdo Jaccard top-k entre ambas importancias. El
reporte calcula estas explicaciones en la ventana óptima de cada combinación
tarea-modelo.

## Selección de características

El selector predeterminado es ANOVA F (`--selector anova`). También se pueden
usar Chi² (`--selector chi2`), con escalado MinMax ajustado dentro del fold para
garantizar entradas no negativas, e información mutua (`--selector
mutual_info`), configurada con `discrete_features=False` porque las variables
son cuantitativas. Cada método retiene el 50 % superior de las características
tras imputación y eliminación por varianza. Los resultados se guardan por
separado en `selector_anova/`, `selector_chi2/` y `selector_mutual_info/`.

## Tamaños de ventana

Los 551 NPZ del manifiesto contienen capturas de 327 680 muestras cada una. El
barrido predeterminado prueba 1 024, 4 096, 16 384, 65 536, 131 072, 262 144 y
327 680 muestras. En el tamaño máximo, la señal completa produce una sola
ventana efectiva por captura. El pipeline vuelve a comprobar el límite antes
de extraer características. El inventario de longitudes está en
`Data/resultados/auditoria_tamanos_muestras.csv`.

## Ejecución

```bash
source .venv/bin/activate
./ejecutar.sh
```

Para escoger ventanas específicas:

```bash
PYTHONPATH=src python src/models/barrida_tamanos_completa.py \
  --windows 4096,16384 --windows-per-capture 4 --fs 937500 --seed 2026
```

Para comparar selectores sin calcular SHAP/permutation durante toda la
búsqueda:

```bash
PYTHONPATH=src python src/models/barrida_tamanos_completa.py --selector chi2 --skip-explainability
PYTHONPATH=src python src/models/barrida_tamanos_completa.py --selector mutual_info --skip-explainability
```

La selección de características y las métricas outer-fold se guardan igual;
SHAP/permutation puede calcularse después en las ventanas óptimas.

El script reanuda pares fold/modelo guardados en checkpoint CSV. Una corrida
con cambios de configuración requiere archivar la carpeta de salida anterior
antes de reutilizar esa ruta.

## Estructura de salida

`Data/resultados/nested_cv/selector_<método>/` contiene una carpeta por tarea y
tamaño. One-vs-all tiene una carpeta adicional por clase objetivo. Cada salida incluye métricas,
predicciones outer-fold, resumen, configuración y checkpoint en CSV; las
salidas de XGBoost incluyen además importancias por fold, resumen y Jaccard.
Las características TSFEL se guardan una vez por tamaño bajo
`Data/resultados/ventanas/`.

Los modelos no generan figuras. Los scripts de `src/visualization/` se ejecutan
por separado sobre los CSV. Los análisis anteriores y la regresión histórica
se conservan bajo `Archive/` y no forman parte del flujo activo.
