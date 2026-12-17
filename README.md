# Proyecto RoF: clasificación de fuente y distancia

El flujo activo combina capturas IQ DFB y USPL y evalúa tres tareas con nested
CV agrupado por captura:

1. **Fuente óptica:** DFB frente a USPL (dos clases).
2. **Distancia multiclase:** 0, 2, 20 y 40 km como cuatro clases.
3. **Distancia one-vs-all:** cuatro problemas binarios, uno por distancia
   frente a las otras tres.

Cada tarea usa cinco folds externos y cinco internos. Se comparan KNN, árbol
de decisión, SVM, MLP y XGBoost. Para cada modelo se guardan SHAP
PermutationExplainer y permutation importance en el fold externo, junto con
el acuerdo Jaccard top-k. SHAP explica probabilidades cuando están disponibles
y la función de decisión en SVM. Usa diez filas de fondo del entrenamiento y
diez filas de prueba por fold; permutation importance usa todo el fold externo.

## Ejecutar las tres tareas

Desde la raíz del proyecto:

```bash
source .venv/bin/activate
./ejecutar.sh
```

El barrido usa ventanas de 1 024, 4 096, 16 384, 65 536, 131 072, 262 144 y
327 680 muestras y `fs = 937500 Hz`. Las 551 capturas del manifiesto tienen
327 680 muestras; el código comprueba que cada ventana quepa en todas ellas.
La ablación inicial ejecuta los tres selectores en secuencia, con las mismas
tareas, ventanas y folds. Los resultados se guardan por separado en
`selector_anova/`, `selector_chi2/` y `selector_mutual_info/`:

```bash
./ejecutar.sh --selector all --skip-explainability
python src/recalcular_importancias_ventanas_optimas.py
python src/comparar_selectores.py
python src/visualization/graficar_acuerdo_shap_permutation.py
```

El argumento `--selector` también acepta `anova`, `chi2` o `mutual_info` para
ejecutar un método individual; sin argumento conserva ANOVA como valor por
defecto. El barrido reanuda automáticamente
los pares fold/modelo ya guardados si se interrumpe; `--skip-explainability`
separa la evaluación de modelos del cálculo más costoso de SHAP y permutation,
que se recalculan después en las ventanas óptimas de ANOVA para generar el
consenso de importancia entre modelos. El comparador actualiza las tablas
completas del informe, identifica el mejor F1 observado por tarea y selector, y
calcula estabilidad y solapamiento de las features seleccionadas.

## Resultados

Los CSV se organizan bajo `Data/resultados/nested_cv/`:

- `clasificacion_fuente/`: DFB vs USPL por ventana.
- `distancia_multiclase/`: las cuatro distancias en un único clasificador.
- `distancia_one_vs_all/clase_<km>_vs_resto/`: un problema binario por
  distancia y ventana.

Cada ejecución guarda métricas por fold, predicciones outer-fold, resumen de
modelos, configuración y checkpoint. XGBoost añade tablas de importancia
SHAP/permutation por fold, su resumen y acuerdo Jaccard. Las características
TSFEL y su auditoría de tamaños están en `Data/resultados/ventanas/` y
`Data/resultados/auditoria_tamanos_muestras.csv`.

Los modelos solo escriben CSV; los scripts de `src/visualization/` se usan
después para generar figuras. Resultados y código de análisis anteriores se
conservan en `Archive/`.
