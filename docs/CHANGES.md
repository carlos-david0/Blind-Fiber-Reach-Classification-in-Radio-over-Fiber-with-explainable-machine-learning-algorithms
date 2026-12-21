# Actualizaciones

## Ubicaciones clave
- Archivo con información relevante [Docs/RESUMEN_RESULTADOS_NESTED_CV.md]
- Proyecto látex [Docs/Articulo_Latex]
## Adevertencias 
- [x] No cambiar lo que ya está, a menos que sea para dar fluidez y conexión con las nuevas ideas, pero no eliminarlas
- [x] Puedes añadir nuevas secciones
- [x] Maneja un hilo conductor claro, no hables de algo que no este definido con anterioridad
- [x] Evita redundancia y procura utilizar las siglas que se definen para no redefinirlas constantemente en el texto

## Para el código
- [ ] Correr nuevamente las tareas de la distancia sabiendo y sin saber la fuente
- [ ] Reportar desempeño por diferentes valores en umbral de correlación
- [ ] Separar la interpretabilidad cuando se estima la fuente de cuando se estima distancia

## Para el documentos
- [x] Conectar párrafos en la introducción del artículo sobre SHAP y permutation
- [x] Añadir información clara sobre la base de datos
- [x] Revisar y dejar claro la información
- [x] Añadir imagenes sin título, en inglés, con captions descriptivos y generadas en tamaño pequeño para que estiren al extenderlas
- [x] Añadir imagen con desempeño por tamaño de ventana, y tabla por umbral correlación, dejar claro cual es el mejor modelo en general, pero describir cual es el mejor por tarea
- [x] Reportar desempeño por selecciones de caracteristicas, pero seleccionar correlación, por su bajo costo computacional
- [x] Todas las imagenes, tablas y ecuaciones correctamente referenciadas en el cuerpo del documento
- [x] Añadir gráfica de explicabilidad, explicar como se obtuvo metodologicamente y finalizar conectando la selección de caracteristicas con el fenomeno físico real (ej. ¿por que la frecuencia fundamental de fase ayuda a determinar mejor la distancia de transmisión, o la fuente?)


## Cosas que me falta por reportar

Estos puntos son pendientes para la próxima revisión del artículo; por ahora no modificar `Docs/Articulo_Latex`.

- [ ] **Aclarar el alcance de cada análisis:** distinguir los resultados históricos por fuente (modelos entrenados con DFB o USPL por separado) del benchmark actual, que incluye clasificación de fuente y tareas de distancia sobre ambas fuentes combinadas. Aunque el benchmark actual evalúa distancia sin separar por fuente, falta compararlo de forma controlada con modelos entrenados/evaluados con la fuente conocida.
- [ ] **Actualizar y reconciliar la descripción del conjunto de datos y las características:** el benchmark actual usa 551 capturas de 327 680 muestras, extrae 238 características y elimina características de varianza casi nula dentro de cada fold. Revisar las cifras históricas de 50 000 muestras, 156 características y 73 seleccionadas para que quede claro a qué análisis pertenecen. También corregir la descomposición que atribuye 119 características por canal a 62 estadísticas, 28 temporales y 148 espectrales, pues esas cantidades no son consistentes.
- [ ] **Reportar el desempeño por umbral de correlación:** incluir métricas para cada umbral probado (0,5–0,9), no solo la frecuencia con que la validación interna seleccionó cada uno.
- [ ] **Separar los resultados por tarea y selector:** presentar el mejor resultado de cada tarea junto al resultado agregado. En el benchmark actual, Información Mutua obtiene el mayor promedio global por selector; correlación se elige por su menor costo, no por ser el método de mayor desempeño. XGBoost es el mejor modelo agregado, pero KNN lidera distancia multiclase y SVM la tarea de 2 km *one-vs-all*.
- [ ] **Desglosar la explicabilidad:** reportar por separado qué características explican la clasificación de fuente y cuáles las tareas de distancia. El consenso global SHAP–permutation no basta para atribuir una característica a una tarea concreta.
- [ ] **Matizar la interpretación física:** distinguir observaciones respaldadas por las importancias de hipótesis sobre dispersión, ruido o comportamiento de las fuentes, y comprobar que las conclusiones no mezclen tareas ni análisis distintos.