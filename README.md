# Detección de EPP en la construcción con YOLO: efecto de la aumentación de datos

Proyecto semestral de *Introducción a las aplicaciones de algoritmos de Machine Learning y Deep Learning* (Universidad del Bío-Bío).

El proyecto entrena modelos **YOLO26n** ([Ultralytics](https://github.com/ultralytics/ultralytics)) para detectar equipo de protección personal (EPP) en trabajadores de la construcción. También detecta cuándo **falta** EPP, por ejemplo, un casco. Busca responder dos preguntas:

1. ¿Cómo cambia el rendimiento con distintos niveles de **aumentación de datos**?
2. ¿La aumentación ayuda más cuando hay **pocas imágenes**?

## Dataset

Se usa [Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe) de Ultralytics: 1.000 imágenes, 14.863 objetos y 12 clases. El notebook lo descarga automáticamente (unos 620 MB).

**Clases:** `helmet`, `gloves`, `vest`, `boots`, `goggles`, `Person`, `no_helmet`, `no_goggle`, `no_gloves`, `no_boots`, `forklift` y `no_vest`.

El dataset viene dividido en 800 imágenes de entrenamiento y 200 de validación. Este proyecto usa una división **70/20/10**:

| Conjunto | Imágenes | Origen | Uso |
|---|---|---|---|
| Entrenamiento | 700 (70%) | Entrenamiento original | Entrenar los modelos |
| Validación | 200 (20%) | Validación original, sin cambios | Elegir la mejor época y la mejor configuración |
| Prueba | 100 (10%) | Entrenamiento original, al azar con `seed=42` | Reportar los resultados finales |

> **Versión del dataset:** se usa la versión de noviembre de 2026. Algunas páginas traducidas de la documentación todavía describen una versión anterior, con 1.416 imágenes y 11 clases.

## Experimentos

Todos usan los mismos hiperparámetros base: 50 épocas, `imgsz=640`, `batch=16` y `seed=42`.

| Experimento | Qué compara |
|---|---|
| **1. Aumentación** | **A:** sin aumentación. **B:** la aumentación por defecto de Ultralytics. **C:** B más rotación (`degrees=10`), `mixup=0.1` y `cutmix=0.5`. Todas usan las 700 imágenes. |
| **2. Pocos datos** | A y la mejor configuración entre B y C, con 25%, 50% y 100% de las imágenes de entrenamiento. |
| **3. Modelos** (opcional) | YOLO26n y YOLO11n, con la mejor configuración entre B y C y todas las imágenes de entrenamiento. |

La mejor configuración se elige por **mAP50-95 en validación**. El mAP50, el mAP50-95, la precisión y el recall que se reportan se calculan en **prueba**.

**¿Por qué no se usa `fraction` en el Experimento 2?** Porque no elige imágenes al azar: ordena los archivos por nombre y usa los primeros. En el entrenamiento original, el primer 25% contiene solo imágenes de uno de los dos grupos de archivos (`source-*`) y apenas el 3% de los objetos `goggles`. Para evitar este sesgo, se toma una muestra al azar con semilla fija. Las imágenes del 25% también están en el 50%.

## Estructura del repositorio

```
├── proyecto_epp_yolo.ipynb   # Notebook principal
├── requirements.txt          # Dependencias con versiones (para ejecución local)
├── README.md
├── .gitignore                # Excluye el dataset, los pesos y runs/
└── resultados/               # Tablas, gráficos y resumen que genera el notebook
```

Al ejecutar el notebook también se crean `runs/` (entrenamientos completos) y, en modo rápido, `resultados_rapido/`. Ninguna de las dos se sube al repositorio.

## Cómo ejecutarlo en Google Colab

1. Abra [Google Colab](https://colab.research.google.com/) y cargue `proyecto_epp_yolo.ipynb`, ya sea en *Archivo → Subir notebook* o desde la pestaña *GitHub*.
2. En *Entorno de ejecución → Cambiar tipo de entorno de ejecución*, compruebe que estén seleccionadas **GPU T4** y la versión **2026.07** (Python 3.12.13 y PyTorch 2.11.0). Use la misma versión en todos los entrenamientos. Google ofrece cada versión anterior durante un año desde su lanzamiento.
3. **Haga primero una prueba rápida:** en la sección 2, use `MODO_RAPIDO = True` y seleccione *Entorno de ejecución → Ejecutar todas*. Autorice el acceso a Google Drive cuando se solicite.
4. Si todo funciona, vuelva a `MODO_RAPIDO = False` y ejecute todo otra vez.
5. Al terminar, los archivos estarán en `Mi unidad/proyecto_epp_yolo/`. Copie `resultados/` al repositorio. `best.pt` no se sube porque `.gitignore` excluye los archivos `.pt`.

Para no usar Drive, cambie `USAR_DRIVE` a `False` en la sección 2 y `DEMO_USAR_DRIVE` a `False` en la sección 9. En ese caso, descargue los archivos antes de cerrar la sesión.

### Tiempo estimado con una T4

Los 8 entrenamientos con 50 épocas tardarían **unas 2 a 2,5 horas** en total. La estimación usa los tiempos medidos en la prueba rápida en Colab con una T4 (2 épocas por entrenamiento, unos 11 minutos en total). Puede variar entre sesiones.

Si necesita reducir el tiempo, cambie una de estas opciones en la sección 2:

| Cambio | Tiempo aproximado | Desventaja |
|---|---|---|
| `EPOCHS = 30` | 1,3 a 1,5 horas en total | Los modelos entrenan menos, lo que podría perjudicar más a la aumentación fuerte. |
| `EJECUTAR_EXP3 = False` | Ahorra unos 20 minutos | No se comparan YOLO26n y YOLO11n. |

También puede mantener las 50 épocas y completar los entrenamientos en más de una sesión.

### Si Colab se desconecta

Vuelva a ejecutar todo el notebook. Los experimentos terminados **no se entrenan de nuevo**: se usan las métricas guardadas en Drive. Si uno quedó a medias, empieza otra vez.

> Si cambia los valores de una configuración de aumentación, borre antes las carpetas de sus experimentos en `runs/`. De lo contrario, se usarían los resultados anteriores. Si cambia `EPOCHS`, `IMGSZ`, `BATCH` o `SEED`, no necesita borrar nada, porque se usa otra carpeta.

### Demostración sin volver a entrenar

En una sesión nueva, ejecute **solo la celda de la sección 9**. Esta carga el `best.pt` guardado y detecta EPP en imágenes de validación. La primera vez descarga el dataset.

## Cómo ejecutarlo en local

Se probó con Python 3.12 en Windows. Sin una GPU NVIDIA, la ejecución completa es muy lenta, por lo que conviene usar `MODO_RAPIDO = True`.

```bash
python -m venv .venv
.venv\Scripts\activate          # En Linux o Mac: source .venv/bin/activate
pip install -r requirements.txt
```

Después, abra `proyecto_epp_yolo.ipynb` en VS Code o Jupyter y elija ese entorno. `USAR_DRIVE` se ignora fuera de Colab. Ultralytics elige dónde guardar el dataset y la sección 3 muestra la ubicación.

## Archivos de resultados

| Archivo en `resultados/` | Contenido |
|---|---|
| `comparacion_experimentos.csv` | Métricas de los experimentos 1 y 2 |
| `comparacion_modelos.csv` | Comparación de YOLO26n y YOLO11n (Experimento 3) |
| `resumen.txt` | Resumen de los experimentos 1 y 2 para redactar las conclusiones |
| `map_por_experimento.png`, `map_vs_datos.png` | Gráficos comparativos |
| `map_por_clase_mejor_modelo.csv` y `.png` | mAP50-95 por clase del mejor modelo |
| `matriz_confusion.png`, `curvas_entrenamiento.png` | Matriz de confusión y curvas del mejor modelo |
| `objetos_por_clase.csv` y `.png` | Cantidad de objetos por clase |
| `ejemplos_dataset.png`, `ejemplos_aumentacion.png` | Ejemplos del dataset y de la aumentación |
| `best.pt` | Pesos del mejor modelo de los experimentos 1 y 2 (no se sube al repositorio) |

## Reproducibilidad

- Se fijan las versiones de Ultralytics y Albumentations. En Colab se usó el entorno 2026.07 (Python 3.12.13 y PyTorch 2.11.0). Si se elige otra versión del entorno, PyTorch podría cambiar.
- `seed=42` fija la división de los datos, los subconjuntos y el entrenamiento. Ultralytics también usa `deterministic=True` por defecto.
- Los resultados pueden variar un poco según la GPU o la versión de PyTorch.
- Los pesos no se suben al repositorio, pero se pueden generar de nuevo ejecutando el notebook.

## Limitaciones

- **Conjunto de prueba pequeño:** el dataset no trae uno separado, por lo que se apartaron 100 imágenes del entrenamiento original. Con tan pocas imágenes, las métricas son menos precisas, sobre todo en clases como `no_goggle` (35 objetos), `forklift` (36) y `no_vest` (43).
- **Una sola semilla:** no se puede medir cuánto varían los resultados entre ejecuciones. Las diferencias pequeñas entre configuraciones podrían deberse al azar.
- **Menos datos también significa menos pasos:** todos los modelos entrenan 50 épocas. Por eso, la diferencia entre 25%, 50% y 100% combina la cantidad de datos con la cantidad de pasos de entrenamiento. Comparar con y sin aumentación dentro del mismo porcentaje es más justo.
- **Sin búsqueda de hiperparámetros:** los valores de la configuración C se eligieron con criterios razonados, pero no se optimizaron. Además, una aumentación fuerte podría necesitar más de 50 épocas.
- **Imágenes generadas y escenas repetidas:** según sus autores, el dataset combina imágenes tomadas por personas con imágenes generadas. Una revisión de similitud encontró un grupo de 3 imágenes con el mismo fondo, pero con distintas personas o EPP: 2 en entrenamiento y 1 en validación. No encontró casos así con el conjunto de prueba, pero podría no detectar escenas repetidas con cambios de encuadre. Los resultados podrían ser distintos en obras reales, por lo que habría que evaluar el modelo con imágenes independientes.
- **Desbalance de clases:** `boots` tiene unas 7 veces más objetos que `no_goggle`. La aumentación usada no corrige esa diferencia.

## Cita del dataset y licencias

**Dataset:** Ultralytics Construction-PPE Dataset, Ultralytics team, noviembre de 2026. Licencia [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cambios en este proyecto: se apartaron 100 imágenes del entrenamiento original para crear un conjunto de prueba. No se modificaron los archivos originales de imágenes ni de etiquetas.

Referencia en estilo IEEE:

> Ultralytics team, "Ultralytics Construction-PPE Dataset," Nov. 2026. [Online]. Available: https://docs.ultralytics.com/datasets/detect/construction-ppe

**Software:** [Ultralytics](https://github.com/ultralytics/ultralytics) se distribuye con licencia AGPL-3.0.
