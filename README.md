# Autoencoders: eliminación de ruido en imágenes y características latentes para glaucoma

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SofiOyola/autoencoders-denoising-latent-features/blob/main/notebooks/autoencoders_denoising_glaucoma.ipynb)
![Python](https://img.shields.io/badge/Python-3-blue) ![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange) ![Optuna](https://img.shields.io/badge/Optuna-HPO-6f42c1)

> **EN:** Convolutional denoising autoencoders (PSNR 20.8 → 30.5 dB on 1,500 held-out images) and tabular autoencoders as feature extractors for glaucoma classification, with leakage-free splits, 10-fold cross-validation and 1,500 Optuna trials.

Proyecto del curso **Sistemas Inteligentes** (Ingeniería de Sistemas). El foco no es solo entrenar modelos, sino hacerlo con un protocolo experimental riguroso: auditoría de datos, control de fuga de información, selección de modelos solo con Validation y Test usado una única vez.

## Parte 1. Eliminación de ruido en imágenes (perros y gatos)

**Problema:** reconstruir la imagen limpia a partir de una versión con ruido.

**Datos y auditoría**
- 10.000 imágenes; se retiró 1 duplicado exacto (SHA-256) → 9.999 únicas.
- Auditoría perceptual con **pHash + dHash** (49.985.001 comparaciones) para encontrar versiones redimensionadas o recomprimidas de la misma foto.
- Particiones 70/15/15 construidas **por grupos de fotos visualmente equivalentes**, para que una misma imagen nunca quede en Train y Test a la vez.

**Modelos**
| Modelo | Descripción |
|---|---|
| A | 2 niveles Conv2D + MaxPooling, decoder con UpSampling |
| B | 2 convoluciones por nivel, mayor capacidad (60 y 80 épocas) |
| C | Bloques profundos con conexiones *skip* (150 épocas) |

**Resultados en Test (1.500 imágenes)**
| Modelo | MSE | PSNR (dB) | SSIM |
|---|---:|---:|---:|
| Imagen ruidosa (sin modelo) | 0.008270 | 20.84 | 0.396 |
| A60 | 0.001874 | 28.18 | 0.817 |
| B80 | 0.001755 | 28.47 | 0.826 |
| **C150** | **0.000960** | **30.50** | **0.871** |

C150 redujo el error un **88 %** frente a la imagen ruidosa y fue mejor que B80 en el 98 % de las imágenes (análisis pareado). La brecha Train/Validation fue de 1,7 %, sin señales de sobreajuste.

## Parte 2. Autoencoders tabulares para clasificación de glaucoma

**Problema:** comprimir 29 variables clínicas del nervio óptico en un espacio latente y comprobar si esas características ayudan a clasificar glaucoma.

- 649 registros (481 negativos / 168 positivos) tras depuración y auditoría.
- **Stratified 10-Fold Cross Validation** con Validation interno en cada fold.
- **1.500 trials de Optuna**: 600 autoencoders (StandardScaler vs RobustScaler), 400 regresiones logísticas y 500 redes neuronales.
- Espacio latente final de 10 a 16 dimensiones (reducción del 45 % al 66 %).

| Clasificador | Características | F1 macro Test | ROC-AUC | Sensibilidad |
|---|---|---:|---:|---:|
| Red neuronal | Originales (29) | **0.573 ± 0.068** | 0.645 | 0.544 |
| Red neuronal | Latentes | 0.562 ± 0.071 | 0.650 | 0.489 |
| Regresión logística | Originales | 0.532 ± 0.070 | 0.606 | 0.488 |
| Regresión logística | Latentes | 0.555 ± 0.060 | **0.658** | **0.609** |

**Lectura honesta:** las características latentes reducen la dimensionalidad casi a la mitad sin perder rendimiento, y mejoran la sensibilidad de la regresión logística, pero el problema sigue siendo difícil con estos datos (F1 ≈ 0,57).

## Lo que demuestra este proyecto
- Diseño de experimentos reproducibles (semillas fijas, checkpoints verificados con SHA-256, entrenamiento reanudable).
- Detección de fuga de información más allá de los duplicados exactos.
- Optimización de hiperparámetros a escala con Optuna y almacenamiento en SQLite.
- Reporte crítico de resultados: métricas por imagen, análisis pareado y discusión de límites.

## Tecnologías
Python · TensorFlow/Keras · scikit-learn · Optuna · NumPy · pandas · Matplotlib · Pillow · Google Colab (GPU)

## Cómo ejecutarlo
1. Abre el notebook con el botón **Open in Colab**.
2. Los datasets fueron entregados por el curso y **no se incluyen** en el repositorio. Ajusta las rutas de Google Drive de la sección 0.
3. Activa GPU en Colab (`Entorno de ejecución → Cambiar tipo de entorno`).

```
notebooks/
└── autoencoders_denoising_glaucoma.ipynb
requirements.txt
```

## Autora
**María Sofía Oyola Lozano** · [LinkedIn](https://www.linkedin.com/in/maria-sofia-oyola-lozano) · [GitHub](https://github.com/SofiOyola)
