# Recuperación y Reconocimiento Facial mediante Redes de Hopfield Modernas

Implementación en Python y PyTorch de un ensamble de $10 \times 10$ Redes de Hopfield Modernas (*Dense Associative Memories*) con estados continuos y votación por mayoría relativa, acompañada de una interfaz gráfica interactiva para evaluar la reconstrucción e identificación facial frente a degradaciones por ruido y oclusión.

## Estructura del repositorio

* `hopfield.py`: implementación de la Red de Hopfield Moderna con estados continuos (transformación bipolar en $[-1, 1]$, normalización $L_2$ y dinámica de actualización iterativa mediante atención $\operatorname{softmax}$).
* `interfaz.py`: carga y preprocesamiento del conjunto de datos en escala de grises, particionado regular en cuadrícula de $10 \times 10$ parches, votación por mayoría simple entre las $100$ sub-redes, interfaz gráfica (*CustomTkinter*) y generación de los mapas de diagnóstico.
* `requirements.txt`: listado de dependencias necesarias para ejecutar el entorno.

## Dataset (LFW)

El sistema emplea el conjunto de datos **Labeled Faces in the Wild (LFW)**:

* **Enlace de descarga:** [LFW Dataset en Kaggle](https://www.kaggle.com/datasets/jessicali9530/lfw-dataset)
* **Nota sobre la preparación de los datos:** Por motivos de peso y organización, las imágenes no se incluyen en este repositorio y la estructura de carpetas local presenta ligeras modificaciones respecto a la descarga original de Kaggle (el directorio principal se ha renombrado a `People/` y se han eliminado los archivos auxiliares CSV/TXT innecesarios para la carga directa de las fotografías). Para ejecutar el proyecto localmente, descarga el dataset, coloca las carpetas de identidades dentro de un directorio `People/` en la raíz del proyecto y verifica que la ruta en `interfaz.py` apunte a dicho directorio.

## Instalación y orden de ejecución

1. **Instalar las librerías necesarias:**
   ```bash
   pip install -r requirements.txt
