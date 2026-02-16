# ♻️ Clasificador de Residuos con IA y Visión Artificial

Este repositorio contiene el código fuente y el modelo entrenado para un sistema de detección y clasificación de residuos comunes mediante técnicas de Inteligencia Artificial y Visión Artificial. 

## 🧠 Descripción del Proyecto
El sistema es capaz de reconocer residuos a través de imágenes y video en tiempo real utilizando una Red Neuronal Convolucional (CNN). Se implementó la técnica de Transfer Learning utilizando el modelo preentrenado MobileNetV2, optimizado para tareas de clasificación de imágenes.

## 📂 Dataset
Se utilizó el dataset público **TrashNet**, que clasifica los residuos en 6 categorías:
* `cardboard` (Cartón)
* `glass` (Vidrio)
* `metal` (Metal)
* `paper` (Papel)
* `plastic` (Plástico)
* `trash` (Basura general)

## ⚙️ Requisitos Técnicos
* **Lenguaje:** Python 3.11
* **Librerías:** TensorFlow, Keras, OpenCV, NumPy.

Instalación de dependencias:
\`\`\`bash
pip install tensorflow opencv-python numpy pillow scikit-learn matplotlib
\`\`\`

## 🚀 Instrucciones de Ejecución

**1. Entrenar el Modelo:**
Para preprocesar las imágenes y entrenar la red neuronal, ejecuta:
\`\`\`bash
python entrenar.py
\`\`\`
*(Nota: Asegúrate de tener la carpeta `dataset` con las imágenes en el mismo directorio).*

**2. Clasificación en Tiempo Real:**
Para abrir la cámara y detectar residuos en vivo, ejecuta:
\`\`\`bash
python camara.py
\`\`\`
Presiona la tecla `q` en la ventana de video para salir.