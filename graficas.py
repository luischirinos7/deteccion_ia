import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import os

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
DATASET_DIR = 'dataset'

print("Cargando modelo y datos para la evaluacion...")
modelo = tf.keras.models.load_model('modelo_residuos.h5')

val_dataset = tf.keras.preprocessing.image_dataset_from_directory(
    DATASET_DIR, validation_split=0.2, subset="validation", seed=123, image_size=IMG_SIZE, batch_size=BATCH_SIZE, shuffle=False)

class_names = val_dataset.class_names

print("Calculando matriz de confusion real (esto toma unos segundos)...")
y_pred = []
y_true = []

for images, labels in val_dataset:
    preds = modelo.predict(images, verbose=0)
    y_pred.extend(np.argmax(preds, axis=-1))
    y_true.extend(labels.numpy())

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.title('Matriz de Confusión - Clasificador de Residuos IA')
plt.xlabel('Prediccion de la IA')
plt.ylabel('Residuo Real')
plt.tight_layout()

plt.savefig('matriz_confusion_real.png')