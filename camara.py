import cv2
import numpy as np
import tensorflow as tf

print("Cargando modelo y clases...")
modelo = tf.keras.models.load_model('modelo_residuos.h5')
with open("clases.txt", "r") as f:
    clases = f.read().split(",")

cap = cv2.VideoCapture(0)
print("Camara lista! Presiona 'q' para salir.")

while True:
    ret, frame = cap.read()
    if not ret: break

    imagen_redimensionada = cv2.resize(frame, (224, 224))
    img_array = tf.keras.preprocessing.image.img_to_array(imagen_redimensionada)
    img_array = tf.expand_dims(img_array, 0)

    predicciones = modelo.predict(img_array, verbose=0) 
    score = tf.nn.softmax(predicciones[0])
    
    clase_predicha = clases[np.argmax(score)]
    confianza = 100 * np.max(score)

    color = (0, 255, 0) if confianza > 70 else (0, 0, 255)
    texto = f"{clase_predicha.upper()}: {confianza:.2f}%"
    cv2.putText(frame, texto, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    cv2.imshow('Deteccion de Residuos en Vivo', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()