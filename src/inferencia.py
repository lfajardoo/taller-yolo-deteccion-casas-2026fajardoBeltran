# En src/inferencia.py
from fastapi import FastAPI, File, UploadFile
from ultralytics import YOLO
import cv2
import numpy as np

app = FastAPI()
model = YOLO('models/best.onnx', task='detect')

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Convertir bytes a imagen
    bytes_data = await file.read()
    nparr = np.frombuffer(bytes_data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # Inferencia
    results = model(img)
   
    # Devolver resultados (boxes, scores, clases)
    return {"detecciones": results[0].tojson()}
 