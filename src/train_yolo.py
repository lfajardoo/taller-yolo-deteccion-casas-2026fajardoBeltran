from ultralytics import YOLO

def obtener_metricas():
    # Cargamos el .pt descargado de Colab
    model = YOLO('models/best.pt')
   
    # Ejecutamos la validación
    metrics = model.val(data='data.yaml')
   
    print(f"mAP@0.5: {metrics.box.map50}")
    print(f"Precision: {metrics.box.mp}")
    print(f"Recall: {metrics.box.mr}")

if __name__ == "__main__":
    obtener_metricas()
