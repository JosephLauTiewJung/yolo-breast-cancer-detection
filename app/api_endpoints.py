import json

import cv2
from fastapi import FastAPI, UploadFile, File
from PIL import Image
from io import BytesIO

from starlette.responses import Response
from ultralytics import YOLO


app = FastAPI()
model = YOLO('../main/runs/detect/train17/weights/best.pt')
@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    data = await image.read()
    image = Image.open(BytesIO(data))
    results = model(image)
    annotated_image = results[0].plot()
    _, buffer = cv2.imencode('.jpg', annotated_image)
    return Response(content=buffer.tobytes(), media_type="image/jpeg")