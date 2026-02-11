import torch
from ultralytics import YOLO

print(5229 / 3600)
model = YOLO(r'C:\Users\josep\Desktop\breast_tumor_detection\main\runs\detect\train17\weights\best.pt')
result = model.predict(source=r'C:\Users\josep\Desktop\breast_tumor_detection\dataset\brain-tumor\valid\images\val_1 (1).jpg')
print(result)