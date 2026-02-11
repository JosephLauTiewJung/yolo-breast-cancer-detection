import time

from ultralytics import YOLO
import torch

if __name__=="__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'device available: {device}')
    # Load a model
    data_yaml="dataset/brain-tumor"
    model = YOLO("yolo26n.pt") # build from YAML and transfer weights
    # Train the model
    start_time = time.time()
    print(f'start time: {start_time}')
    results = model.train(data=data_yaml,
                          device=device,
                          epochs=2,
                          batch=4,
                          )
    end_time = time.time()
    print(f'end time: {end_time}')
    print(f'total training time: {end_time - start_time} seconds')
    # Save the model
    model.export(format="onnx")