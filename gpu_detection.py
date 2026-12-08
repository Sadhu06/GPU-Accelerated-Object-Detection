
import time
import torch
from ultralytics import YOLO

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is not available!")

model = YOLO("yolov8n.pt")

start_time = time.perf_counter()

results = model.predict(
    source="input/test.jpeg",
    device=0,
    conf=0.25,
    save=True
)

torch.cuda.synchronize()
elapsed_time = (time.perf_counter() - start_time) * 1000

print("GPU Object Detection Completed!")
print("Objects detected:", len(results[0].boxes))
print("Execution device:", torch.cuda.get_device_name(0))
print("Execution time:", round(elapsed_time, 2), "ms")
