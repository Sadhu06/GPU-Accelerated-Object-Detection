
import time
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

start_time = time.perf_counter()

results = model.predict(
    source="input/test.jpeg",
    device="cpu",
    conf=0.25,
    save=True
)

elapsed_time = (time.perf_counter() - start_time) * 1000

print("CPU Object Detection Completed!")
print("Objects detected:", len(results[0].boxes))
print("Execution device: CPU")
print("Execution time:", round(elapsed_time, 2), "ms")
