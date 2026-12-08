
import cv2
import time
import argparse
import os
from utils import save_performance

parser = argparse.ArgumentParser()
parser.add_argument("--input", default="input/test.jpg")
parser.add_argument("--output", default="output/detected.jpg")
parser.add_argument("--mode", choices=["cpu", "gpu"], default="cpu")
args = parser.parse_args()

os.makedirs("output", exist_ok=True)

net = cv2.dnn.readNetFromCaffe(
    "models/deploy.prototxt",
    "models/mobilenet_iter_73000.caffemodel"
)

if args.mode == "gpu":
    targets = cv2.dnn.getAvailableTargets(cv2.dnn.DNN_BACKEND_CUDA)

    if cv2.dnn.DNN_TARGET_CUDA not in targets:
        raise RuntimeError("CUDA is unavailable. Use a CUDA-enabled OpenCV build.")

    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
    print("Running on NVIDIA GPU")
else:
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    print("Running on CPU")

image = cv2.imread(args.input)

if image is None:
    raise FileNotFoundError("Input image not found")

h, w = image.shape[:2]

blob = cv2.dnn.blobFromImage(
    cv2.resize(image, (300, 300)),
    0.007843,
    (300, 300),
    127.5
)

start = time.time()
net.setInput(blob)
detections = net.forward()
end = time.time()

CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat",
    "bottle", "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]

count = 0

for i in range(detections.shape[2]):
    confidence = detections[0, 0, i, 2]

    if confidence > 0.5:
        idx = int(detections[0, 0, i, 1])

        if idx >= len(CLASSES):
            continue

        box = detections[0, 0, i, 3:7] * [w, h, w, h]
        x1, y1, x2, y2 = box.astype("int")

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            image, CLASSES[idx], (x1, max(y1 - 10, 10)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
        )
        count += 1

cv2.imwrite(args.output, image)

execution_time = round(end - start, 6)
save_performance(args.mode, execution_time)

print("Detection completed!")
print("Objects detected:", count)
print("Execution time:", execution_time, "seconds")
print("Output saved:", args.output)
