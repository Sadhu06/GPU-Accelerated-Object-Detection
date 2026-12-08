
import cv2
import time
import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument("--input", default="input/test.jpg")
parser.add_argument("--output", default="output/detected.jpg")
parser.add_argument("--mode", choices=["cpu", "gpu"], default="cpu")
args = parser.parse_args()

os.makedirs("output", exist_ok=True)

# Load MobileNet-SSD model
net = cv2.dnn.readNetFromCaffe(
    "models/deploy.prototxt",
    "models/mobilenet_iter_73000.caffemodel"
)

# Select CPU or NVIDIA CUDA
if args.mode == "gpu":
    try:
        targets = cv2.dnn.getAvailableTargets(
            cv2.dnn.DNN_BACKEND_CUDA
        )
        if cv2.dnn.DNN_TARGET_CUDA in targets:
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
            print("Running on NVIDIA GPU")
        else:
            raise RuntimeError("CUDA target unavailable")
    except Exception:
        print("CUDA unavailable. Running on CPU.")
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
else:
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    print("Running on CPU")

# Read input image
image = cv2.imread(args.input)

if image is None:
    raise FileNotFoundError("Input image not found: " + args.input)

(h, w) = image.shape[:2]

blob = cv2.dnn.blobFromImage(
    cv2.resize(image, (300, 300)),
    0.007843,
    (300, 300),
    127.5
)

# Object detection
start = time.time()

net.setInput(blob)
detections = net.forward()

end = time.time()

# MobileNet-SSD classes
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

        box = detections[0, 0, i, 3:7] * [
            w, h, w, h
        ]

        (x1, y1, x2, y2) = box.astype("int")

        label = CLASSES[idx]
        count += 1

        cv2.rectangle(
            image, (x1, y1), (x2, y2),
            (0, 255, 0), 2
        )

        cv2.putText(
            image, label,
            (x1, max(y1 - 10, 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (0, 255, 0), 2
        )

cv2.imwrite(args.output, image)

print("Detection completed!")
print("Objects detected:", count)
print("Execution time:", round(end - start, 4), "seconds")
print("Output saved to:", args.output)
