
import cv2
import time

def detect_cpu(image_path):
    net = cv2.dnn.readNetFromCaffe(
        "models/deploy.prototxt",
        "models/mobilenet_iter_73000.caffemodel"
    )

    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError("Image not found")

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

    print("CPU Detection completed!")
    print("Execution time:", round(end - start, 4), "seconds")

    return image, detections
