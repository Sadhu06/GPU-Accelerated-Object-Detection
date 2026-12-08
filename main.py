
import argparse
import os
import time
import cv2
import torch
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(
        description="GPU-Accelerated Object Detection using YOLOv8"
    )

    parser.add_argument("--input", default="input/test.jpeg")
    parser.add_argument("--output", default="output/detected_image.jpg")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--confidence", type=float, default=0.25)

    args = parser.parse_args()

    if args.device == "auto":
        device = 0 if torch.cuda.is_available() else "cpu"
    elif args.device == "cpu":
        device = "cpu"
    else:
        device = int(args.device)

    print("Loading YOLOv8 model...")
    model = YOLO("yolov8n.pt")

    print("Processing image:", args.input)
    start_time = time.perf_counter()

    results = model.predict(
        source=args.input,
        device=device,
        conf=args.confidence,
        save=False,
        verbose=False
    )

    if device != "cpu":
        torch.cuda.synchronize()

    elapsed_time = (time.perf_counter() - start_time) * 1000

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    detected_image = results[0].plot()
    cv2.imwrite(args.output, detected_image)

    print("\nDetection completed!")
    print("Objects detected:", len(results[0].boxes))
    print("Detected classes:")

    for box in results[0].boxes:
        class_id = int(box.cls[0])
        print("-", model.names[class_id])

    print("Execution device:",
          torch.cuda.get_device_name(0) if device != "cpu" else "CPU")
    print("Inference execution time:", round(elapsed_time, 2), "ms")
    print("Output saved to:", args.output)


if __name__ == "__main__":
    main()
