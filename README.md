
# GPU-Accelerated Object Detection

## Project Overview
This project implements object detection using YOLOv8 and compares CPU and GPU performance using CUDA.

The project uses an NVIDIA Tesla T4 GPU through Google Colab to accelerate object detection.

## Technologies Used
- Python
- YOLOv8
- PyTorch
- CUDA
- OpenCV
- NumPy
- Pandas
- Matplotlib

## Features
- Detect objects in images using YOLOv8.
- CPU-based object detection.
- GPU-accelerated object detection using CUDA.
- Compare CPU and GPU performance.
- Generate annotated output images.
- Generate performance reports and comparison graphs.

## Project Structure

```text
GPU-Accelerated-Object-Detection/
│
├── input/
│   └── test.jpeg
├── output/
│   └── detected_image.jpg
├── results/
│   ├── performance.csv
│   └── performance_comparison.png
├── screenshots/
├── main.py
├── cpu_detection.py
├── gpu_detection.py
├── requirements.txt
└── README.md
