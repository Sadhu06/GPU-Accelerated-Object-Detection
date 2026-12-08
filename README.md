
# GPU-Accelerated Object Detection

## Project Overview
This project uses YOLOv8 and GPU acceleration to detect and classify objects in images. It uses PyTorch and CUDA to perform object detection on an NVIDIA Tesla T4 GPU.

## Technologies Used
- Python
- YOLOv8
- PyTorch
- CUDA
- OpenCV
- Ultralytics
- Google Colab

## Features
- Image-based object detection
- GPU-accelerated processing
- CPU vs GPU performance comparison
- Detection result visualization
- Performance report generation

## Performance Comparison

Tested over 20 iterations:

| Device | Average Time |
|---|---:|
| CPU | 84.34 ms |
| NVIDIA Tesla T4 GPU | 14.46 ms |

**GPU speed improvement: 5.84x**

## Sample Detection
The model successfully detected one bird in the test image using a confidence threshold of 0.25.

## Project Structure

- `input/` - Input images
- `output/` - Detected images
- `results/` - Performance reports and graphs
- `main.py` - Main program
- `README.md` - Project documentation

## How to Run

Install dependencies:

```bash
pip install ultralytics opencv-python-headless numpy pandas
