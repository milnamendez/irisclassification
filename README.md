\# YOLOv8 Inference on Image with Display and Save



This is a simple Python project demonstrating how to run object detection inference on an image using the pretrained YOLOv8 model from the Ultralytics library. The script performs the following:



\- Loads a pretrained YOLOv8 model (`yolov8n.pt`).

\- Runs inference on a given image (local path or URL).

\- Displays the annotated image with detected bounding boxes using OpenCV.

\- Saves the annotated result image to disk in the default folder (`runs/detect/predict/`).

\- Prints the path where the result image is saved.



---



\## Run



yolo\_inference.py



\## Requirements



\- Python 3.7+

\- Ultralytics YOLO package

\- OpenCV (`opencv-python`)



Install required packages via pip:



```bash

pip install ultralytics opencv-python

