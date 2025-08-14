import os
from yolo_detector import YOLODetector

yolo = YOLODetector()

def detect_and_store(image_path, embedding_func):
    detections = yolo.detect(image_path)
    embedding = embedding_func.embed_image(image_path)  # assume embed_image exists
    return detections, embedding
