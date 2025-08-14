from ultralytics import YOLO
import os
from typing import List, Dict, Any
from config import YOLO_MODEL

# Lazy singleton
_model = None

def _get_model():
    global _model
    if _model is None:
        _model = YOLO(YOLO_MODEL)
    return _model

def detect_on_image(image_path: str) -> List[Dict[str, Any]]:
    """
    Run YOLOv8 on a single image and return a list of detections.
    Each detection: {cls_name, conf, x1,y1,x2,y2}
    """
    model = _get_model()
    results = model.predict(source=image_path, verbose=False)
    dets = []
    for r in results:
        names = model.names
        for xyxy, cls, conf in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf):
            dets.append({
                "cls_name": names[int(cls)],
                "confidence": float(conf),
                "x1": int(xyxy[0]),
                "y1": int(xyxy[1]),
                "x2": int(xyxy[2]),
                "y2": int(xyxy[3]),
            })
    return dets
