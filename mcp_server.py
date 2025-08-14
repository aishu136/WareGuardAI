from fastapi import FastAPI, UploadFile, File
from yolo_detector import detect_on_image
from chroma_store import store_anomaly, search_anomalies
from agents import anomaly_reasoning_agent
import shutil
import os

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = FastAPI()

@app.post("/detect")
async def detect_anomalies(file: UploadFile = File(...)):
    try:
        file_path = os.path.join(UPLOAD_DIR, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        anomalies = detect_on_image(file_path)
        for a in anomalies:
            store_anomaly(file_path, f"Detected {a['cls_name']} with {a['confidence']:.2f}")

        return {"status": "success", "detections": anomalies}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.get("/search")
def search(query: str):
    try:
        return search_anomalies(query)
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/reason")
def reason(description: str):
    try:
        reasoning = anomaly_reasoning_agent(description)
        return {"status": "success", "reasoning": reasoning}
    except Exception as e:
        return {"status": "error", "message": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
