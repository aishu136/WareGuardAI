from fastapi import FastAPI, UploadFile, File
from agents import create_agent, connect_multiple_agents
from embeddings import ChromaEmbedding
from utils import detect_and_store
from config import MODEL_CHOICES, DEFAULT_MODEL

app = FastAPI()
chroma = ChromaEmbedding()

# Create agents
agent1 = create_agent("Agent1", DEFAULT_MODEL)
agent2 = create_agent("Agent2", DEFAULT_MODEL)
agents = connect_multiple_agents([agent1, agent2])

@app.post("/upload/")
async def upload_image(file: UploadFile = File(...), model_choice: str = DEFAULT_MODEL):
    file_location = f"temp/{file.filename}"
    with open(file_location, "wb") as f:
        f.write(await file.read())

    detections, embedding = detect_and_store(file_location, chroma)
    chroma.add_embedding(file_location, embedding)

    # Let multiple agents analyze
    responses = []
    for agent in agents:
        resp = agent.run(input_text=f"Analyze anomalies in {file.filename}")
        responses.append({agent.name: resp})

    return {"detections": detections, "analysis": responses}
