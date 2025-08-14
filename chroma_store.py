# chroma_store.py
import chromadb
from chromadb.utils import embedding_functions
from typing import Dict, Any
from config import VECTOR_DB_DIR

hf_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

client = chromadb.PersistentClient(path=VECTOR_DB_DIR)
collection = client.get_or_create_collection(
    name="warehouse_docs",
    embedding_function=hf_ef
)

def upsert_doc(doc_id: str, text: str, metadata: Dict[str, Any]) -> None:
    collection.upsert(
        ids=[doc_id],
        documents=[text],
        metadatas=[metadata]
    )

def query_similar(query_text: str, k: int = 5):
    return collection.query(
        query_texts=[query_text],
        n_results=k
    )

def store_anomaly(anomaly_id: str, description: str, image_path: str) -> None:
    metadata = {"type": "anomaly", "image_path": image_path}
    upsert_doc(anomaly_id, description, metadata)

def search_anomalies(query: str, k: int = 5) -> Dict[str, Any]:
    return query_similar(query, k)
