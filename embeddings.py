from langchain.embeddings import HuggingFaceEmbeddings
import chromadb

class ChromaEmbedding:
    def __init__(self, db_path="./chroma_db"):
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.create_collection(name="warehouse_images")

    def add_embedding(self, image_path, embedding):
        self.collection.add(
            documents=[image_path],
            embeddings=[embedding],
            ids=[image_path]
        )

    def query(self, embedding, n=5):
        results = self.collection.query(
            query_embeddings=[embedding],
            n_results=n
        )
        return results
