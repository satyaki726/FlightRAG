from pathlib import Path
import chromadb
import uuid
from app.semantic_chunker import semantic_chunk

script_dir = Path(__file__).resolve().parent
data_folder = script_dir.parent / "chroma_db"

client = chromadb.PersistentClient(data_folder)
collection = client.get_or_create_collection(
    name="flight_collection",
    configuration={
        "hnsw": {
            "space": "cosine",
            "ef_construction": 200
        }
    }
)


def insert_in_db():
    for doc in semantic_chunk():
        print(doc)
        collection.upsert(
            ids=[str(uuid.uuid4()) for _ in doc],
            documents=doc
        )