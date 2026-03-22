import os
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

CHUNKS_DIR = "ocr/knowledge_base/chunks"
VECTOR_STORE_DIR = "vector_store"

os.makedirs(VECTOR_STORE_DIR, exist_ok=True)

model = SentenceTransformer("all-MiniLM-L6-v2")


def load_all_chunks():
    all_chunks = []

    for class_folder in os.listdir(CHUNKS_DIR):
        class_path = os.path.join(CHUNKS_DIR, class_folder)

        if not os.path.isdir(class_path):
            continue

        for file in os.listdir(class_path):
            if not file.endswith(".json"):
                continue

            file_path = os.path.join(class_path, file)

            with open(file_path, "r", encoding="utf-8") as f:
                chunks = json.load(f)

            all_chunks.extend(chunks)

    return all_chunks


def build_faiss():
    print("[INFO] Loading chunks...")
    chunks = load_all_chunks()

    texts = [c["text"] for c in chunks]

    print("[INFO] Generating embeddings...")
    embeddings = model.encode(texts, normalize_embeddings=True)

    embeddings = np.array(embeddings).astype("float32")

    dim = embeddings.shape[1]

    print("[INFO] Building FAISS index...")
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    print("[INFO] Saving FAISS index...")
    faiss.write_index(index, f"{VECTOR_STORE_DIR}/faiss.index")

    print("[INFO] Saving metadata...")
    with open(f"{VECTOR_STORE_DIR}/metadata.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    print("[DONE] Vector store created!")


if __name__ == "__main__":
    build_faiss()