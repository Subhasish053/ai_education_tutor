import faiss
import json
import numpy as np
from sentence_transformers import SentenceTransformer
import os


class Retriever:
    def __init__(self):
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))

        self.FAISS_INDEX_PATH = os.path.join(BASE_DIR, "vector_store", "faiss.index")
        self.METADATA_PATH = os.path.join(BASE_DIR, "vector_store", "metadata.json")

        self.EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

        print("[INFO] Loading embedding model...")
        self.model = SentenceTransformer(self.EMBEDDING_MODEL_NAME)

        print("[INFO] Loading FAISS index...")
        self.index = faiss.read_index(self.FAISS_INDEX_PATH)

        print("[INFO] Loading metadata...")
        with open(self.METADATA_PATH, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        print(f"[INFO] Vector DB size: {self.index.ntotal}")

    def search(self, query, top_k=20):
        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=True
        )

        scores, indices = self.index.search(query_embedding, top_k)

        results = []

        for rank, idx in enumerate(indices[0]):
            if idx == -1:
                continue

            chunk = self.metadata[idx]

            results.append({
                "rank": rank + 1,
                "score": float(scores[0][rank]),
                "class": chunk["class"],
                "subject": chunk["subject"],
                "page_range": chunk.get("page_range", ""),
                "text": chunk["text"]
            })

        return results

if __name__ == "__main__":
    retriever = Retriever()

    query = input("Ask a question: ")
    results = retriever.search(query)

    print("\n--- Retrieved Context ---\n")

    for r in results:
        print(f"[{r['rank']}] Class {r['class']} | {r['subject']}")
        print(r["text"][:500])
        print("-" * 80)
