from sklearn.metrics.pairwise import cosine_similarity


def semantic_filter(query_emb, chunk_embs, chunks, top_k=10):
    sims = cosine_similarity([query_emb], chunk_embs)[0]

    scored = list(zip(chunks, sims))
    scored.sort(key=lambda x: x[1], reverse=True)

    return [c for c, _ in scored[:top_k]]