from sentence_transformers import SentenceTransformer
from src.pruning.pipeline import context_pruning_pipeline

embedding_model = None


def get_embedding_model():
    global embedding_model
    if embedding_model is None:
        print("[INFO] Loading embedding model...")
        embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    return embedding_model


def answer_question(
    user_question,
    user_class,
    retriever,
    llm_client,
    top_k=20
):
    """
    Full QA pipeline with context pruning
    """
    retrieved = retriever.search(user_question, top_k=top_k)

    class_filtered = [
        r for r in retrieved
        if r["class"] == user_class
    ]

    if not class_filtered:
        return (
            "I could not find a theory explanation for this topic "
            "in the selected NCERT class.",
            []
        )

    texts = [r["text"] for r in class_filtered]

    model = get_embedding_model()
    chunk_embs = model.encode(texts)
    query_emb = model.encode([user_question])[0]

    pruned_chunks = context_pruning_pipeline(
        user_question,
        class_filtered,
        query_emb,
        chunk_embs
    )

    if not pruned_chunks:
        return (
            "I could not find relevant theory content for this question.",
            []
        )

    context_blocks = []

    for r in pruned_chunks:
        context_blocks.append(
            f"[NCERT Class {r['class']} | {r['subject']}]\n{r['text']}"
        )

    context_text = "\n\n".join(context_blocks)

    prompt = f"""
You are an NCERT textbook theory assistant.

Rules:
- Use ONLY the provided NCERT context.
- Answer ONLY from theory explanations.
- Ignore examples, exercises, activities, stories.
- Be concise and textbook-like (3-6 sentences).
- Do NOT add external knowledge.

If theory is not clearly available, say:
"The theory explanation is not available in the provided NCERT content."

Context:
{context_text}

Question:
{user_question}

Answer:
""".strip()

    answer = llm_client.generate(prompt)

    return answer.strip(), pruned_chunks
