def curriculum_filter(query, chunks):
    query_words = query.lower().split()

    filtered = [
        c for c in chunks
        if any(word in c["text"].lower() for word in query_words)
    ]

    return filtered if filtered else chunks