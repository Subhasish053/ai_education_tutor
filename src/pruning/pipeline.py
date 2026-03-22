from .curriculum_filter import curriculum_filter
from .semantic_filter import semantic_filter
from .reranker import rerank
from .token_pruner import token_prune


def context_pruning_pipeline(query, chunks, query_emb, chunk_embs):

    step1 = curriculum_filter(query, chunks)

    step2 = semantic_filter(query_emb, chunk_embs, step1)

    step3 = step2 #rerank(query, step2)

    final = token_prune(step3)

    return final