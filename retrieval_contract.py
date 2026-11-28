"""Retrieval contract: retrieve(query, filters=None, k=5) -> list[Chunk].
Implemented in retrieval/rag_retrieval.py. The index and chunks live on Drive (genai_a2/),
not in this repo. Set RETRIEVAL_CONFIG to the path of genai_a2/retrieval_config.json."""
import os
from retrieval.rag_retrieval import Chunk, load_retriever

DEFAULT_CONFIG = '/content/drive/MyDrive/genai_a2/retrieval_config.json'   # Colab path
_retriever = None


def retrieve(query: str, filters: dict | None = None, k: int = 5) -> list[Chunk]:
    """Shared retrieval interface: hybrid dense + BM25 retriever over the multimodal index."""
    global _retriever
    if _retriever is None:                      # load once, on first call
        _retriever = load_retriever(os.environ.get('RETRIEVAL_CONFIG', DEFAULT_CONFIG))
    return _retriever.retrieve(query, filters=filters, k=k)
