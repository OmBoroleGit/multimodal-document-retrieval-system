from typing import Literal
from pydantic import BaseModel


class Chunk(BaseModel):
    chunk_id: str
    text: str
    modality: Literal["text", "table", "image"]
    doc_id: str
    doc_title: str
    page: int
    score: float
    metadata: dict


def retrieve(
    query: str,
    filters: dict | None = None,
    k: int = 5
) -> list[Chunk]:
    """
    Shared retrieval interface.

    Temporary placeholder until Dolsy integrates
    the actual vector-store retrieval implementation.
    """
    raise NotImplementedError(
        "Retrieval will be connected by Dolsy."
    )