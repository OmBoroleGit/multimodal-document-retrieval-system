
from retrieval_contract import Chunk


def retrieve(query: str, filters: dict | None = None, k: int = 5) -> list[Chunk]:
    """
    Temporary mock retrieval.
    Replace with Dolsy's actual retrieval implementation during integration.
    """

    sample_chunks = [
        Chunk(
            chunk_id="doc001_p1_1",
            text="The e-commerce marketplace reported 18% year-on-year GMV growth in FY2025.",
            modality="text",
            doc_id="doc001",
            doc_title="Sample Annual Report",
            page=1,
            score=0.95,
            metadata={"doc_type": "annual_report", "company": "Sample Marketplace", "year": 2025}
        ),
        Chunk(
            chunk_id="doc002_p5_1",
            text="| Category | Growth |\\n|---|---|\\n| Electronics | 20% |\\n| Fashion | 15% |",
            modality="table",
            doc_id="doc002",
            doc_title="Sample Investor Presentation",
            page=5,
            score=0.89,
            metadata={"doc_type": "investor_presentation", "topic": "category_growth", "year": 2025}
        ),
        Chunk(
            chunk_id="doc003_p8_1",
            text="Image description: Bar chart comparing marketplace sales across three regions.",
            modality="image",
            doc_id="doc003",
            doc_title="Sample Industry Report",
            page=8,
            score=0.84,
            metadata={"doc_type": "industry_report", "topic": "regional_sales", "year": 2025}
        )
    ]

    return sample_chunks[:k]
