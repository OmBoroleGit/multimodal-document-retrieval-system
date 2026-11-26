
import sys
import csv
from pathlib import Path
from datetime import datetime, timezone

# Add the project root to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from prompting.answer_generator import answer
from retrieval.stub import retrieve


PROMPT_VARIANTS = [
    "zero_shot",
    "f_string",
    "three_shot",
    "jinja2",
    "react_create",
]

# Temporary test question.
# We will replace this with the approved golden questions later.
TEST_QUESTIONS = [
    "What was the GMV growth in FY2025?",
]


def run_evaluation():
    output_dir = PROJECT_ROOT / "eval"
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []

    for question_index, query in enumerate(TEST_QUESTIONS, start=1):
        print(f"\nQuestion {question_index}: {query}")

        # Retrieve temporary sample chunks
        chunks = retrieve(query)

        for variant in PROMPT_VARIANTS:
            print(f"\nRunning {variant}...")

            result = answer(
                query=query,
                chunks=chunks,
                prompt_variant=variant,
                user_id=f"evaluation_{question_index}_{variant}"
            )

            total_tokens = (
                result["tokens_in"] + result["tokens_out"]
            )

            results.append({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "question": query,
                "prompt_variant": variant,
                "answer": result["answer"],
                "citations": ", ".join(result["citations"]),
                "tokens_in": result["tokens_in"],
                "tokens_out": result["tokens_out"],
                "total_tokens": total_tokens,
                "latency_s": result["latency_s"],
                "refused": result["refused"],
                "model": result.get("model", ""),
                "data_source": "mock_stub"
            })

            print(f"Tokens: {total_tokens}")
            print(f"Latency: {result['latency_s']} seconds")
            print(f"Refused: {result['refused']}")

    if not results:
        print("No evaluation results were generated.")
        return

    output_path = output_dir / "prompt_ablation_results.csv"

    fieldnames = list(results[0].keys())

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 45)
    print("EVALUATION COMPLETED")
    print("=" * 45)
    print(f"Total evaluations: {len(results)}")
    print(f"Results saved to: {output_path}")
    print("Data source: MOCK STUB (not final corpus results)")


if __name__ == "__main__":
    run_evaluation()
