"""Evaluate cache thresholds against the labeled question set."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from semantic_faq_cache.embeddings import FAQEmbedder
from semantic_faq_cache.vector_store import ChromaFAQStore

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_SET_PATH = PROJECT_ROOT / "test_questions.jsonl"
FAQ_PATH = PROJECT_ROOT / "faqs.json"
THRESHOLDS = (
    0.50, 0.55, 0.60, 0.65, 0.70,
    0.75, 0.80, 0.85, 0.90, 0.95,
)


def load_questions() -> list[dict]:
    with TEST_SET_PATH.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def main() -> None:
    questions = load_questions()
    if len(questions) != 100:
        raise SystemExit(f"Expected 100 labeled questions; found {len(questions)}")

    embedder = FAQEmbedder()
    faqs = json.loads(FAQ_PATH.read_text(encoding="utf-8"))
    faq_vectors = embedder.encode([faq["question"] for faq in faqs])
    observations = []

    # Use a temporary index containing only the 30 approved FAQs. This keeps
    # interactive runtime cache entries out of the benchmark and preserves
    # the user's persistent Chroma collection.
    with TemporaryDirectory(prefix="semantic-faq-eval-") as temporary_dir:
        store = ChromaFAQStore(Path(temporary_dir))
        store.upsert_faqs(faqs, faq_vectors)

        for item in questions:
            started = perf_counter()
            vector = embedder.encode([item["question"]])[0]
            match = store.find_nearest(vector)
            latency_ms = (perf_counter() - started) * 1000
            observations.append(
                {
                    "expected_faq_id": item["expected_faq_id"],
                    "nearest_faq_id": match["id"] if match else None,
                    "similarity": match["similarity"] if match else None,
                    "latency_ms": latency_ms,
                }
            )

    average_latency_ms = sum(row["latency_ms"] for row in observations) / len(
        observations
    )
    print("Threshold | Hit rate | False hits | Avg latency (ms)")
    print("----------|----------|------------|-----------------")

    for threshold in THRESHOLDS:
        hits = [
            row
            for row in observations
            if row["similarity"] is not None and row["similarity"] >= threshold
        ]
        false_hits = sum(
            row["nearest_faq_id"] != row["expected_faq_id"] for row in hits
        )
        hit_rate = len(hits) / len(questions) * 100
        print(
            f"{threshold:.2f}      | {hit_rate:6.1f}%  | {false_hits:10d} | "
            f"{average_latency_ms:15.2f}"
        )


if __name__ == "__main__":
    main()
