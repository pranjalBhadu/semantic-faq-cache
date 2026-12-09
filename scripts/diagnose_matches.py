"""Write per-question cache match diagnostics to CSV."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from semantic_faq_cache.embeddings import FAQEmbedder
from semantic_faq_cache.vector_store import ChromaFAQStore

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FAQ_PATH = PROJECT_ROOT / "faqs.json"
TEST_SET_PATH = PROJECT_ROOT / "test_questions.jsonl"
REPORT_PATH = PROJECT_ROOT / "reports" / "threshold_diagnostics.csv"
THRESHOLD = 0.75


def main() -> None:
    faqs = json.loads(FAQ_PATH.read_text(encoding="utf-8"))
    with TEST_SET_PATH.open(encoding="utf-8") as file:
        questions = [json.loads(line) for line in file if line.strip()]

    embedder = FAQEmbedder()
    faq_vectors = embedder.encode([faq["question"] for faq in faqs])

    with TemporaryDirectory(prefix="semantic-faq-diagnose-") as temporary_dir:
        store = ChromaFAQStore(Path(temporary_dir))
        store.upsert_faqs(faqs, faq_vectors)

        rows = []
        for item in questions:
            vector = embedder.encode([item["question"]])[0]
            match = store.find_nearest(vector)
            expected_id = item["expected_faq_id"]
            nearest_id = match["id"] if match else ""
            similarity = match["similarity"] if match else None
            accepted = similarity is not None and similarity >= THRESHOLD

            if expected_id == "none":
                outcome = "false_hit" if accepted else "correct_reject"
            elif accepted and nearest_id == expected_id:
                outcome = "correct_hit"
            elif accepted:
                outcome = "false_hit"
            elif nearest_id == expected_id:
                outcome = "below_threshold"
            else:
                outcome = "wrong_nearest_below_threshold"

            rows.append(
                {
                    "test_id": item["test_id"],
                    "question": item["question"],
                    "expected_faq_id": expected_id,
                    "nearest_faq_id": nearest_id,
                    "nearest_faq_question": match["question"] if match else "",
                    "similarity": f"{similarity:.6f}" if similarity is not None else "",
                    "threshold": THRESHOLD,
                    "outcome": outcome,
                }
            )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with REPORT_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"Diagnostic rows: {len(rows)}")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
