"""Build the local persistent Chroma index from the FAQ dataset."""

import json
import time
from pathlib import Path

from semantic_faq_cache.embeddings import FAQEmbedder
from semantic_faq_cache.vector_store import ChromaFAQStore

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FAQ_PATH = PROJECT_ROOT / "faqs.json"
CHROMA_PATH = PROJECT_ROOT / "chroma_data"
TTL_SECONDS = 24 * 60 * 60
POLICY_INTENTS = {
    "price",
    "pricing",
    "shipping_costs",
    "return_policy",
    "refund_policy",
}


def main() -> None:
    faqs = json.loads(FAQ_PATH.read_text(encoding="utf-8"))
    now = time.time()
    for faq in faqs:
        faq["expires_at"] = (
            now + TTL_SECONDS
            if faq["source_intent"] in POLICY_INTENTS
            else 0
        )

    embedder = FAQEmbedder()
    vectors = embedder.encode([faq["question"] for faq in faqs])

    store = ChromaFAQStore(CHROMA_PATH)
    store.upsert_faqs(faqs, vectors)

    match = store.find_nearest(vectors[0])
    print(f"Stored FAQ records: {store.count()}")
    print(f"Nearest FAQ ID for first FAQ: {match['id']}")
    print(f"Cosine similarity: {match['similarity']:.6f}")


if __name__ == "__main__":
    main()
