"""Embed the canonical FAQ questions and report basic diagnostics."""

import json
from pathlib import Path

import numpy as np

from semantic_faq_cache.embeddings import FAQEmbedder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FAQ_PATH = PROJECT_ROOT / "faqs.json"


def main() -> None:
    faqs = json.loads(FAQ_PATH.read_text(encoding="utf-8"))
    questions = [faq["question"] for faq in faqs]
    embedder = FAQEmbedder()
    vectors = embedder.encode(questions)
    norms = np.linalg.norm(vectors, axis=1)

    print(f"Questions embedded: {len(questions)}")
    print(f"Vector shape: {vectors.shape}")
    print(f"Vector norm range: {norms.min():.6f} to {norms.max():.6f}")


if __name__ == "__main__":
    main()
