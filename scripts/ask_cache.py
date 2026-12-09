"""Ask one question through the semantic FAQ cache."""

from pathlib import Path

from semantic_faq_cache.cache_service import SemanticFAQCache
from semantic_faq_cache.embeddings import FAQEmbedder
from semantic_faq_cache.vector_store import ChromaFAQStore

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHROMA_PATH = PROJECT_ROOT / "chroma_data"


def main() -> None:
    question = input("Question: ").strip()
    if not question:
        raise SystemExit("Please enter a question.")

    cache = SemanticFAQCache(
        store=ChromaFAQStore(CHROMA_PATH),
        embedder=FAQEmbedder(),
    )
    result = cache.answer(question)

    print(f"Cache hit: {result['cache_hit']}")
    print(f"Similarity: {result['similarity']}")
    print(f"Source: {result['source']}")
    print(f"Latency: {result['latency_ms']} ms")
    print(
        "Tokens (input/output/total): "
        f"{result['input_tokens']}/{result['output_tokens']}/"
        f"{result['input_tokens'] + result['output_tokens']}"
    )
    print(f"Answer: {result['answer']}")


if __name__ == "__main__":
    main()
