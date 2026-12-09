"""Route questions to the semantic cache or the local Ollama model."""

import re
import time
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import ollama

from semantic_faq_cache.embeddings import FAQEmbedder
from semantic_faq_cache.request_logger import append_request
from semantic_faq_cache.vector_store import ChromaFAQStore

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REQUEST_LOG = PROJECT_ROOT / "logs" / "requests.jsonl"
NEGATION_WORDS = {"not", "no", "never", "nahi", "mat"}
PERSONAL_LOOKUP_RE = re.compile(
    r"\b(?:where is|where's|track|status of|update on)\s+"
    r"(?:my|mera|meri|mere)\s+"
    r"(?:order|shipment|delivery|refund)\b",
    re.IGNORECASE,
)
USER_SPECIFIC_PATTERNS = (
    re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"),
    re.compile(r"(?<!\w)\+?\d[\d\s().-]{7,}\d(?!\w)"),
    re.compile(
        r"\b(?:order|tracking|shipment|invoice)\s*"
        r"(?:number|no\.?|id|#)\s*[:#-]?\s*[A-Z0-9-]{4,}\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:my name is|mera naam(?: hai)?)\s+[A-Z][a-z]+\b",
        re.IGNORECASE,
    ),
)


def has_negation(text: str) -> bool:
    words = set(re.findall(r"\b[\w']+\b", text.casefold()))
    return bool(words & NEGATION_WORDS)


def has_user_specific_data(text: str) -> bool:
    return any(pattern.search(text) for pattern in USER_SPECIFIC_PATTERNS)


def is_personal_lookup(question: str) -> bool:
    return PERSONAL_LOOKUP_RE.search(question) is not None


SYSTEM_PROMPT = (
    "You are a helpful assistant for a fictional online store. "
    "Answer briefly, using English or Hinglish to match the customer. "
    "Do not invent store-specific timelines, prices, fees, or policy rules. "
    "If a detail is unknown, say so and direct the customer to the relevant "
    "policy page or customer service."
)


class SemanticFAQCache:
    def __init__(
        self,
        store: ChromaFAQStore,
        embedder: FAQEmbedder,
        model: str = "qwen3:4b",
        threshold: float = 0.80,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.model = model
        self.threshold = threshold

    def answer(self, question: str) -> dict:
        started = perf_counter()
        vector = self.embedder.encode([question])[0]
        personal_request = (
            is_personal_lookup(question) or has_user_specific_data(question)
        )
        match = None if personal_request else self.store.find_nearest(vector)
        negation_guard_triggered = (
            match is not None
            and has_negation(question) != has_negation(match["question"])
        )
        input_tokens = 0
        output_tokens = 0
        user_specific_cache_skipped = False

        if (
            match
            and not negation_guard_triggered
            and match["similarity"] >= self.threshold
        ):
            result = {
                "answer": match["answer"],
                "cache_hit": True,
                "similarity": match["similarity"],
                "source": "cache",
            }
        else:
            response = ollama.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": question},
                ],
                options={"temperature": 0.2},
            )
            generated_answer = response.message.content
            input_tokens = response.prompt_eval_count or 0
            output_tokens = response.eval_count or 0

            safe_to_cache = (
                not personal_request
                and not has_user_specific_data(generated_answer)
            )
            user_specific_cache_skipped = not safe_to_cache
            if safe_to_cache:
                self.store.upsert_faqs(
                    [
                        {
                            "id": f"runtime_{uuid4().hex}",
                            "source_intent": "runtime",
                            "question": question,
                            "answer": generated_answer,
                            "expires_at": time.time() + 24 * 60 * 60,
                        }
                    ],
                    vector.reshape(1, -1),
                )

            result = {
                "answer": generated_answer,
                "cache_hit": False,
                "similarity": match["similarity"] if match else None,
                "source": "ollama",
            }

        result["latency_ms"] = round((perf_counter() - started) * 1000, 2)
        result["input_tokens"] = input_tokens
        result["output_tokens"] = output_tokens
        append_request(
            REQUEST_LOG,
            {
                "question": question,
                "matched_question": match["question"] if match else None,
                "cache_hit": result["cache_hit"],
                "negation_guard_triggered": negation_guard_triggered,
                "user_specific_cache_skipped": user_specific_cache_skipped,
                "similarity": result["similarity"],
                "latency_ms": result["latency_ms"],
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            },
        )
        return result
