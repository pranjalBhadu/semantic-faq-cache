"""Persistent Chroma storage for FAQ vectors and metadata."""

import time
from pathlib import Path
from typing import Any

import chromadb
import numpy as np

COLLECTION_NAME = "faq_cache"


class ChromaFAQStore:
    """Store FAQ records and retrieve their nearest vector match."""

    def __init__(self, directory: Path) -> None:
        client = chromadb.PersistentClient(path=str(directory))
        self._collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
        )

    def upsert_faqs(
        self, faqs: list[dict[str, Any]], vectors: np.ndarray
    ) -> None:
        if len(faqs) != len(vectors):
            raise ValueError("FAQ and embedding counts must match")

        self._collection.upsert(
            ids=[faq["id"] for faq in faqs],
            documents=[faq["question"] for faq in faqs],
            metadatas=[
                {
                    "answer": faq["answer"],
                    "source_intent": faq["source_intent"],
                    "expires_at": faq.get("expires_at", 0),
                }
                for faq in faqs
            ],
            embeddings=vectors.tolist(),
        )

    def find_nearest(self, vector: np.ndarray) -> dict[str, Any] | None:
        while self._collection.count() > 0:
            result = self._collection.query(
                query_embeddings=[vector.tolist()],
                n_results=1,
                include=["documents", "metadatas", "distances"],
            )

            if not result["ids"] or not result["ids"][0]:
                return None

            record_id = result["ids"][0][0]
            metadata = result["metadatas"][0][0]
            expires_at = metadata.get("expires_at")
            is_expired = (
                metadata.get("source_intent") == "runtime"
                and expires_at is None
            ) or (
                expires_at not in (None, 0)
                and expires_at <= time.time()
            )

            if is_expired:
                self._collection.delete(ids=[record_id])
                continue

            return {
                "id": record_id,
                "question": result["documents"][0][0],
                "answer": metadata["answer"],
                "source_intent": metadata["source_intent"],
                "similarity": 1.0 - float(result["distances"][0][0]),
            }

        return None

    def count(self) -> int:
        return self._collection.count()
