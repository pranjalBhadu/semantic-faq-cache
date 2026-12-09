"""Create normalized multilingual sentence embeddings."""

from collections.abc import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class FAQEmbedder:
    """Load the embedding model once and reuse it for each batch."""

    def __init__(self) -> None:
        self._model = SentenceTransformer(MODEL_NAME, device="cpu")

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return unit-length vectors, so dot product gives cosine similarity."""
        return self._model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
