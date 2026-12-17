"""Phase 3: embedding wrapper around fastembed (ONNX, CPU, no PyTorch)."""

import logging
from functools import lru_cache

import numpy as np
from fastembed import TextEmbedding

from data_job_market_analyzer.config import EMBED_MODEL

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _model() -> TextEmbedding:
    """Load the embedding model once per process."""
    logger.info("Loading embedding model %s", EMBED_MODEL)
    return TextEmbedding(model_name=EMBED_MODEL)


def embed_texts(texts: list[str], batch_size: int = 256) -> np.ndarray:
    """Embed texts and return an (n, 384) L2-normalised float32 array."""
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)
    vectors = np.array(list(_model().embed(texts, batch_size=batch_size)), dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)
