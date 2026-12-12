"""Create text embeddings with a cached Sentence Transformers model."""
from functools import lru_cache

import torch
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL


@lru_cache(maxsize=2)
def _load_model(model_name, device):
    return SentenceTransformer(model_name, device=device)


def embed_texts(texts, model_name=EMBEDDING_MODEL, batch_size=32):
    texts = [str(text) for text in texts]
    if not texts:
        raise ValueError("Cần ít nhất một văn bản để tạo embedding")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = _load_model(model_name, device)
    vectors = model.encode(
        texts, batch_size=batch_size, show_progress_bar=len(texts) > 1,
        convert_to_numpy=True, normalize_embeddings=True,
    )
    return vectors.astype("float32", copy=False)
