"""Tạo vector embedding bằng Sentence Transformers, tự chọn GPU nếu có."""
import torch
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL


def embed_texts(texts, model_name=EMBEDDING_MODEL, batch_size=32):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_name, device=device)
    vectors = model.encode(
        list(texts), batch_size=batch_size, show_progress_bar=True,
        convert_to_numpy=True, normalize_embeddings=True,
    )
    return vectors.astype("float32", copy=False)
