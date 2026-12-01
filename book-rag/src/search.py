"""Tìm các đoạn liên quan bằng FAISS."""
from src.embedder import embed_texts


def search(query, index, chunks, top_k=3):
    if top_k <= 0:
        raise ValueError("top_k phải lớn hơn 0")
    query_vector = embed_texts([query])
    scores, positions = index.search(query_vector, min(top_k, index.ntotal))
    valid = positions[0] >= 0
    results = chunks.iloc[positions[0][valid]].copy()
    results["score"] = scores[0][valid]
    return results.reset_index(drop=True)
