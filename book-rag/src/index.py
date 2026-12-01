"""Tạo, lưu và nạp chỉ mục FAISS cùng artifact."""
import faiss
import numpy as np
import pandas as pd

from config import ARTIFACTS_DIR


def save_index(vectors, chunks, directory=ARTIFACTS_DIR):
    directory.mkdir(parents=True, exist_ok=True)
    vectors = np.asarray(vectors, dtype="float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    # faiss.write_index uses a narrow Windows path API and can fail when the
    # project path contains Vietnamese characters. Serialize in memory and let
    # pathlib write the bytes using Windows' Unicode-aware filesystem API.
    (directory / "faiss.index").write_bytes(faiss.serialize_index(index).tobytes())
    np.save(directory / "vecs.npy", vectors)
    chunks.to_pickle(directory / "chunks.pkl")
    return index


def load_index(directory=ARTIFACTS_DIR):
    serialized = np.frombuffer((directory / "faiss.index").read_bytes(), dtype="uint8")
    index = faiss.deserialize_index(serialized)
    chunks = pd.read_pickle(directory / "chunks.pkl")
    return index, chunks
