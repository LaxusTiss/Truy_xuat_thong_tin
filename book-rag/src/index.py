"""Create, save, and load FAISS indexes and their chunk metadata."""
import faiss
import numpy as np
import pandas as pd

from config import ARTIFACTS_DIR


def save_index(vectors, chunks, directory=ARTIFACTS_DIR):
    directory.mkdir(parents=True, exist_ok=True)
    vectors = np.asarray(vectors, dtype="float32")
    if vectors.ndim != 2 or len(vectors) == 0:
        raise ValueError("vectors phải là ma trận 2D không rỗng")
    if len(vectors) != len(chunks):
        raise ValueError("Số vector phải bằng số chunk")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    # Use Python's Unicode-aware file APIs for project paths on Windows.
    (directory / "faiss.index").write_bytes(faiss.serialize_index(index).tobytes())
    np.save(directory / "vecs.npy", vectors)
    chunks.to_pickle(directory / "chunks.pkl")
    return index


def load_index(directory=ARTIFACTS_DIR):
    index_path = directory / "faiss.index"
    chunks_path = directory / "chunks.pkl"
    if not index_path.exists() or not chunks_path.exists():
        raise FileNotFoundError("Chưa có index. Hãy chạy: python scripts/build_index.py")
    serialized = np.frombuffer(index_path.read_bytes(), dtype="uint8")
    index = faiss.deserialize_index(serialized)
    chunks = pd.read_pickle(chunks_path)
    if index.ntotal != len(chunks):
        raise ValueError("Index và chunks không khớp; hãy chạy scripts/build_index.py")
    return index, chunks
