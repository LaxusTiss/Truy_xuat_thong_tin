"""Tải và làm sạch dataset UVB."""
from datasets import load_dataset

from config import DATASET_NAME, DATASET_SPLIT, DATASET_SUBSET


def load_books(subset=DATASET_SUBSET):
    """Tải split train, loại sách thiếu nội dung và lấy mẫu tùy chọn."""
    dataset = load_dataset(DATASET_NAME, split=DATASET_SPLIT)
    books = dataset.to_pandas()
    if "content" not in books.columns:
        raise ValueError(f"Dataset không có cột 'content': {list(books.columns)}")

    books = books.dropna(subset=["content"]).reset_index(drop=True)
    books["content"] = books["content"].astype(str)
    books["n_chars"] = books["content"].str.len()
    if subset is not None and subset < len(books):
        books = books.sample(n=subset, random_state=0).reset_index(drop=True)
    return books
