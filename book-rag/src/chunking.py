"""Split book text into overlapping chunks while retaining its metadata."""
import pandas as pd

from config import CHUNK_OVERLAP, CHUNK_SIZE, MIN_CHUNK_CHARS


def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Cần size > overlap >= 0")
    text = str(text).strip()
    if not text:
        return []
    step = size - overlap
    return [text[i:i + size] for i in range(0, max(len(text) - overlap, 1), step)]


def chunk_books(books):
    rows = []
    for _, book in books.iterrows():
        for chunk_no, text in enumerate(chunk_text(book["content"])):
            if len(text.strip()) <= MIN_CHUNK_CHARS:
                continue
            rows.append({
                "book_id": book.get("id", book.name),
                "title": book.get("title", "Không rõ tiêu đề"),
                "author": book.get("author", "Không rõ tác giả"),
                "chunk_no": chunk_no,
                "text": text,
            })
    return pd.DataFrame(rows, columns=["book_id", "title", "author", "chunk_no", "text"])

