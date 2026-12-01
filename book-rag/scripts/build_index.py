"""Chạy pipeline dataset → chunks → embeddings → FAISS."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_books
from src.chunking import chunk_books
from src.embedder import embed_texts
from src.index import save_index


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    books = load_books()
    chunks = chunk_books(books)
    if chunks.empty:
        raise RuntimeError("Không tạo được chunk nào từ dataset.")
    vectors = embed_texts(chunks["text"].tolist())
    save_index(vectors, chunks)
    print(f"Đã lập chỉ mục {len(books)} sách, {len(chunks)} đoạn.")


if __name__ == "__main__":
    main()
