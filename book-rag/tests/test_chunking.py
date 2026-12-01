"""Kiểm thử chia văn bản thành các đoạn có overlap."""
from src.chunking import chunk_text


def test_chunks_have_expected_size_and_overlap():
    chunks = chunk_text("abcdefghij", size=6, overlap=2)
    assert chunks == ["abcdef", "efghij"]
