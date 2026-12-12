"""Hybrid retrieval over the library's indexed book chunks."""
import math
import re
import unicodedata
from collections import Counter

import numpy as np

from src.embedder import embed_texts

_BM25_CHUNKS = None
_BM25_ANALYZER = None
_BM25_INDEX = None


TERM_ANALYZERS = ("syllable", "word", "hybrid")

# A small editable list of Vietnamese function words. Polarity terms such as
# "không" and "chưa" are intentionally kept because they can change meaning.
VI_STOPWORDS = frozenset({
    "các", "của", "để", "đến", "đó", "đây", "đã", "đang", "do", "khi",
    "kia", "là", "mà", "mỗi", "một", "này", "nếu", "như", "những", "nọ",
    "ở", "sau", "sẽ", "tại", "theo", "thì", "trên", "trong", "từ", "và",
    "vẫn", "về", "với", "vừa", "ấy", "bởi", "bằng", "cả", "cho", "ngoài",
})


def _tokens(text, analyzer="syllable"):
    """Tokenize Vietnamese text as syllables, segmented words, or both."""
    # NFC makes canonically equivalent Vietnamese strings use the same code
    # points, whether their diacritics were entered precomposed or decomposed.
    text = unicodedata.normalize("NFC", str(text)).casefold()
    syllables = re.findall(r"\w+", text, flags=re.UNICODE)
    if analyzer == "syllable":
        return [term for term in syllables if term not in VI_STOPWORDS]
    if analyzer not in TERM_ANALYZERS:
        raise ValueError(f"analyzer phải thuộc một trong: {', '.join(TERM_ANALYZERS)}")

    try:
        from underthesea import word_tokenize
    except ImportError as exc:
        raise ImportError("Cần cài underthesea để dùng analyzer 'word' hoặc 'hybrid'.") from exc

    segmented = word_tokenize(text, format="text")
    words = re.findall(r"[\w]+(?:_[\w]+)*", segmented, flags=re.UNICODE)
    if analyzer == "word":
        return [term for term in words if term not in VI_STOPWORDS]
    # Keep all syllables and add multi-syllable terms, without double-counting
    # single-syllable words that already occur in the syllable stream.
    return (
        [term for term in syllables if term not in VI_STOPWORDS]
        + [word for word in words if "_" in word and word not in VI_STOPWORDS]
    )


class _BM25:
    """Small BM25 scorer to keep retrieval usable without extra packages."""
    def __init__(self, documents, analyzer="syllable", k1=1.5, b=0.75):
        self.documents = [_tokens(text, analyzer) for text in documents]
        self.term_counts = [Counter(doc) for doc in self.documents]
        self.lengths = [len(doc) for doc in self.documents]
        self.average_length = sum(self.lengths) / max(len(self.lengths), 1)
        self.k1 = k1
        self.b = b
        frequencies = Counter(term for doc in self.term_counts for term in doc)
        self.idf = {
            term: math.log(1 + (len(self.documents) - freq + 0.5) / (freq + 0.5))
            for term, freq in frequencies.items()
        }

    def get_scores(self, query_tokens):
        scores = np.zeros(len(self.documents), dtype="float64")
        for term in query_tokens:
            idf = self.idf.get(term, 0.0)
            if not idf:
                continue
            for i, counts in enumerate(self.term_counts):
                frequency = counts.get(term, 0)
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * self.lengths[i] / max(self.average_length, 1)
                )
                scores[i] += idf * frequency * (self.k1 + 1) / max(denominator, 1e-12)
        return scores


def _get_bm25(chunks, analyzer):
    global _BM25_CHUNKS, _BM25_ANALYZER, _BM25_INDEX
    if _BM25_CHUNKS is not chunks or _BM25_ANALYZER != analyzer:
        _BM25_CHUNKS = chunks
        _BM25_ANALYZER = analyzer
        _BM25_INDEX = _BM25(chunks["text"], analyzer=analyzer)
    return _BM25_INDEX


def search(query, index, chunks, top_k=3, rrf_k=60, analyzer="syllable"):
    """Merge semantic and keyword rankings with reciprocal-rank fusion."""
    if top_k <= 0:
        raise ValueError("top_k phải lớn hơn 0")
    if not str(query).strip():
        raise ValueError("Câu hỏi không được để trống")
    if analyzer not in TERM_ANALYZERS:
        raise ValueError(f"analyzer phải thuộc một trong: {', '.join(TERM_ANALYZERS)}")
    if chunks.empty or index.ntotal == 0:
        return chunks.head(0).assign(score=[])
    if index.ntotal != len(chunks):
        raise ValueError("Index và chunks không khớp; hãy chạy scripts/build_index.py")

    count = len(chunks)
    vector_scores, vector_positions = index.search(embed_texts([query]), count)
    lexical_positions = _get_bm25(chunks, analyzer).get_scores(
        _tokens(query, analyzer)
    ).argsort()[::-1]

    fused = {}
    for rank, position in enumerate(vector_positions[0], start=1):
        if position >= 0:
            fused[int(position)] = fused.get(int(position), 0.0) + 1 / (rrf_k + rank)
    for rank, position in enumerate(lexical_positions, start=1):
        fused[int(position)] = fused.get(int(position), 0.0) + 1 / (rrf_k + rank)

    positions = sorted(fused, key=fused.get, reverse=True)[:min(top_k, count)]
    results = chunks.iloc[positions].copy()
    results["score"] = [fused[position] for position in positions]
    results["vector_score"] = [float(vector_scores[0][position]) for position in positions]
    return results.reset_index(drop=True)
