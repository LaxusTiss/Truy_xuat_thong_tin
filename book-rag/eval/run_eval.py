"""Evaluate book retrieval with Recall@K from eval/questions.json.

Each question needs a `question` and one or more relevant `book_id` values.
"""
import argparse
import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import TOP_K
from src.index import load_index
from src.search import TERM_ANALYZERS, search


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=TOP_K, help="K for Recall@K")
    parser.add_argument(
        "--analyzer", choices=TERM_ANALYZERS, default="syllable",
        help="BM25 term analysis: syllable, word, or hybrid",
    )
    parser.add_argument("--questions", type=Path, default=Path(__file__).with_name("questions.json"))
    args = parser.parse_args()
    if args.k <= 0:
        parser.error("--k phải lớn hơn 0")
    questions = json.loads(args.questions.read_text(encoding="utf-8-sig"))
    if not questions:
        raise SystemExit("Chưa có câu hỏi đánh giá. Xem eval/question.example.json để biết định dạng.")

    index, chunks = load_index()
    recalls = []
    reciprocal_ranks = []
    ndcgs = []
    for item in questions:
        raw_relevant = item["book_id"]
        relevant = {str(value) for value in raw_relevant} if isinstance(raw_relevant, list) else {str(raw_relevant)}
        ranked_books = [
            str(value)
            for value in search(
                item["question"], index, chunks, args.k, analyzer=args.analyzer
            )["book_id"]
        ]
        found = set(ranked_books)

        # Recall considers all relevant books, while rank metrics use the first
        # occurrence of each book in the retrieved chunk list.
        recalls.append(len(relevant & found) / len(relevant))
        unique_ranked_books = list(dict.fromkeys(ranked_books))
        relevant_ranks = [
            rank for rank, book_id in enumerate(unique_ranked_books, start=1)
            if book_id in relevant
        ]
        reciprocal_ranks.append(1 / relevant_ranks[0] if relevant_ranks else 0.0)

        dcg = sum(1 / math.log2(rank + 1) for rank in relevant_ranks)
        ideal_relevant_count = min(len(relevant), len(unique_ranked_books))
        idcg = sum(1 / math.log2(rank + 1) for rank in range(1, ideal_relevant_count + 1))
        ndcgs.append(dcg / idcg if idcg else 0.0)

        print(f"{'HIT' if relevant_ranks else 'MISS'}: {item['question']}")

    count = len(questions)
    print(f"Recall@{args.k}: {sum(recalls) / count:.3f}")
    print(f"MRR@{args.k}: {sum(reciprocal_ranks) / count:.3f}")
    print(f"nDCG@{args.k}: {sum(ndcgs) / count:.3f}")
    print(f"Term analyzer: {args.analyzer}")


if __name__ == "__main__":
    main()
