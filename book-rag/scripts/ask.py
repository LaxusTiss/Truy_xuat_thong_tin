"""Tìm đoạn sách liên quan từ dòng lệnh."""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import TOP_K
from src.index import load_index
from src.search import search


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Tìm nội dung sách liên quan đến câu hỏi.")
    parser.add_argument("question", help="Câu hỏi cần tìm")
    parser.add_argument("-k", type=int, default=TOP_K, help="Số kết quả cần trả về")
    args = parser.parse_args()

    index, chunks = load_index()
    for _, result in search(args.question, index, chunks, args.k).iterrows():
        print(f"[{result['score']:.3f}] {result['title']} — {result['author']} (đoạn {result['chunk_no']})")
        print(result["text"].strip())
        print()


if __name__ == "__main__":
    main()
