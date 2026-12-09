"""Ask questions about indexed library books from the terminal."""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import TOP_K
from src.generator import answer_question
from src.index import load_index
from src.search import TERM_ANALYZERS


def show_answer(question, index, chunks, top_k, retrieve_only, analyzer):
    answer, results = answer_question(
        question, index, chunks, top_k, use_llm=not retrieve_only, analyzer=analyzer
    )
    print(f"\nTrợ lý thư viện: {answer}\n")
    if not retrieve_only:
        print("Nguồn tham khảo:")
        for _, result in results.iterrows():
            print(f"- {result['title']} — {result['author']} (đoạn {result['chunk_no']})")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Chatbot hỏi đáp trên nội dung sách trong thư viện.")
    parser.add_argument("question", nargs="?", help="Câu hỏi; bỏ trống để vào chế độ trò chuyện")
    parser.add_argument("-k", type=int, default=TOP_K, help="Số đoạn sách tham khảo")
    parser.add_argument(
        "--analyzer", choices=TERM_ANALYZERS, default="syllable",
        help="Cách tách term cho BM25: syllable, word hoặc hybrid",
    )
    parser.add_argument("--retrieve-only", action="store_true", help="Chỉ hiện trích đoạn, không gọi Gemini")
    args = parser.parse_args()
    if args.k <= 0:
        parser.error("-k phải lớn hơn 0")

    index, chunks = load_index()
    if args.question:
        show_answer(args.question, index, chunks, args.k, args.retrieve_only, args.analyzer)
        return

    print("Chatbot thư viện đã sẵn sàng. Gõ 'thoát' để kết thúc.")
    while True:
        try:
            question = input("Bạn: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nTạm biệt!")
            break
        if question.lower() in {"thoát", "exit", "quit"}:
            print("Tạm biệt!")
            break
        if question:
            try:
                show_answer(question, index, chunks, args.k, args.retrieve_only, args.analyzer)
            except Exception as exc:
                print(f"Không thể trả lời: {exc}")


if __name__ == "__main__":
    main()
