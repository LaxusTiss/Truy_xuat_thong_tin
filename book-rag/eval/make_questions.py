"""Generate grounded retrieval questions for a small set of indexed book chunks."""
import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

from src.index import load_index

load_dotenv(PROJECT_ROOT / ".env")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-n", "--count", type=int, default=10, help="Số câu hỏi cần tạo")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("questions.json"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.count <= 0:
        parser.error("--count phải lớn hơn 0")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        parser.error("Cần đặt GEMINI_API_KEY trong book-rag/.env để sinh câu hỏi")

    from langchain_google_genai import ChatGoogleGenerativeAI

    index, chunks = load_index()
    sample = chunks.sample(n=min(args.count, len(chunks)), random_state=args.seed)
    model = ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        google_api_key=api_key,
        temperature=0.4,
    )
    questions = []
    for _, row in sample.iterrows():
        response = model.invoke(
            "Write one concise factual question in Vietnamese that can be answered "
            "from the passage. Return only the question, without numbering or answer. "
            "Passage:\n" + str(row["text"])
        )
        question = response.content.strip().strip('"“”')
        if question:
            questions.append({"question": question, "book_id": str(row["book_id"])})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(questions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Đã ghi {len(questions)} câu hỏi vào {args.output}")


if __name__ == "__main__":
    main()

