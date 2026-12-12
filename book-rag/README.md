# Book RAG — chatbot hỏi đáp trên nội dung sách

Ứng dụng RAG cho phép hỏi nội dung sách trong thư viện dữ liệu UVB. Hệ thống chia sách thành các đoạn, tìm đoạn phù hợp bằng embedding và từ khóa, sau đó dùng Gemini tạo câu trả lời tiếng Việt kèm nhãn nguồn. Nếu chưa cấu hình Gemini, chương trình vẫn tìm kiếm và hiển thị nguyên văn các đoạn liên quan.

## Cài đặt

Cần Python 3.10 trở lên. Từ thư mục `book-rag`:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Tạo `.env` từ `.env.example` rồi điền `GEMINI_API_KEY` để bật sinh câu trả lời. `GEMINI_MODEL` có thể đổi theo model được cấp trong tài khoản.

## Tạo chỉ mục sách

```bash
python scripts/build_index.py
```

Lần đầu, Hugging Face sẽ tải dataset `undertheseanlp/UVB-v0.1` và mô hình embedding. Cấu hình mặc định lấy 60 sách để thử nhanh. Đặt `DATASET_SUBSET = None` trong `config.py` để xử lý toàn bộ sách; quá trình này cần thêm thời gian và dung lượng RAM/đĩa.

## Trò chuyện

Một câu hỏi:

```bash
python scripts/ask.py "Tình bạn được nói đến như thế nào trong sách?"
```

Chế độ trò chuyện liên tục:

```bash
python scripts/ask.py
```

Chỉ tìm và in đoạn sách, không gọi Gemini:

```bash
python scripts/ask.py "tình bạn" --retrieve-only
```

`-k 3` thay đổi số đoạn được tìm. Có thể chọn cách phân tích term cho BM25 bằng `--analyzer`:

```bash
python scripts/ask.py "tình bạn" --retrieve-only --analyzer syllable
python scripts/ask.py "tình bạn" --retrieve-only --analyzer word
python scripts/ask.py "tình bạn" --retrieve-only --analyzer hybrid
```

- `syllable`: dùng từng âm tiết, ví dụ `học sinh` thành `học`, `sinh`.
- `word`: dùng từ sau khi tách bằng Underthesea, ví dụ `học_sinh`.
- `hybrid`: dùng âm tiết và bổ sung term nhiều âm tiết như `học_sinh`.

Trước khi tách term, BM25 chuẩn hóa Unicode về NFC và chuyển chữ thường. Stopword được lọc bằng danh sách `VI_STOPWORDS` trong `src/search.py`; có thể chỉnh danh sách này theo tập dữ liệu. Các từ phủ định `không` và `chưa` được giữ lại. Mặc định analyzer là `syllable`. Analyzer và stopword chỉ thay đổi nhánh BM25; nhánh embedding và cách trộn hạng RRF giữ nguyên. Câu trả lời có thể dẫn nguồn dạng `[Nguồn 1]`; cuối phần trả lời sẽ có tên sách, tác giả và số đoạn để đối chiếu.

## Đánh giá truy xuất

Thêm câu hỏi có sách liên quan vào `eval/questions.json`:

```json
[
  {"question": "Câu hỏi kiểm tra", "book_id": "id-sach-trong-dataset"}
]
```

Có thể dùng danh sách `book_id` nếu nhiều sách được xem là đáp án phù hợp. Chạy:

```bash
python eval/run_eval.py --k 3
```

Chạy cùng bộ câu hỏi với từng analyzer để so sánh Recall@K, MRR@K và nDCG@K:

```bash
python eval/run_eval.py --k 3 --analyzer syllable
python eval/run_eval.py --k 3 --analyzer word
python eval/run_eval.py --k 3 --analyzer hybrid
```

## Cấu trúc

- `src/data.py`: tải và làm sạch dữ liệu sách.
- `src/chunking.py`: chia nội dung và giữ metadata.
- `src/embedder.py`, `src/index.py`, `src/search.py`: embedding, FAISS và tìm kiếm lai vector/từ khóa.
- `src/generator.py`: sinh câu trả lời có căn cứ và nguồn.
- `scripts/`: tạo index và chat từ terminal.
- `eval/`: bộ câu hỏi và các metric Recall@K, MRR@K, nDCG@K.
- `artifacts/`: index cục bộ, được bỏ qua khỏi Git.
