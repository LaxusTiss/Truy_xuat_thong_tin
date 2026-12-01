# Book RAG

Khung dự án hỏi đáp trên nội dung sách bằng retrieval-augmented generation (RAG).

## Cấu trúc

- `src/`: tải và làm sạch dữ liệu, chia chunk, tạo embedding, quản lý FAISS và tìm kiếm.
- `scripts/`: lệnh build index và hỏi từ terminal.
- `notebooks/`: notebook thử nghiệm trên Google Colab.
- `eval/`: sinh câu hỏi và đánh giá recall@3.
- `artifacts/`: dữ liệu sinh ra khi build; không commit.
- `tests/`: kiểm thử.

## Bắt đầu

```bash
pip install -r requirements.txt
python scripts/build_index.py
python scripts/ask.py "Câu hỏi của bạn" -k 3
```

Pipeline lấy mẫu mặc định 60 sách UVB; đặt `DATASET_SUBSET = None` trong `config.py` để dùng toàn bộ dữ liệu. Chạy build một lần trước khi dùng lệnh hỏi.

