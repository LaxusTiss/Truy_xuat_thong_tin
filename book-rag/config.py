"""Cấu hình dùng chung cho dự án Book RAG."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DATASET_NAME = "undertheseanlp/UVB-v0.1"
DATASET_SPLIT = "train"
DATASET_SUBSET = 60  # Đặt None để dùng toàn bộ dữ liệu.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
MIN_CHUNK_CHARS = 100
TOP_K = 3
