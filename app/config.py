# app/config.py
import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "docs"
STORAGE_DIR = BASE_DIR / "storage"
CHROMA_DIR = STORAGE_DIR / "chroma"
BM25_INDEX_PATH = STORAGE_DIR / "bm25_index.pkl"

# Ensure dirs exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

# Embedding model
TEXT_EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Ollama model name (you can change this if you like)
OLLAMA_MODEL_NAME = "llama3"

# Retrieval
TOP_K_DENSE = 6
TOP_K_BM25 = 6
TOP_K_FINAL = 5
