# app/ingest.py
"""
Ingestion script:
- Reads PDFs and image files from data/docs
- Extracts text (PDF text / OCR for images)
- Splits into chunks
- Stores in Chroma (dense embeddings)
- Builds BM25 index over all chunks
"""

import os
import pickle
from pathlib import Path
from typing import List

import pdfplumber
from PIL import Image
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Users\anijoshi\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from .config import DATA_DIR, CHROMA_DIR, BM25_INDEX_PATH, TEXT_EMBED_MODEL_NAME


def extract_text_from_pdf(path: Path) -> List[Document]:
    docs = []
    with pdfplumber.open(str(path)) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            text = text.strip()
            if not text:
                continue
            metadata = {
                "source": str(path),
                "page": i + 1,
                "type": "pdf",
            }
            docs.append(Document(page_content=text, metadata=metadata))
    return docs


def extract_text_from_image(path: Path) -> List[Document]:
    img = Image.open(path)
    text = pytesseract.image_to_string(img) or ""
    text = text.strip()
    if not text:
        # still store something so we know this image exists
        text = f"Image file with no OCR text: {path.name}"
    metadata = {
        "source": str(path),
        "page": 1,
        "type": "image",
    }
    return [Document(page_content=text, metadata=metadata)]


def load_all_documents() -> List[Document]:
    docs: List[Document] = []
    for root, _, files in os.walk(DATA_DIR):
        for fname in files:
            path = Path(root) / fname
            if fname.lower().endswith(".pdf"):
                docs.extend(extract_text_from_pdf(path))
            elif fname.lower().endswith((".png", ".jpg", ".jpeg", ".tiff", ".bmp")):
                docs.extend(extract_text_from_image(path))
            elif fname.lower().endswith((".txt", ".md")):
                text = path.read_text(encoding="utf-8", errors="ignore")
                metadata = {"source": str(path), "page": 1, "type": "text"}
                docs.append(Document(page_content=text, metadata=metadata))
    return docs


def simple_chunk(text: str, chunk_size: int = 800, overlap: int = 100) -> List[str]:
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        if not chunk_words:
            break
        chunks.append(" ".join(chunk_words))
        start = end - overlap
    return chunks


def chunk_documents(docs: List[Document]) -> List[Document]:
    chunked: List[Document] = []
    for doc in docs:
        chunks = simple_chunk(doc.page_content)
        for idx, chunk in enumerate(chunks):
            meta = dict(doc.metadata)
            meta["chunk_id"] = idx
            chunked.append(Document(page_content=chunk, metadata=meta))
    return chunked


def build_dense_index(docs: List[Document]):
    print("[INGEST] Building dense index with Chroma...")
    embed = HuggingFaceEmbeddings(model_name=TEXT_EMBED_MODEL_NAME)
    vectordb = Chroma.from_documents(
        documents=docs,
        embedding=embed,
        persist_directory=str(CHROMA_DIR),
    )
    vectordb.persist()
    print(f"[INGEST] Dense index stored in {CHROMA_DIR}")


def build_bm25_index(docs: List[Document]):
    print("[INGEST] Building BM25 index...")
    tokenized_docs = [d.page_content.split() for d in docs]
    bm25 = BM25Okapi(tokenized_docs)
    payload = {
        "bm25": bm25,
        "docs": docs,
    }
    with open(BM25_INDEX_PATH, "wb") as f:
        pickle.dump(payload, f)
    print(f"[INGEST] BM25 index stored at {BM25_INDEX_PATH}")


def main():
    print(f"[INGEST] Reading documents from {DATA_DIR} ...")
    docs = load_all_documents()
    print(f"[INGEST] Loaded {len(docs)} raw docs")
    docs = chunk_documents(docs)
    print(f"[INGEST] After chunking: {len(docs)} chunks")
    if not docs:
        print("[INGEST] No documents found. Put some PDFs/images in data/docs.")
        return

    build_dense_index(docs)
    build_bm25_index(docs)
    print("[INGEST] Done!")


if __name__ == "__main__":
    main()
