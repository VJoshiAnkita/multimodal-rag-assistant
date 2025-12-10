# app/retrieval.py
"""
Hybrid retrieval:
- Dense search with Chroma
- BM25 search over the same chunk corpus
- Score fusion to get final ranked context
"""
import pickle
from typing import List, Tuple, Dict

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from .config import (
    CHROMA_DIR,
    BM25_INDEX_PATH,
    TEXT_EMBED_MODEL_NAME,
    TOP_K_DENSE,
    TOP_K_BM25,
    TOP_K_FINAL,
)


class HybridRetriever:
    def __init__(self):
        # Dense
        self.embed = HuggingFaceEmbeddings(model_name=TEXT_EMBED_MODEL_NAME)
        self.vectordb = Chroma(
            embedding_function=self.embed,
            persist_directory=str(CHROMA_DIR),
        )
        # BM25
        with open(BM25_INDEX_PATH, "rb") as f:
            payload = pickle.load(f)
        self.bm25: BM25Okapi = payload["bm25"]
        self.docs: List[Document] = payload["docs"]

    def dense_search(self, query: str, k: int = TOP_K_DENSE) -> List[Tuple[Document, float]]:
        results = self.vectordb.similarity_search_with_score(query, k=k)
        # scores are distance; convert to similarity (higher = better)
        max_dist = max(score for _, score in results) if results else 1.0
        dense = []
        for doc, dist in results:
            sim = 1.0 - (dist / max_dist) if max_dist != 0 else 0.0
            dense.append((doc, sim))
        return dense

    def bm25_search(self, query: str, k: int = TOP_K_BM25) -> List[Tuple[Document, float]]:
        tokenized = query.split()
        scores = self.bm25.get_scores(tokenized)
        doc_scores = list(enumerate(scores))
        doc_scores.sort(key=lambda x: x[1], reverse=True)
        top = doc_scores[:k]
        return [(self.docs[idx], float(score)) for idx, score in top if score > 0]

    def hybrid_search(self, query: str, k: int = TOP_K_FINAL) -> List[Document]:
        dense = self.dense_search(query)
        bm25 = self.bm25_search(query)

        combined: Dict[int, float] = {}
        index_by_id: Dict[int, Document] = {}

        # build mapping from original list for BM25 docs
        for i, d in enumerate(self.docs):
            index_by_id[i] = d

        # map docs to synthetic IDs via their metadata hash
        def doc_key(doc: Document) -> str:
            src = doc.metadata.get("source", "")
            page = doc.metadata.get("page", 0)
            chunk_id = doc.metadata.get("chunk_id", 0)
            return f"{src}|{page}|{chunk_id}"

        scores: Dict[str, float] = {}

        def add_scores(pairs: List[Tuple[Document, float]], weight: float):
            for doc, sc in pairs:
                key = doc_key(doc)
                scores[key] = scores.get(key, 0.0) + weight * sc

        add_scores(dense, weight=0.6)
        add_scores(bm25, weight=0.4)

        # Sort by aggregated score
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]

        # Recover doc objects (we can just use dense+bm25 lists)
        # Build a lookup
        all_docs = {}
        for doc, _ in dense + bm25:
            key = doc_key(doc)
            all_docs[key] = doc

        return [all_docs[key] for key, _ in ranked]
