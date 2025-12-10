# app/graph_rag.py
"""
LangGraph RAG pipeline:
State:
- question
- context (list of Documents)
- answer
- citations
"""

from typing import List, Dict, Any
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, END
from langchain_core.documents import Document
from langchain_community.chat_models import ChatOllama

from .retrieval import HybridRetriever
from .config import OLLAMA_MODEL_NAME


class RAGState(TypedDict, total=False):
    question: str
    context: List[Document]
    answer: str
    citations: List[Dict[str, Any]]


retriever = HybridRetriever()
llm = ChatOllama(model=OLLAMA_MODEL_NAME, temperature=0.1)


def format_context(docs: List[Document]) -> str:
    blocks = []
    for i, d in enumerate(docs):
        meta = d.metadata
        src = meta.get("source", "unknown")
        page = meta.get("page", "?")
        c_id = meta.get("chunk_id", i)
        blocks.append(
            f"[DOC {i}] (source={src}, page={page}, chunk={c_id})\n{d.page_content}\n"
        )
    return "\n\n".join(blocks)


def retrieve_node(state: RAGState) -> RAGState:
    q = state["question"]
    docs = retriever.hybrid_search(q)
    return {"context": docs}


def generate_node(state: RAGState) -> RAGState:
    q = state["question"]
    ctx_docs = state.get("context", [])

    ctx_text = format_context(ctx_docs)
    system_prompt = (
        "You are a strict enterprise assistant. "
        "Answer using ONLY the given context. "
        "Always cite sources in the format [source: page]. "
        "If unsure, say you don't know."
    )
    user_prompt = f"Question:\n{q}\n\nContext:\n{ctx_text}\n\nAnswer with citations."

    messages = [
        ("system", system_prompt),
        ("user", user_prompt),
    ]
    resp = llm.invoke(messages)
    answer = resp.content if hasattr(resp, "content") else str(resp)

    citations = []
    for i, d in enumerate(ctx_docs):
        meta = d.metadata
        citations.append(
            {
                "doc_id": i,
                "source": meta.get("source"),
                "page": meta.get("page"),
                "chunk_id": meta.get("chunk_id", i),
            }
        )

    return {"answer": answer, "citations": citations}


def build_rag_graph():
    graph = StateGraph(RAGState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)

    app = graph.compile()
    return app


# exported app
rag_app = build_rag_graph()
