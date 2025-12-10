# app/server.py
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict, Any

from .graph_rag import rag_app

app = FastAPI(title="Local Multimodal RAG Assistant")


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    answer: str
    citations: List[Dict[str, Any]]


@app.post("/query", response_model=QueryResponse)
def query_rag(req: QueryRequest):
    result = rag_app.invoke({"question": req.question})
    return QueryResponse(answer=result["answer"], citations=result.get("citations", []))


@app.get("/")
def root():
    return {"message": "Local Multimodal RAG RAG 2.0-ish Assistant is running."}
