Multimodal RAG Assistant (Local RAG 2.0)

A production-grade Retrieval-Augmented Generation system that processes PDFs, images, and text documents, retrieves relevant information using hybrid search, and produces grounded answers with citations. This implementation runs completely locally without AWS dependencies.

Overview

The Multimodal RAG Assistant ingests enterprise documents (PDFs, images, text), extracts information, builds a vector store, performs hybrid retrieval (dense + BM25), and generates responses using a local LLM through Ollama. It uses LangGraph for orchestration and FastAPI for serving the model as an API.

Features
1. Multimodal Ingestion Pipeline

Reads PDFs, images (OCR via Tesseract), and text files.

Chunks text and generates embeddings.

Stores metadata such as source, page, and chunk IDs.

Builds a ChromaDB vector store.

2. Hybrid Retrieval (RAG 2.0)

Combines:

Dense vector search (MiniLM embeddings)

BM25 sparse retrieval

Weighted fusion scoring

3. LangGraph Orchestration

Pipeline includes:

Text retriever

Fusion and ranking module

Answer generator

Source citation logic

4. Local LLM Integration

Uses Ollama models such as Llama3 or Mistral.

Answers are grounded on retrieved chunks.

Citations are returned with the final answer.

5. FastAPI Service

/query endpoint for question answering.

Takes question as input and returns answer with citations.

6. Evaluation

Includes a RAGAS evaluation module to compute:

Faithfulness

Context recall

7. Docker Support

Production-ready Dockerfile included.

Fully compatible with GitLab CI/CD.

Project Structure
multimodal-rag-assistant/
│
├── app/
│   ├── ingest.py            # Ingest PDFs, images, text
│   ├── retrieval.py         # Hybrid retrieval logic (dense + BM25)
│   ├── graph_rag.py         # LangGraph pipeline
│   ├── server.py            # FastAPI application
│   ├── eval_ragas.py        # RAGAS evaluation script
│
├── data/
│   ├── docs/                # Document storage (PDFs, images, text)
│   ├── chroma/              # Chroma vector DB
│
├── requirements.txt
├── Dockerfile
├── .gitlab-ci.yml
└── README.md

Requirements
Python 3.11
Ollama installed locally
Tesseract OCR (optional, only for image text extraction)
ChromaDB
LangChain
LangGraph
FastAPI
Uvicorn

Setup Instructions
Clone the repository.
Create and activate a Python 3.11 virtual environment.
Install dependencies using:
pip install -r requirements.txt
Install and start Ollama:
ollama pull llama3

(Optional) Install Tesseract OCR if using image text extraction.
Place your documents inside:
data/docs/

Running the System
Step 1: Ingest documents
python -m app.ingest

Step 2: Start the FastAPI server
uvicorn app.server:app --reload


The server runs at:
http://localhost:8000

Swagger UI:
http://localhost:8000/docs

Querying the System

Example query using curl:

curl -X POST http://localhost:8000/query \
-H "Content-Type: application/json" \
-d "{\"question\": \"What are the leave entitlements?\"}"

API returns:
Answer
Citations
Source documents
Evaluation with RAGAS

Run:
python -m app.eval_ragas

Outputs faithfulness and context recall scores.
Docker Usage

Build image:
docker build -t multimodal-rag .

Run container:
docker run -p 8000:8000 multimodal-rag
CI/CD (GitLab)
GitLab CI/CD pipeline performs:
Docker build
Ingestion and tests
RAGAS evaluation
Optional deploy stage
Pipeline configuration is inside .gitlab-ci.yml.

Notes:
This project replicates an enterprise multimodal RAG assistant architecture but runs locally without AWS services. S3 storage has been replaced with a local folder, and Bedrock LLMs have been replaced with local Ollama models for accessibility.