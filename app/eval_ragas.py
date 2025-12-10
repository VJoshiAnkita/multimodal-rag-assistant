# app/eval_ragas.py
"""
Simple RAGAS evaluation:
- Define a few (question, ground_truth) examples
- Run the RAG graph to get answers + contexts
- Evaluate faithfulness & context_recall
"""

from typing import List

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, context_recall

from langchain.schema import Document

from .graph_rag import rag_app
from .retrieval import HybridRetriever

retriever = HybridRetriever()


def collect_eval_data():
    """
    TODO: Replace these with your real questions + ground truths.
    """
    examples = [
        {
            "question": "What is the reimbursement limit mentioned in the policy?",
            "ground_truth": "The reimbursement limit is Rs. 10,000.",
        },
        {
            "question": "Within how many days should claims be submitted?",
            "ground_truth": "Claims must be submitted within 15 days.",
        },
    ]

    rows = []
    for ex in examples:
        q = ex["question"]
        gt = ex["ground_truth"]
        ctx_docs: List[Document] = retriever.hybrid_search(q)
        ctx_texts = [d.page_content for d in ctx_docs]

        result = rag_app.invoke({"question": q})
        answer = result["answer"]

        rows.append(
            {
                "question": q,
                "answer": answer,
                "contexts": ctx_texts,
                "ground_truth": gt,
            }
        )

    return Dataset.from_list(rows)


def main():
    ds = collect_eval_data()
    result = evaluate(
        ds,
        metrics=[
            faithfulness,
            context_recall,
        ],
    )
    print(result)


if __name__ == "__main__":
    main()
