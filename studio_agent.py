
from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from rag_app import answer_question


class SupportState(TypedDict):
    question: str
    answer: str
    retrieved_documents: list


def run_rag(state: SupportState):
    """Retrieve company policies and generate a support answer."""

    result = answer_question(state["question"])

    answer = result["answer"]

    # Normalize structured Gemini content into text.
    if isinstance(answer, list):
        answer = "\n".join(
            block["text"]
            for block in answer
            if isinstance(block, dict) and "text" in block
        )

    return {
        "answer": str(answer),
        "retrieved_documents": result["retrieved_documents"]
    }


builder = StateGraph(SupportState)

builder.add_node("rag_assistant", run_rag)

builder.add_edge(START, "rag_assistant")
builder.add_edge("rag_assistant", END)

graph = builder.compile()
