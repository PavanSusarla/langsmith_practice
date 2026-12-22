
from typing import TypedDict, Literal
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langsmith import traceable
from langgraph.graph import StateGraph, START, END

from knowledge_base import retriever


# 1. Initialize the LLM
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)


# 2. Define structured router output
class RouteDecision(BaseModel):
    route: Literal["rag", "general"] = Field(
        description="Choose rag for company policy questions, "
                    "general for unrelated questions."
    )


class QualityDecision(BaseModel):
    score: float = Field(description="Grounding score from 0 to 1")
    reason: str


# 3. Define workflow state
class AgentState(TypedDict):
    question: str
    route: str
    documents: list
    answer: str
    score: float
    attempts: int
    status: str


# 4. Agent router
@traceable(run_type="chain", name="Agent Router")
def router_node(state: AgentState):

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a query router. "
         "Choose rag for questions about company policies, "
         "returns, refunds, shipping and support. "
         "Choose general for unrelated questions."),
        ("human", "{question}")
    ])

    chain = prompt | llm.with_structured_output(RouteDecision)

    result = chain.invoke({
        "question": state["question"]
    })

    return {"route": result.route}


# 5. RAG retrieval
@traceable(run_type="retriever", name="Knowledge Retrieval")
def retrieve_node(state: AgentState):

    docs = retriever.invoke(state["question"])

    return {"documents": docs}


# 6. Answer generation
@traceable(run_type="chain", name="Answer Generator")
def answer_node(state: AgentState):

    context = "\n\n".join(
        doc.page_content for doc in state.get("documents", [])
    )

    if state["route"] == "rag":
        system_prompt = """
        You are a customer support assistant.
        Answer only using the provided company documents.
        If the answer is unavailable, say you do not know.
        Never invent company policies.
        """
    else:
        system_prompt = """
        You are a friendly general assistant.
        Do not invent company-specific policies.
        """

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", """
        Question: {question}

        Retrieved context:
        {context}

        Provide a clear and concise answer.
        """)
    ])

    response = (prompt | llm).invoke({
        "question": state["question"],
        "context": context
    })

    return {
        "answer": response.content,
        "attempts": state.get("attempts", 0) + 1
    }


# 7. Grounding evaluation
@traceable(run_type="chain", name="Grounding Evaluator")
def evaluate_node(state: AgentState):

    context = "\n\n".join(
        doc.page_content for doc in state.get("documents", [])
    )

    evaluator = llm.with_structured_output(QualityDecision)

    result = evaluator.invoke([
        (
            "system",
            "Evaluate whether the answer is supported by the "
            "provided context. Score between 0 and 1. "
            "For general questions without context, assess "
            "whether the response avoids inventing company policies."
        ),
        (
            "human",
            f"Question: {state['question']}\n"
            f"Context: {context}\n"
            f"Answer: {state['answer']}"
        )
    ])

    return {
        "score": result.score,
        "evaluation_reason": result.reason
    }


# 8. Decide whether to retry or finish
def quality_router(state: AgentState):

    if state["score"] >= 0.7:
        return "success"

    if state["attempts"] < 2:
        return "retry"

    return "escalate"


def retry_node(state: AgentState):

    docs = retriever.invoke(
        state["question"],
        search_kwargs={"k": 5}
    ) if False else retriever.invoke(state["question"])

    return {"documents": docs}


def escalate_node(state: AgentState):

    return {
        "status": "human_review_required",
        "answer": (
            "I couldn't confidently verify this information. "
            "Please contact our support team for confirmation."
        )
    }


def success_node(state: AgentState):

    return {"status": "completed"}


# 9. Construct LangGraph
workflow = StateGraph(AgentState)

workflow.add_node("router", router_node)
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("generate", answer_node)
workflow.add_node("evaluate", evaluate_node)
workflow.add_node("retry", retry_node)
workflow.add_node("success", success_node)
workflow.add_node("escalate", escalate_node)

workflow.add_edge(START, "router")

workflow.add_conditional_edges(
    "router",
    lambda state: state["route"],
    {
        "rag": "retrieve",
        "general": "generate"
    }
)

workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", "evaluate")

workflow.add_conditional_edges(
    "evaluate",
    quality_router,
    {
        "success": "success",
        "retry": "retry",
        "escalate": "escalate"
    }
)

workflow.add_edge("retry", "generate")
workflow.add_edge("success", END)
workflow.add_edge("escalate", END)

agent = workflow.compile()


# 10. Run application
@traceable(name="Support Assistant")
def ask_agent(question: str, thread_id: str = "demo-1"):

    result = agent.invoke(
        {
            "question": question,
            "route": "",
            "documents": [],
            "answer": "",
            "score": 0.0,
            "attempts": 0,
            "status": ""
        },
        config={
            "configurable": {"thread_id": thread_id},
            "tags": ["agentic-rag", "testing"],
            "metadata": {"environment": "development"}
        }
    )

    return {
        "answer": result["answer"],
        "route": result["route"],
        "score": result["score"],
        "status": result["status"],
        "attempts": result["attempts"]
    }


if __name__ == "__main__":

    while True:
        question = input("\nAsk a question (or type exit): ")

        if question.lower() == "exit":
            break

        result = ask_agent(question)

        print("\nAgent response:", result)
