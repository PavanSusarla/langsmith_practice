
from dotenv import load_dotenv
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langsmith import traceable
import time
load_dotenv()

# 1. Initialize Gemini embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

# 2. Connect to ChromaDB
vector_store = Chroma(
    collection_name="support_knowledge",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

retriever = vector_store.as_retriever(
    search_kwargs={"k": 3}
)

# 3. Initialize Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    max_retries=2
)

# 4. Define prompt
prompt = ChatPromptTemplate.from_template("""
You are a professional customer support assistant.

Answer using ONLY the provided context.

Rules:
- Never invent company policies.
- If the context does not contain the answer, say:
  "I couldn't find that information in our available company policies."
- Keep the answer simple and helpful.

Context:
{context}

Customer Question:
{question}

Answer:
""")

# 5. Trace document retrieval
@traceable(name="Retrieve Documents", run_type="retriever")
def retrieve_documents(question: str):
    return retriever.invoke(question)


# 6. Trace context preparation
@traceable(name="Build Context", run_type="chain")
def build_context(documents):
    return "\n\n".join(
        f"Source: {doc.metadata.get('source', 'unknown')}\n"
        f"Policy: {doc.page_content}"
        for doc in documents
    )


# 7. Trace answer generation
@traceable(name="Generate Answer", run_type="chain")
def generate_answer(question: str, context: str):
    formatted_prompt = prompt.invoke({
        "context": context,
        "question": question
    })

    return llm.invoke(formatted_prompt)


# 8. Root application trace
@traceable(
    name="Customer Support RAG",
    run_type="chain",
    tags=["rag", "baseline", "experiment-v1"],
    metadata={
        "model": "gemini-3.5-flash-lite",
        "embedding_model": "gemini-embedding-001",
        "vector_database": "ChromaDB",
        "top_k": 3,
        "version": "v1"
    }
)
def answer_question(question: str):
    start_time = time.perf_counter()
    documents = retrieve_documents(question)

    context = build_context(documents)

    response = generate_answer(question, context)
    total_time = time.perf_counter() - start_time

    print(f"\nTotal execution time: {total_time:.2f} seconds")
    return {
        "question": question,
        "retrieved_documents": [
            {
                "source": doc.metadata.get("source"),
                "content": doc.page_content
            }
            for doc in documents
        ],
        "answer": response.content
    }


# 9. Run application
if __name__ == "__main__":

    print("Customer Support RAG Assistant")
    print("--------------------------------")

    while True:
        question = input("\nAsk a question (or type 'exit'): ")

        if question.lower().strip() == "exit":
            break

        if not question.strip():
            print("Please enter a question.")
            continue

        result = answer_question(question)

        print("\nRetrieved Documents:")

        for doc in result["retrieved_documents"]:
            print("-", doc["source"])

        print("\nGemini Answer:")
        print(result["answer"])
