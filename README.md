
# Customer Support RAG Assistant

A hands-on Generative AI project exploring Retrieval-Augmented Generation (RAG), LangChain, Gemini, ChromaDB, LangGraph and LangSmith.

## Tech Stack

- Python
- Google Gemini
- LangChain
- LangGraph
- ChromaDB
- LangSmith
- UV

## Features

- Policy document ingestion and embeddings
- Semantic search using ChromaDB
- Context-aware answer generation using Gemini
- LangSmith tracing and observability
- Evaluation dataset with 12 test cases
- Automated evaluation experiments
- LangGraph workflow for retrieval and generation
- LangSmith Studio integration (in progress)

## Evaluation Results

Initial baseline experiment:

- Dataset examples: 12
- Successful executions: 12/12
- Average keyword coverage: 0.708

Note: Keyword coverage is a lexical overlap metric, not an accuracy score.

## Setup

1. Clone this repository.
2. Install UV.
3. Install dependencies:

   ```bash
   uv sync
   ```

4. Create a `.env` file using `.env.example`.
5. Add your Gemini and LangSmith API keys.
6. Build the knowledge base:

   ```bash
   uv run python knowledge_base.py
   ```

7. Run the RAG application:

   ```bash
   uv run python rag_app.py
   ```

8. Run the evaluation:

   ```bash
   uv run python evaluate.py
   ```

## Project Status

Currently exploring LangGraph workflows and LangSmith Studio.
