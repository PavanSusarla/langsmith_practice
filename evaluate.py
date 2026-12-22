import re

from dotenv import load_dotenv
from langsmith import Client

from rag_app import answer_question

load_dotenv(override=True)

client = Client()

DATASET_NAME = "support-rag-evaluation-v1"


def target(inputs: dict) -> dict:
    """Run one dataset question through our RAG application."""

    result = answer_question(inputs["question"])
    answer = result["answer"]

    # Gemini may return text as a list of content blocks.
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

def keyword_coverage(
    inputs: dict,
    outputs: dict,
    reference_outputs: dict
) -> dict:
    """Measure important-word coverage against the expected answer."""

    expected = reference_outputs["answer"].lower()
    actual_value = outputs["answer"]

    if isinstance(actual_value, list):
        actual_value = " ".join(
            str(item.get("text", "")) if isinstance(item, dict)
            else str(item)
            for item in actual_value
        )

    actual = str(actual_value).lower()

    stopwords = {
        "the", "a", "an", "is", "are", "to", "of",
        "and", "within", "for", "after", "from",
        "can", "be", "in", "on", "that"
    }

    expected_words = {
        word for word in re.findall(r"\b\w+\b", expected)
        if word not in stopwords
    }

    actual_words = set(re.findall(r"\b\w+\b", actual))

    if not expected_words:
        score = 0.0
    else:
        matched_words = expected_words.intersection(actual_words)
        score = len(matched_words) / len(expected_words)

    return {
        "key": "keyword_coverage",
        "score": round(score, 2),
        "comment": (
            f"Matched {len(expected_words.intersection(actual_words))} "
            f"of {len(expected_words)} important reference words."
        )
    }


if __name__ == "__main__":

    print("Starting LangSmith evaluation...")

    results = client.evaluate(
        target,
        data=DATASET_NAME,
        evaluators=[keyword_coverage],
        experiment_prefix="support-rag-baseline",
        description="First baseline evaluation of the Gemini support RAG application.",
        max_concurrency=1
    )

    print("\nEvaluation completed!")
    print("Experiment results:", results)