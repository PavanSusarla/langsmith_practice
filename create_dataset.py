from dotenv import load_dotenv
from langsmith import Client

load_dotenv(override=True)
import os

key = os.getenv("LANGSMITH_API_KEY")

print("LangSmith key loaded:", bool(key))
print("Key prefix:", key[:7] if key else "Missing")
print("Key length:", len(key) if key else 0)

client = Client()

DATASET_NAME = "support-rag-evaluation-v1"

# Create the dataset
dataset = client.create_dataset(
    dataset_name=DATASET_NAME,
    description=(
        "Evaluation dataset for the Gemini-powered "
        "customer support RAG application."
    )
)

# Questions and expected answers
examples = [
    {
        "question": "Can I return a damaged product?",
        "answer": "Yes. Damaged products can be returned within 7 days of delivery."
    },
    {
        "question": "Do I need proof for a damaged product return?",
        "answer": "Yes. The customer must provide an image of the damaged product."
    },
    {
        "question": "How long does standard delivery take?",
        "answer": "Standard delivery takes 3 to 5 business days."
    },
    {
        "question": "How long does express delivery take?",
        "answer": "Express delivery takes 1 to 2 business days."
    },
    {
        "question": "When will I receive my refund?",
        "answer": "Refunds are processed within 5 to 7 business days after the returned product is approved."
    },
    {
        "question": "Can I cancel an order before shipment?",
        "answer": "Yes. Customers can cancel orders before shipment."
    },
    {
        "question": "Can I cancel an order after it has shipped?",
        "answer": "No. Orders that have already shipped cannot be cancelled."
    },
    {
        "question": "What are your technical support hours?",
        "answer": "Technical support is available Monday to Saturday, from 9 AM to 6 PM."
    },
    {
        "question": "Can I return a damaged product after 30 days?",
        "answer": "No. The stated return window for damaged products is within 7 days of delivery."
    },
    {
        "question": "What is your company's office address?",
        "answer": "The office address is not provided in the available company policies."
    },
    {
        "question": "Is technical support available on Sunday?",
        "answer": "Sunday availability is not included in the stated support schedule. Support is listed Monday to Saturday."
    },
    {
        "question": "When does the refund processing period start?",
        "answer": "The 5 to 7 business day refund processing period starts after the returned product is approved."
    }
]

client.create_examples(
    dataset_id=dataset.id,
    inputs=[
        {"question": item["question"]}
        for item in examples
    ],
    outputs=[
        {"answer": item["answer"]}
        for item in examples
    ],
    metadata=[
        {"category": "customer_support"}
        for item in examples
    ]
)

print("Dataset created successfully!")
print("Dataset name:", DATASET_NAME)
print("Examples added:", len(examples))
print("Dataset ID:", dataset.id)
