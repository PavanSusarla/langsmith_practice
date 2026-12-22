
import os
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

# 1. Load environment variables
load_dotenv()

if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("GOOGLE_API_KEY not found in .env")

# 2. Initialize Gemini embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

# 3. Create our sample company knowledge base
documents = [
    Document(
        page_content="Customers can return damaged products within 7 days of delivery. They must provide an image of the damaged product.",
        metadata={"category": "returns", "source": "return_policy"}
    ),
    Document(
        page_content="Standard delivery takes 3 to 5 business days. Express delivery takes 1 to 2 business days.",
        metadata={"category": "shipping", "source": "shipping_policy"}
    ),
    Document(
        page_content="Refunds are processed within 5 to 7 business days after the returned product is approved.",
        metadata={"category": "refunds", "source": "refund_policy"}
    ),
    Document(
        page_content="Customers can cancel orders before shipment. Orders that have already shipped cannot be cancelled.",
        metadata={"category": "cancellation", "source": "cancellation_policy"}
    ),
    Document(
        page_content="Technical support is available Monday to Saturday from 9 AM to 6 PM.",
        metadata={"category": "support", "source": "support_policy"}
    ),
]

# 4. Connect to persistent ChromaDB
vector_store = Chroma(
    collection_name="support_knowledge",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

# 5. Add documents using stable IDs
document_ids = [
    "return_001",
    "shipping_001",
    "refund_001",
    "cancellation_001",
    "support_001"
]

vector_store.add_documents(
    documents=documents,
    ids=document_ids
)

print("Knowledge base loaded successfully!")
print("Total documents:", vector_store._collection.count())

# 6. Test semantic retrieval
query = "My product arrived broken. Can I get my money back?"

results = vector_store.similarity_search_with_score(
    query=query,
    k=3
)

print("\nCustomer Question:", query)
print("\nRetrieved Documents:")

for doc, score in results:
    print("\nCategory:", doc.metadata["category"])
    print("Content:", doc.page_content)
    print("Distance Score:", round(score, 4))
