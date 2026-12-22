
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

# Initialize the same embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

# Connect to the existing database
vector_store = Chroma(
    collection_name="support_knowledge",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

# Create a retriever
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

# Test questions
questions = [
    "My product arrived broken. Can I return it?",
    "How long will my parcel take to arrive?",
    "When will I receive my money back?",
    "Can I cancel an order that has already shipped?"
]

for question in questions:
    print("\n" + "=" * 60)
    print("QUESTION:", question)

    results = retriever.invoke(question)

    for index, doc in enumerate(results, start=1):
        print(f"\nResult {index}")
        print("Category:", doc.metadata["category"])
        print("Source:", doc.metadata["source"])
        print("Content:", doc.page_content)

# Test metadata filtering
print("\n" + "=" * 60)
print("METADATA FILTER TEST: RETURNS ONLY")

filtered_results = vector_store.similarity_search(
    query="I received a damaged item",
    k=3,
    filter={"category": "returns"}
)

for doc in filtered_results:
    print(doc.page_content)
    print("Category:", doc.metadata["category"])
