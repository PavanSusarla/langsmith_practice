
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("GOOGLE_API_KEY not found. Check your .env file.")

print("Gemini API key loaded successfully!")

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    max_retries=2
)

response = llm.invoke(
    "Explain RAG in three simple sentences."
)

print("\nGemini Response:")
print(response.content)

print("\nToken Usage:")
print(response.usage_metadata)
