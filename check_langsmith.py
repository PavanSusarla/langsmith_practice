import os
from dotenv import load_dotenv

load_dotenv(override=True)

api_key = os.getenv("LANGSMITH_API_KEY")

print("API key loaded:", bool(api_key))
print("API key length:", len(api_key) if api_key else 0)
print("Endpoint:", os.getenv("LANGSMITH_ENDPOINT"))