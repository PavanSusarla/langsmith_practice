from dotenv import load_dotenv
from langsmith import Client

load_dotenv(override=True)

client = Client()

try:
    projects = list(client.list_projects(limit=1))
    print("LangSmith authentication successful!")
    print("Connection established.")
except Exception as e:
    print("LangSmith authentication failed.")
    print(type(e).__name__, str(e))