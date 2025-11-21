import os
from dotenv import load_dotenv

# Load environment variables (like your OPENAI_API_KEY)
load_dotenv()

# --- Model Configuration ---
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL_NAME = "gpt-4o-mini-2024-07-18" 
# --- Vector Store Configuration ---
# This is the path to your local ChromaDB
# (Chroma will create this folder if it doesn't exist)
DB_CONNECTION_STRING = os.getenv("DB_CONNECTION_STRING") 

COLLECTION_NAME = "business_docs"

# --- Document Configuration ---
# THIS IS YOUR ANSWER: Define the path to your documents here
DOCUMENTS_PATH = "documents"