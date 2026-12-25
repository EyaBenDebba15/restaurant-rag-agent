"""Settings. The Groq key is read from the .env file (see env.example)."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DATA = Path(__file__).parent.parent / "data"
ORDERS_FILE = Path("instance/orders.jsonl")

GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
TOP_K = 4            # passages given to the model
MAX_TOOL_ROUNDS = 5  # stops an endless loop of tool calls
