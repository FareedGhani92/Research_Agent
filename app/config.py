import os

from dotenv import load_dotenv

load_dotenv()

# Free open-source models via Groq (free key: https://console.groq.com/keys), e.g.
#   "groq:openai/gpt-oss-120b"  (default)   "groq:qwen/qwen3.6-27b"   "groq:openai/gpt-oss-20b" (faster)
# Fully offline with Ollama (https://ollama.com): "ollama:qwen3"  (pip install langchain-ollama)
CHAT_MODEL = os.getenv("CHAT_MODEL", "groq:openai/gpt-oss-120b")
MAX_SUBQUESTIONS = int(os.getenv("MAX_SUBQUESTIONS", "4"))
RESULTS_PER_QUERY = int(os.getenv("RESULTS_PER_QUERY", "4"))
MAX_REVISIONS = int(os.getenv("MAX_REVISIONS", "2"))


def get_llm(temperature: float = 0.2):
    from langchain.chat_models import init_chat_model

    return init_chat_model(CHAT_MODEL, temperature=temperature)
