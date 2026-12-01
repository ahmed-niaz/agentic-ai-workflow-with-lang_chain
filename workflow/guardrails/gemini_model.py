import os

from dotenv import find_dotenv, load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import SecretStr

# Load environment variables (GEMINI_API_KEY, GEMINI_MODEL) from .env
load_dotenv(find_dotenv())


def get_llm() -> ChatGoogleGenerativeAI:
    """Create and return the configured Gemini chat model."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    return ChatGoogleGenerativeAI(
        model=model,
        # ChatGoogleGenerativeAI expects SecretStr | None instead of plain str
        api_key=SecretStr(api_key) if api_key else None,
        temperature=0,
    )


llm = get_llm()
