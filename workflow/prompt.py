import os

from dotenv import find_dotenv, load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import SecretStr
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

# Load environment variables from the nearest .env file
load_dotenv(find_dotenv())

# Rich console for formatted Markdown + panels in the terminal
console = Console()


def show(title: str, content: str) -> None:
    """Display Markdown text inside a titled panel with a gap underneath."""
    console.print(
        Panel(
            Markdown(content.strip()),
            title=title,
            title_align="left",
            border_style="cyan",
            padding=(1, 2),
        )
    )
    console.print()  # blank line gap between sections


def get_llm() -> ChatGoogleGenerativeAI:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    return ChatGoogleGenerativeAI(
        model=model,
        # ChatGoogleGenerativeAI expects SecretStr | None instead of plain str
        api_key=SecretStr(api_key) if api_key else None,
    )


# Initialize LLM instance once and reuse `llm` below
llm = get_llm()

# 1. Direct message objects (static system + human messages)
messages = [
    SystemMessage(content="You are a helpful Python tutor."),
    HumanMessage(content="Explain Python decorators simply."),
]
response = llm.invoke(messages)
show("1. Direct Message", response.text)

# 2. PromptTemplate: simple single-string template with {placeholders}
prompt = PromptTemplate.from_template(
    "Explain {topic} in simple language with an example."
)
formatted_prompt = prompt.format(topic="Machine Learning")
show("2. Single String (PromptTemplate)", formatted_prompt)

# 3. ChatPromptTemplate: structured (role, message) pairs with placeholders
chat_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are an expert {subject} tutor."),
        ("human", "Explain {topic} with a practical example."),
    ]
)
messages = chat_prompt.format_messages(subject="Python", topic="Decorators")
# response = llm.invoke(messages)
# show("3. ChatPromptTemplate (Role-Based)", response.text)

# 4. Reusable ChatPromptTemplate with dynamic role, style, and question
persona_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a {role}. Respond in a {style} style."),
        ("human", "{question}"),
    ]
)
messages = persona_prompt.format_messages(
    role="software engineer",
    style="beginner-friendly",
    question="Explain REST APIs.",
)
# response = llm.invoke(messages)
# show("4. Dynamic Persona (ChatPromptTemplate)", response.text)

# 5. Few-shot prompting: show example human/ai pairs to guide the format
few_shot_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "Classify the sentiment as positive or negative."),
        ("human", "This product is amazing."),
        ("ai", "Positive"),
        ("human", "The service was terrible."),
        ("ai", "Negative"),
        ("human", "{review}"),
    ]
)
messages = few_shot_prompt.format_messages(
    review="I really enjoyed using this application."
)
response = llm.invoke(messages)
show("5. Few-Shot Prompting", response.text)

# 6. Context-grounded (RAG-style) prompting: answer only from {context}
rag_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
    Answer the question using only the provided context.

    Context:
    {context}
    """,
        ),
        ("human", "{question}"),
    ]
)
messages = rag_prompt.format_messages(
    context="FastAPI is a Python framework for building APIs.",
    question="What is FastAPI?",
)

if __name__ == "__main__":
    response = llm.invoke(messages)
    show("6. Context-Grounded (RAG)", response.text)
