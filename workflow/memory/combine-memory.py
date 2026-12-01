import sys
from dataclasses import dataclass
from pathlib import Path

from langchain.agents import create_agent
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

console = Console()


@dataclass
class UserContext:
    """Runtime context carrying the active user's ID."""

    user_id: str


@tool
def save_user_memory(
    name: str,
    language: str,
    runtime: ToolRuntime[UserContext],
) -> str:
    """Save user name and preferred programming language to long-term store."""
    if runtime.store is None:
        return "Long-term memory store is not configured."

    runtime.store.put(
        ("users",),
        runtime.context.user_id,
        {"name": name, "language": language},
    )
    return f"Saved memory for {name} (language: {language})."


@tool
def get_user_memory(runtime: ToolRuntime[UserContext]) -> str:
    """Get user name and programming language from the long-term store."""
    if runtime.store is None:
        return "Long-term memory store is not configured."

    item = runtime.store.get(("users",), runtime.context.user_id)
    return str(item.value) if item else "No user memory found."


def show_reply(title: str, query: str, reply: str, border: str) -> None:
    """Render an agent turn inside a styled Rich panel."""
    clean_reply = reply.replace("*", "").strip()
    console.print(
        Panel(
            Text(f"You: {query}\n\nAI: {clean_reply}"),
            title=title,
            title_align="left",
            border_style=border,
            padding=(1, 2),
        )
    )
    console.print()


def main() -> None:
    # Add project root to sys.path so `workflow.*` imports work directly
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from workflow.g_gemini_model import get_llm
    from workflow.memory.database_url import db_url

    if not db_url:
        raise ValueError(
            "DATABASE_URL is missing. Set DATABASE_URL in your .env file."
        )

    llm = get_llm()

    # Combine short-term thread memory (PostgresSaver) +
    # long-term cross-thread user memory (PostgresStore)
    with (
        PostgresSaver.from_conn_string(db_url) as checkpointer,
        PostgresStore.from_conn_string(db_url) as store,
    ):
        checkpointer.setup()  # Auto-create checkpoint tables in PostgreSQL
        store.setup()  # Auto-create store tables in PostgreSQL

        agent = create_agent(
            model=llm,
            tools=[save_user_memory, get_user_memory],
            checkpointer=checkpointer,
            store=store,
            context_schema=UserContext,
            system_prompt=(
                "You are a helpful assistant that remembers user details "
                "using save_user_memory and retrieves them with "
                "get_user_memory when asked."
            ),
        )

        user_ctx = UserContext(user_id="user_101")

        # Turn 1 (Thread 11): Save user info to long-term PostgresStore
        q1 = "Remember that my name is Niaz and I use Python."
        config1: RunnableConfig = {"configurable": {"thread_id": "11"}}
        res1 = agent.invoke(
            {"messages": [HumanMessage(content=q1)]},
            config=config1,
            context=user_ctx,
        )
        show_reply(
            "Turn 1 (Thread 11 - Save Memory)",
            q1,
            res1["messages"][-1].text,
            "cyan",
        )

        # Turn 2 (Thread 12): New thread still recalls user_101's language
        q2 = "What language do I use?"
        config2: RunnableConfig = {"configurable": {"thread_id": "12"}}
        res2 = agent.invoke(
            {"messages": [HumanMessage(content=q2)]},
            config=config2,
            context=user_ctx,
        )
        show_reply(
            "Turn 2 (Thread 12 - Recall Memory)",
            q2,
            res2["messages"][-1].text,
            "green",
        )


if __name__ == "__main__":
    main()
