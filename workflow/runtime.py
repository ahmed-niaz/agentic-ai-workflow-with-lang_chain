import sys
from dataclasses import dataclass
from pathlib import Path

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, dynamic_prompt
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import HumanMessage
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

console = Console()


# ---------------------------------------------------------------------------
# 1. Define a strongly-typed runtime context schema
# Context holds per-request data (user info, DB clients, API tokens, etc.)
# that is NOT part of chat history (`messages`).
# ---------------------------------------------------------------------------
@dataclass
class UserContext:
    """Custom runtime data passed into each agent.invoke(..., context=...)."""

    user_name: str
    user_id: int
    subscription: str


# ---------------------------------------------------------------------------
# 2. Access runtime.context inside a @tool using ToolRuntime[UserContext]
# The model cannot see UserContext directly unless a tool (or middleware)
# reads `runtime.context` and returns it.
# ---------------------------------------------------------------------------
@tool
def get_user_details(runtime: ToolRuntime[UserContext]) -> str:
    """Get the current user's account details from runtime context."""
    user = runtime.context
    return (
        f"Name: {user.user_name}, "
        f"ID: {user.user_id}, "
        f"Plan: {user.subscription}"
    )


# ---------------------------------------------------------------------------
# 3. Access request.runtime.context inside @dynamic_prompt middleware
# Injects runtime context into the system prompt before every model call.
# ---------------------------------------------------------------------------
@dynamic_prompt
def personalized_prompt(request: ModelRequest[UserContext]) -> str:
    """Build a system prompt using the active user's runtime context."""
    user = request.runtime.context
    return (
        f"You are a helpful assistant speaking with {user.user_name} "
        f"(ID: {user.user_id}, Plan: {user.subscription}). "
        "Keep answers short and plain text."
    )


def show_panel(title: str, query: str, reply: str, border: str) -> None:
    """Render a query and agent reply inside a styled Rich panel."""
    clean_reply = reply.replace("*", "").strip()
    console.print(
        Panel(
            Text(f"Query: {query}\n\nReply: {clean_reply}"),
            title=title,
            title_align="left",
            border_style=border,
            padding=(1, 2),
        )
    )
    console.print()


def main() -> None:
    # Add project root to sys.path so `workflow.g_gemini_model` resolves
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from workflow.g_gemini_model import get_llm

    llm = get_llm()
    user_ctx = UserContext(
        user_name="John",
        user_id=101,
        subscription="Premium",
    )

    # Example 1: Context passed without tools or middleware
    # Note: The LLM cannot read `context` directly here—it only sees
    # `messages`, so without a tool or middleware it won't know your name.
    basic_agent = create_agent(
        model=llm,
        tools=[],
        context_schema=UserContext,
    )
    q1 = "What is my name?"
    r1 = basic_agent.invoke(
        {"messages": [HumanMessage(content=q1)]},
        context=user_ctx,
    )
    show_panel(
        "1. Context Only (No Tool/Middleware)",
        q1,
        r1["messages"][-1].text,
        "yellow",
    )

    # Example 2: Tool reads `runtime.context` via ToolRuntime[UserContext]
    tool_agent = create_agent(
        model=llm,
        tools=[get_user_details],
        context_schema=UserContext,
    )
    q2 = "Tell me about my account."
    r2 = tool_agent.invoke(
        {"messages": [HumanMessage(content=q2)]},
        context=user_ctx,
    )
    show_panel(
        "2. ToolRuntime[UserContext] Inside @tool",
        q2,
        r2["messages"][-1].text,
        "cyan",
    )

    # Example 3: Middleware reads `request.runtime.context` automatically
    prompt_agent = create_agent(
        model=llm,
        tools=[],
        middleware=[personalized_prompt],
        context_schema=UserContext,
    )
    q3 = "What is my name and subscription plan?"
    r3 = prompt_agent.invoke(
        {"messages": [HumanMessage(content=q3)]},
        context=user_ctx,
    )
    show_panel(
        "3. Runtime in @dynamic_prompt Middleware",
        q3,
        r3["messages"][-1].text,
        "green",
    )


if __name__ == "__main__":
    main()
