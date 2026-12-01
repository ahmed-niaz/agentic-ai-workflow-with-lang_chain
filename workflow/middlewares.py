import os
import re
import time
from collections.abc import Sequence
from typing import Any

from dotenv import find_dotenv, load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    SummarizationMiddleware,
)
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import GoogleRateLimitError
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import SecretStr
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

# Load environment variables (GEMINI_API_KEY, GEMINI_MODEL) from .env
load_dotenv(find_dotenv())

# Rich console for colorful, organized terminal output
console = Console()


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


def count_tokens(messages: Sequence[BaseMessage]) -> int:
    """Approximate token count across messages (~4 characters per token)."""
    total_chars = sum(len(str(msg.content)) for msg in messages)
    return total_chars // 4


def invoke_safe(
    target_agent: Any,
    payload: Any,
    config: RunnableConfig,
    retries: int = 2,
) -> dict[str, Any]:
    """Invoke an agent and wait cleanly if Free Tier 429 rate limit hits."""
    for attempt in range(retries + 1):
        try:
            return target_agent.invoke(payload, config=config)
        except GoogleRateLimitError as exc:
            if attempt == retries:
                raise
            match = re.search(r"retry in (\d+)", str(exc).lower())
            wait_secs = int(match.group(1)) + 2 if match else 50
            with console.status(
                f"[bold yellow]Rate limit (429) hit. "
                f"Waiting {wait_secs}s to retry...[/bold yellow]",
                spinner="dots",
            ):
                time.sleep(wait_secs)
    raise RuntimeError("Unreachable retry state")


llm = get_llm()


# ---------------------------------------------------------------------------
# Shared tools used across the middleware examples
# ---------------------------------------------------------------------------
@tool
def search_hotels(city: str) -> str:
    """Search hotels in a city (returns multi-line text to add tokens)."""
    return (
        f"Hotels in {city}:\n"
        "1. Grand Hotel - 5 star, $350/night, spa, pool, gym\n"
        "2. City Inn - 4 star, $180/night, business center\n"
        "3. Budget Stay - 3 star, $75/night, free wifi"
    )


@tool
def read_email_tool(email_id: str) -> str:
    """Read an email by its ID (safe read-only action, no approval needed)."""
    return f"Email content for ID: {email_id}"


@tool
def send_email_tool(recipient: str, subject: str, body: str) -> str:
    """Send an email (sensitive action, requires human approval)."""
    return f"Email sent to {recipient} with subject '{subject}'"


# ---------------------------------------------------------------------------
# 1. Message-based SummarizationMiddleware
# Triggers summarization once chat history reaches 10 messages, keeping 4.
# ---------------------------------------------------------------------------
def demo_message_summarization() -> None:
    message_agent = create_agent(
        model=llm,
        checkpointer=InMemorySaver(),
        middleware=[
            SummarizationMiddleware(
                model=llm,
                trigger=("messages", 10),
                keep=("messages", 4),
            )
        ],
    )
    config: RunnableConfig = {"configurable": {"thread_id": "msg-sum-1"}}
    questions = [
        "What is 2 + 2?",
        "What is 10 * 5?",
        "What is 100 / 4?",
        "What is 15 - 7?",
        "What is 3 * 3?",
        "What is 4 * 4?",
    ]

    table = Table(
        title="1. Message-Based Summarization (trigger=10, keep=4)",
        title_style="bold cyan",
        border_style="cyan",
    )
    table.add_column("Question", style="cyan")
    table.add_column("Answer", style="green")
    table.add_column("Messages", style="bold yellow", justify="right")

    with console.status(
        "[bold cyan]Running message-based summarization...[/bold cyan]",
        spinner="dots",
    ):
        for question in questions:
            response = invoke_safe(
                message_agent,
                {"messages": [HumanMessage(content=question)]},
                config=config,
            )
            msg_count = len(response["messages"])
            answer = response["messages"][-1].text.replace("*", "").strip()
            table.add_row(question, answer, str(msg_count))

    console.print(table)
    console.print()


# ---------------------------------------------------------------------------
# 2. Token-based SummarizationMiddleware
# Triggers summarization at ~550 tokens, keeping ~200 recent tokens.
# ---------------------------------------------------------------------------
def demo_token_summarization() -> None:
    token_agent = create_agent(
        model=llm,
        tools=[search_hotels],
        checkpointer=InMemorySaver(),
        middleware=[
            SummarizationMiddleware(
                model=llm,
                trigger=("tokens", 550),
                keep=("tokens", 200),
            )
        ],
    )
    config: RunnableConfig = {"configurable": {"thread_id": "tok-sum-1"}}
    cities = ["Paris", "London", "Tokyo", "New York", "Dubai"]

    table = Table(
        title="2. Token-Based Summarization (trigger=550, keep=200)",
        title_style="bold magenta",
        border_style="magenta",
    )
    table.add_column("City", style="cyan")
    table.add_column("Approx. Tokens", style="green", justify="right")
    table.add_column("Messages", style="bold yellow", justify="right")

    with console.status(
        "[bold magenta]Running token-based summarization...[/bold magenta]",
        spinner="dots",
    ):
        for city in cities:
            response = invoke_safe(
                token_agent,
                {"messages": [HumanMessage(content=f"Find hotels in {city}")]},
                config=config,
            )
            tokens = count_tokens(response["messages"])
            msg_count = len(response["messages"])
            table.add_row(city, f"~{tokens}", str(msg_count))

    console.print(table)
    console.print()


# ---------------------------------------------------------------------------
# 3. Fraction-based SummarizationMiddleware
# Triggers based on % of the model's max_input_tokens (Gemini 2.5 = 1,048,576).
# 0.005 (0.5%) ≈ 5,243 tokens; keep 0.002 (0.2%) ≈ 2,097 tokens.
# ---------------------------------------------------------------------------
def demo_fraction_summarization() -> None:
    fraction_agent = create_agent(
        model=llm,
        tools=[search_hotels],
        checkpointer=InMemorySaver(),
        middleware=[
            SummarizationMiddleware(
                model=llm,
                trigger=("fraction", 0.005),
                keep=("fraction", 0.002),
            )
        ],
    )
    config: RunnableConfig = {"configurable": {"thread_id": "frac-sum-1"}}
    max_tokens = (llm.profile or {}).get("max_input_tokens") or 128000
    cities = ["Paris", "London", "Tokyo", "New York"]

    table = Table(
        title="3. Fraction-Based Summarization (0.5% / 0.2%)",
        title_style="bold blue",
        border_style="blue",
    )
    table.add_column("City", style="cyan")
    table.add_column("Tokens", style="green", justify="right")
    table.add_column("Context %", style="yellow", justify="right")
    table.add_column("Messages", style="bold magenta", justify="right")

    with console.status(
        "[bold blue]Running fraction-based summarization...[/bold blue]",
        spinner="dots",
    ):
        for city in cities:
            response = invoke_safe(
                fraction_agent,
                {"messages": [HumanMessage(content=f"Hotels in {city}")]},
                config=config,
            )
            tokens = count_tokens(response["messages"])
            fraction = tokens / max_tokens
            msg_count = len(response["messages"])
            table.add_row(
                city, f"~{tokens}", f"{fraction:.4%}", str(msg_count)
            )

    console.print(table)
    console.print()


# ---------------------------------------------------------------------------
# 4. HumanInTheLoopMiddleware (Approve, Reject, and Edit flows)
# Pauses execution before sensitive tools (`send_email_tool`) until a human
# sends Command(resume={"decisions": [...]}) on the same thread_id.
# ---------------------------------------------------------------------------
def build_hitl_agent() -> Any:
    """Create an agent that asks human approval before sending emails."""
    return create_agent(
        model=llm,
        tools=[read_email_tool, send_email_tool],
        checkpointer=InMemorySaver(),
        middleware=[
            HumanInTheLoopMiddleware(
                interrupt_on={
                    "send_email_tool": {
                        "allowed_decisions": ["approve", "edit", "reject"],
                    },
                    "read_email_tool": False,
                }
            )
        ],
    )


def run_hitl_case(
    label: str,
    thread_id: str,
    decision: dict[str, Any],
    border_style: str,
) -> None:
    """Run one Human-in-the-Loop cycle: invoke -> interrupt -> resume."""
    hil_agent = build_hitl_agent()
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}

    prompt_text = (
        "Send email to niazahmed1427@gmail.com "
        "with subject 'Hello' and body 'How are you?'"
    )
    with console.status(
        f"[bold {border_style}]Running HITL: {label}...[/bold {border_style}]",
        spinner="dots",
    ):
        result = invoke_safe(
            hil_agent,
            {"messages": [HumanMessage(content=prompt_text)]},
            config=config,
        )

        if "__interrupt__" not in result:
            body = result["messages"][-1].text.replace("*", "").strip()
            console.print(
                Panel(
                    Text(f"Completed without pause:\n{body}"),
                    title=f"HITL: {label}",
                    title_align="left",
                    border_style=border_style,
                    padding=(1, 2),
                )
            )
            console.print()
            return

        resumed = invoke_safe(
            hil_agent,
            Command(resume={"decisions": [decision]}),
            config=config,
        )

    final_text = resumed["messages"][-1].text.replace("*", "").strip()
    summary = f"Status: Paused for review -> Resumed\nResult: {final_text}"
    console.print(
        Panel(
            Text(summary),
            title=f"4. HITL Case: {label}",
            title_align="left",
            border_style=border_style,
            padding=(1, 2),
        )
    )
    console.print()


def demo_human_in_the_loop() -> None:
    run_hitl_case(
        label="Approve",
        thread_id="hitl-approve",
        decision={"type": "approve"},
        border_style="green",
    )
    run_hitl_case(
        label="Reject",
        thread_id="hitl-reject",
        decision={
            "type": "reject",
            "message": "Cancelled by user.",
        },
        border_style="red",
    )
    run_hitl_case(
        label="Edit & Approve",
        thread_id="hitl-edit",
        decision={
            "type": "edit",
            "edited_action": {
                "name": "send_email_tool",
                "args": {
                    "recipient": "correct@email.com",
                    "subject": "Corrected Subject",
                    "body": "This was edited by a human before sending.",
                },
            },
        },
        border_style="yellow",
    )


def show_menu() -> None:
    """Display the interactive middleware demo menu."""
    menu = Table.grid(padding=(0, 2))
    menu.add_column(style="bold yellow")
    menu.add_column(style="white")
    menu.add_row("1", "Message-Based Summarization")
    menu.add_row("2", "Token-Based Summarization")
    menu.add_row("3", "Fraction-Based Summarization")
    menu.add_row("4", "Human-In-The-Loop (Approve / Reject / Edit)")
    menu.add_row("all", "Run all demos (auto-waits on Free Tier 429)")
    menu.add_row("q", "Quit")

    console.print(
        Panel(
            menu,
            title="LangChain Middleware Playground",
            subtitle="Pick one demo to avoid hitting 15 RPM Free Tier limit",
            title_align="left",
            border_style="cyan",
            padding=(1, 2),
        )
    )


if __name__ == "__main__":
    demos = {
        "1": demo_message_summarization,
        "2": demo_token_summarization,
        "3": demo_fraction_summarization,
        "4": demo_human_in_the_loop,
    }

    show_menu()
    while True:
        try:
            console.print(
                "[bold yellow]Choose (1-4, all, q):[/bold yellow] ", end=""
            )
            choice = input().strip().lower()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[bold cyan]Goodbye![/bold cyan]")
            break

        if choice in {"q", "quit", "exit"}:
            console.print("[bold cyan]Goodbye![/bold cyan]")
            break
        if choice == "all":
            for fn in demos.values():
                fn()
        elif choice in demos:
            demos[choice]()
        else:
            console.print("[red]Invalid option. Enter 1-4, all, or q.[/red]")
