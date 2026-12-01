import json
import re
import time
from typing import Any

from gemini_model import get_llm
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_google_genai.chat_models import GoogleRateLimitError
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

# Rich console for colorful, organized terminal output
console = Console()
llm = get_llm()


# ---------------------------------------------------------------------------
# 1. Define tools (safe read-only vs sensitive write/delete tools)
# ---------------------------------------------------------------------------
@tool
def search_web(query: str) -> str:
    """Search the web for information."""
    return f"Search results for: {query}"


@tool
def send_email(to: str, subject: str, body: str) -> str:
    """Send an email to a recipient."""
    return f"Email sent to {to} with subject: {subject}"


@tool
def delete_records(table: str, condition: str) -> str:
    """Delete records from the database."""
    return f"Deleted records from {table} where {condition}"


# ---------------------------------------------------------------------------
# 2. Build the Human-in-the-Loop (HITL) agent with InMemorySaver checkpointer
# ---------------------------------------------------------------------------
hitl_agent = create_agent(
    model=llm,
    tools=[search_web, send_email, delete_records],
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "send_email": True,
                "delete_records": True,
                "search_web": False,
            }
        )
    ],
    checkpointer=InMemorySaver(),  # Required to pause and resume threads
)


def invoke_safe(payload: Any, config: RunnableConfig) -> dict[str, Any]:
    """Invoke hitl_agent and wait cleanly if Free Tier 429 rate limit hits."""
    for attempt in range(3):
        try:
            return hitl_agent.invoke(payload, config=config)
        except GoogleRateLimitError as exc:
            if attempt == 2:
                raise
            match = re.search(r"retry in (\d+)", str(exc).lower())
            wait_secs = int(match.group(1)) + 2 if match else 50
            with console.status(
                f"[bold yellow]Rate limit (429) hit. "
                f"Waiting {wait_secs}s...[/bold yellow]",
                spinner="dots",
            ):
                time.sleep(wait_secs)
    raise RuntimeError("Unreachable retry state")


def show_policy_banner() -> None:
    """Display tool approval rules in a styled Rich table."""
    table = Table(
        title="Human-in-the-Loop (HITL) Guardrail Policy",
        title_style="bold cyan",
        border_style="cyan",
    )
    table.add_column("Tool", style="bold white")
    table.add_column("Policy", style="bold")
    table.add_row("send_email", "[yellow]Requires Human Approval[/yellow]")
    table.add_row("delete_records", "[yellow]Requires Human Approval[/yellow]")
    table.add_row("search_web", "[green]Auto-Allowed (No Pause)[/green]")
    console.print(table)
    console.print()


def show_interrupt_panel(title: str, result: dict[str, Any]) -> None:
    """Extract pending tool call details from __interrupt__ and display."""
    interrupts = result.get("__interrupt__", [])
    lines: list[str] = []
    for item in interrupts:
        value = getattr(item, "value", {}) or {}
        for req in value.get("action_requests", []):
            name = req.get("name", "unknown")
            args = json.dumps(req.get("args", {}), indent=2)
            lines.append(f"Tool: {name}\nArgs:\n{args}")

    body = "\n\n".join(lines) or "Waiting for human approval."
    console.print(
        Panel(
            Text(body),
            title=title,
            title_align="left",
            border_style="yellow",
            padding=(1, 2),
        )
    )


def run_demo_case(
    title: str,
    thread_id: str,
    prompt_text: str,
    decision: dict[str, Any],
    result_color: str,
) -> None:
    """Run one HITL cycle: invoke -> inspect pause -> resume with decision."""
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}

    # Step A: Invoke agent (pauses before sensitive tool execution)
    with console.status(
        f"[bold cyan]{title}: Running agent...[/bold cyan]",
        spinner="dots",
    ):
        paused = invoke_safe(
            {"messages": [HumanMessage(content=prompt_text)]},
            config=config,
        )

    if "__interrupt__" not in paused:
        text = paused["messages"][-1].text.replace("*", "").strip()
        console.print(
            Panel(
                Text(f"Completed without pause:\n{text}"),
                title=title,
                title_align="left",
                border_style=result_color,
                padding=(1, 2),
            )
        )
        console.print()
        return

    show_interrupt_panel(f"{title} - Paused for Review", paused)

    # Step B: Resume the paused thread with the human decision
    with console.status(
        f"[bold {result_color}]{title}: Resuming...[/bold {result_color}]",
        spinner="dots",
    ):
        final_state = invoke_safe(
            Command(resume={"decisions": [decision]}),
            config=config,
        )

    final_text = final_state["messages"][-1].text.replace("*", "").strip()
    decision_type = decision.get("type", "unknown").upper()
    console.print(
        Panel(
            Text(f"Decision: {decision_type}\n\n{final_text}"),
            title=f"{title} - Final Response",
            title_align="left",
            border_style=result_color,
            padding=(1, 2),
        )
    )
    console.print()


if __name__ == "__main__":
    show_policy_banner()

    # Case 1: Human APPROVES sending the email
    run_demo_case(
        title="Case 1: Approve Email",
        thread_id="session_001",
        prompt_text=(
            "Send an email to team@company.com with subject 'Q4 Results' "
            "and body 'Please review the Q4 results attached.'"
        ),
        decision={"type": "approve"},
        result_color="green",
    )

    # Case 2: Human REJECTS deleting database records (uses 'message' key)
    run_demo_case(
        title="Case 2: Reject Delete",
        thread_id="session_002",
        prompt_text=(
            "Delete all records from the users table where active=false"
        ),
        decision={
            "type": "reject",
            "message": "Too risky, needs DBA review",
        },
        result_color="red",
    )
