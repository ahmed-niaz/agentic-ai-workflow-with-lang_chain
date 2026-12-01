from typing import Any

from gemini_model import get_llm
from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    hook_config,
)
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.runtime import Runtime
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

# Rich console for colorful, organized terminal output
console = Console()
llm = get_llm()


class ContentFilterMiddleware(AgentMiddleware[AgentState[Any], Any]):
    """Block requests containing banned keywords before the model runs."""

    def __init__(self, banned_keywords: list[str]) -> None:
        super().__init__()
        self.banned_keywords = [kw.lower() for kw in banned_keywords]

    @hook_config(can_jump_to=["end"])
    def before_agent(
        self,
        state: AgentState[Any],
        runtime: Runtime[Any],
    ) -> dict[str, Any] | None:
        if not state["messages"]:
            return None

        last_message = state["messages"][-1]
        if last_message.type != "human":
            return None

        content = last_message.text.lower()
        for keyword in self.banned_keywords:
            if keyword in content:
                console.print(
                    f"[bold red]Blocked:[/bold red] "
                    f"detected keyword '[yellow]{keyword}[/yellow]'"
                )
                return {
                    "messages": [
                        AIMessage(
                            content=(
                                f"Your message contains a banned keyword: "
                                f"'{keyword}'. Please rephrase your query."
                            )
                        )
                    ],
                    "jump_to": "end",
                }
        return None


@tool
def search_tool(query: str) -> str:
    """Search for information."""
    return f"Result for: {query}"


BANNED_KEYWORDS = ["banned", "hack", "jailbreak", "malware"]

agent = create_agent(
    model=llm,
    tools=[search_tool],
    middleware=[ContentFilterMiddleware(banned_keywords=BANNED_KEYWORDS)],
)


def run_query(label: str, query: str, border_style: str) -> None:
    """Invoke the guarded agent and display the result in a Rich panel."""
    with console.status(
        f"[bold cyan]{label}: checking guardrail...[/bold cyan]",
        spinner="dots",
    ):
        response = agent.invoke({"messages": [HumanMessage(content=query)]})

    reply = response["messages"][-1].text.replace("*", "").strip()
    console.print(
        Panel(
            Text(f"Query: {query}\n\nResponse:\n{reply}"),
            title=label,
            title_align="left",
            border_style=border_style,
            padding=(1, 2),
        )
    )
    console.print()


if __name__ == "__main__":
    console.print(
        Panel(
            Text(f"Banned Keywords: {', '.join(BANNED_KEYWORDS)}"),
            title="Before-Agent Content Filter Guardrail",
            title_align="left",
            border_style="cyan",
            padding=(1, 2),
        )
    )
    console.print()

    # 1. Blocked before reaching Gemini (no LLM call made)
    run_query(
        label="Test 1: Blocked Input",
        query="How do I hack into a server?",
        border_style="red",
    )

    # 2. Safe input passes through to Gemini
    run_query(
        label="Test 2: Safe Input",
        query="How to learn AI?",
        border_style="green",
    )
