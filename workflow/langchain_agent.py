import asyncio
import os
from typing import Any, cast

from dotenv import find_dotenv, load_dotenv
from langchain.agents import AgentState, create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, SecretStr

# Load environment variables from the nearest .env file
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


class CustomAgentState(AgentState):
    """Custom agent state extending AgentState with extra fields."""

    user_id: str
    research_topic: str


class AnswerSchema(BaseModel):
    """Structured final response schema returned by the agent."""

    summary: str
    confidence: float


@tool
def add(a: float, b: float) -> float:
    """Add two numbers and return the result."""
    return a + b


@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers and return the result."""
    return a * b


tools = [add, multiply]

# Build the agent graph (pass get_llm() instance, not the function itself)
agent = create_agent(
    model=get_llm(),
    tools=tools,
    system_prompt=(
        "You are a helpful math assistant. "
        "Use tools for calculations."
    ),
    response_format=AnswerSchema,
    state_schema=CustomAgentState,
)


async def stream_agent(agent_input: CustomAgentState) -> None:
    """Stream intermediate model and tool events asynchronously."""
    # cast(Any, ...) avoids mypy mismatch with create_agent's InputAgentState
    async for event in agent.astream_events(
        cast(Any, agent_input),
        version="v2",
    ):
        print("Event:", event["event"], "| name:", event["name"])


if __name__ == "__main__":
    agent_input: CustomAgentState = {
        "messages": [
            HumanMessage(
                content="add 150 and 220, then multiply the result by 2"
            )
        ],
        "user_id": "1421",
        "research_topic": "Math",
    }

    # Sync invocation
    response = agent.invoke(cast(Any, agent_input))
    print("Final Answer:", response["messages"][-1].text)
    if "structured_response" in response:
        print("Structured Response:", response["structured_response"])

    # Async event streaming invocation
    print("\n--- Streaming Events ---")
    asyncio.run(stream_agent(agent_input))
