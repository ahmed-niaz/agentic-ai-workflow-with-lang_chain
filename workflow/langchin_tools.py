import os

from dotenv import find_dotenv, load_dotenv
from langchain_core.messages import AnyMessage, HumanMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import SecretStr

# Load environment variables from the nearest .env file
load_dotenv(find_dotenv())


def get_llm() -> ChatGoogleGenerativeAI:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    return ChatGoogleGenerativeAI(
        model=model,
        # ChatGoogleGenerativeAI expects SecretStr | None instead of plain str
        api_key=SecretStr(api_key) if api_key else None,
    )


@tool
def get_weather(location: str) -> str:
    """Get the weather at a location."""
    return f"It's sunny in {location}"


# Initialize LLM and attach our tool definitions
llm = get_llm()
model_with_tools = llm.bind_tools([get_weather])


if __name__ == "__main__":
    # Part 1: Inspect what tool call the model generates
    response = model_with_tools.invoke("What's the weather like in Dhaka?")
    print("--- 1. Inspect Tool Call ---")
    for tool_call in response.tool_calls:
        print(f"Tool: {tool_call['name']}")
        print(f"Args: {tool_call['args']}")
    print()

    # Part 2: Full 3-step tool loop (Ask -> Run Tool -> Final Answer)
    # Step 1: Start conversation and let the model request tool calls
    messages: list[AnyMessage] = [HumanMessage(content="What's the weather in Dhaka?")]
    ai_msg = model_with_tools.invoke(messages)
    messages.append(ai_msg)

    print("--- 2. Full Tool Loop ---")
    print("Tool calls requested:", ai_msg.tool_calls)

    # Step 2: Run each requested tool locally and append the ToolMessage
    if ai_msg.tool_calls:
        for tool_call in ai_msg.tool_calls:
            tool_result = get_weather.invoke(tool_call)
            messages.append(tool_result)
            print("Tool result:", tool_result.content)

        # Step 3: Send the tool results back to get the final answer
        final_response = model_with_tools.invoke(messages)
        print("Final answer:", final_response.text)
    else:
        # Model answered directly without needing any tool
        print("Final answer:", ai_msg.text)
