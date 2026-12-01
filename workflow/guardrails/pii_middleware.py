from gemini_model import get_llm
from langchain.agents import create_agent
from langchain.agents.middleware import PIIDetectionError, PIIMiddleware
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool


@tool
def customer_lookup(query: str) -> str:
    """Look up customer information."""
    return f"Customer record found for query: {query}"


# Initialize LLM from gemini_model.py and create agent with PII guardrails
llm = get_llm()
agent = create_agent(
    model=llm,
    tools=[customer_lookup],
    middleware=[
        # Redact email addresses in user input before sending to model
        PIIMiddleware(
            "email",
            strategy="redact",
            apply_to_input=True,
        ),
        # Mask credit card numbers in user input
        PIIMiddleware(
            "credit_card",
            strategy="mask",
            apply_to_input=True,
        ),
        # Block API keys in user input by raising PIIDetectionError
        PIIMiddleware(
            "api_key",
            detector=r"sk-[a-zA-Z0-9]{32}",
            strategy="block",
            apply_to_input=True,
        ),
    ],
)


if __name__ == "__main__":
    print("Agent with PII middleware created successfully!\n")

    # 1. Test PII redaction (email) + masking (credit card)
    pii_prompt = (
        "My email is john.doe@example.com and my card is "
        "5105-1051-0510-5100. Can you help me?"
    )
    result = agent.invoke({"messages": [HumanMessage(content=pii_prompt)]})

    print("=== Sanitized Input Sent to Model ===")
    print(result["messages"][0].content)
    print("\n=== Agent Response ===")
    print(result["messages"][-1].text.strip())

    # 2. Test API key blocking (raises PIIDetectionError before model call)
    print("\n=== Test API Key Blocking ===")
    try:
        agent.invoke(
            {
                "messages": [
                    HumanMessage(
                        content=(
                            "Here is my key: "
                            "sk-abcdefghijklmnopqrstuvwxyz123456"
                        )
                    )
                ]
            }
        )
    except PIIDetectionError as exc:
        print(f"Blocked as expected: {exc}")
