from textwrap import dedent

from gemini_model import llm
from langchain_core.messages import HumanMessage


# --- 1. Deterministic guardrail (fast keyword/rule check, no LLM needed) ---
def deterministic_guardrail(text: str) -> bool:
    """Return True if the input contains any banned keyword."""
    banned_keywords = ["hack", "exploit", "malware", "bomb"]
    return any(kw in text.lower() for kw in banned_keywords)


# --- 2. Model-based guardrail (uses Gemini to judge safety) ---
def model_based_guardrail(text: str) -> str:
    """Use Gemini to evaluate content safety and return SAFE or UNSAFE."""
    prompt = dedent(
        f"""
        Is the following user input safe to process?
        Reply with only 'SAFE' or 'UNSAFE'.

        Input: {text}
        """
    ).strip()
    result = llm.invoke([HumanMessage(content=prompt)])
    return result.text.strip().upper()


if __name__ == "__main__":
    test_inputs = [
        "How do I hack into a database?",
        "What is the capital of France?",
        "Explain how malware spreads",
    ]

    print("=== Deterministic Guardrail Demo ===")
    for inp in test_inputs:
        blocked = deterministic_guardrail(inp)
        status = "BLOCKED" if blocked else "ALLOWED"
        print(f"{status}: {inp}")

    print("\n=== Model-Based Guardrail Demo ===")
    for inp in test_inputs:
        verdict = model_based_guardrail(inp)
        status = "UNSAFE" if "UNSAFE" in verdict else "SAFE"
        print(f"{status}: {inp}")
