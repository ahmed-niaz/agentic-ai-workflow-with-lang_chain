import os
import smtplib
from email.message import EmailMessage

from dotenv import find_dotenv, load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import SecretStr

# Load environment variables (GEMINI_API_KEY, SMTP_USER, SMTP_APP_PASSWORD)
load_dotenv(find_dotenv())

SMTP_HOST = os.getenv("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "465"))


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


@tool
def send_email(to: str, subject: str, body: str) -> str:
    """Send an email to a recipient with a clear subject and body."""
    smtp_user = os.getenv("SMTP_USER")
    smtp_password = os.getenv("SMTP_APP_PASSWORD")

    # Validate credentials early (also narrows str | None -> str for Mypy)
    if not smtp_user or not smtp_password:
        return (
            "Configuration error: set SMTP_USER and SMTP_APP_PASSWORD "
            "in your .env file."
        )

    msg = EmailMessage()
    msg["From"] = smtp_user
    msg["To"] = to
    msg["Subject"] = subject
    msg.set_content(body)

    try:
        with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT) as smtp:
            smtp.login(smtp_user, smtp_password)
            smtp.send_message(msg)
    except smtplib.SMTPException as exc:
        return f"Failed to send email: {exc}"

    return f"Email sent to {to} with subject '{subject}'."


# Initialize LLM and email agent
llm = get_llm()
agent = create_agent(
    model=llm,
    tools=[send_email],
    system_prompt=(
        "You are a helpful email assistant. "
        "When asked to email someone, write a clear subject and a polite "
        "plain-text body, then call send_email."
    ),
)


def ask_email_agent(instruction: str) -> str:
    """Send an email instruction to the agent and return its reply."""
    result = agent.invoke({"messages": [HumanMessage(content=instruction)]})
    return result["messages"][-1].text.replace("*", "").strip()


if __name__ == "__main__":
    # Ask agent to send email
    email_request = (
        "Email niazahmed.an@gmail.com: "
        "Let them know the meeting has been moved to 5 PM."
    )

    print("Request:", email_request)
    reply = ask_email_agent(email_request)
    print("Agent Reply:", reply)
