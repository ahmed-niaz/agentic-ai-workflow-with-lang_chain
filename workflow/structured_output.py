import os

from dotenv import find_dotenv, load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field, SecretStr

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


class CustomerInfo(BaseModel):
    name: str = Field(description="Customer's full name")
    email: str = Field(description="Customer's email")
    skills: list[str] = Field(description="Customer's skills")
    experience: int = Field(ge=0)


# Initialize LLM instance
llm = get_llm()

# Prompt template that turns structured CustomerInfo fields into plain text
prompt = ChatPromptTemplate.from_template(
    "Write one short plain-text introduction (no markdown or asterisks) "
    "using this customer data:\n"
    "Name: {name}\n"
    "Email: {email}\n"
    "Skills: {skills}\n"
    "Experience: {experience} years"
)


if __name__ == "__main__":
    # Structured input data validated by Pydantic
    customer = CustomerInfo(
        name="Ali Ahmed",
        email="ali@example.com",
        skills=["Python", "FastAPI"],
        experience=3,
    )

    # Pass each field explicitly and send to Gemini
    messages = prompt.format_messages(
        name=customer.name,
        email=customer.email,
        skills=", ".join(customer.skills),
        experience=customer.experience,
    )
    response = llm.invoke(messages)
    print(response.text)
