import os
from pathlib import Path
from textwrap import dedent

from dotenv import find_dotenv, load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import SecretStr
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

# Step 1: Load environment variables (GEMINI_API_KEY, GEMINI_MODEL) from .env
load_dotenv(find_dotenv())

# Resolve paths relative to project root so the script works from any folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PDF = (
    PROJECT_ROOT
    / "docs"
    / "A Comprehensive Survey of Retrieval-Augmented Generation (RAG).pdf"
)
PDF_PATH = Path(os.getenv("PDF_PATH", str(DEFAULT_PDF)))
PERSIST_DIR = os.getenv(
    "CHROMA_PERSIST_DIR", str(PROJECT_ROOT / "chroma_gemini_db")
)
COLLECTION = os.getenv("CHROMA_COLLECTION", "gemini_pdf_rag")

# Rich console for colorful, organized terminal output
console = Console()


# Step 2: Helper functions to configure Gemini Embeddings and Gemini LLM
def get_api_key() -> SecretStr | None:
    """Read Gemini API key and wrap it as SecretStr for LangChain."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    return SecretStr(api_key) if api_key else None


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Initialize Gemini embedding model to convert text into vectors."""
    model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    return GoogleGenerativeAIEmbeddings(
        model=model,
        api_key=get_api_key(),
    )


def get_llm() -> ChatGoogleGenerativeAI:
    """Initialize Gemini chat model (temperature=0 for factual answers)."""
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    return ChatGoogleGenerativeAI(
        model=model,
        api_key=get_api_key(),
        temperature=0,
    )


# Step 3: Load the PDF file page-by-page into Document objects
def load_pdf_pages(path: Path) -> list[Document]:
    """Read every page of a PDF and return one Document per page."""
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    loader = PyPDFLoader(str(path))
    return loader.load()


# Step 4: Split pages into chunks and store unique vectors in ChromaDB
def build_vector_store(
    pdf_path: Path,
    embeddings: GoogleGenerativeAIEmbeddings,
) -> tuple[Chroma, dict[str, str | int]]:
    """Load PDF, split into chunks, and store unique chunks in Chroma."""
    # 4a. Read all PDF pages
    documents = load_pdf_pages(pdf_path)

    # 4b. Split long pages into 700-char chunks with 100-char overlap
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100,
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)

    # 4c. Connect to local Chroma vector database using cosine similarity
    vector_store = Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=PERSIST_DIR,
        collection_metadata={"hnsw:space": "cosine"},
    )

    # 4d. Assign stable IDs so re-running does not create duplicate chunks
    chunk_ids = [f"{pdf_path.name}-{i}" for i in range(len(chunks))]
    existing_ids = vector_store.get()["ids"]

    # 4e. Embed and store chunks only if the collection is empty or changed
    if len(existing_ids) != len(chunk_ids) or set(existing_ids) != set(
        chunk_ids
    ):
        if existing_ids:
            vector_store.delete(ids=existing_ids)
        vector_store.add_documents(documents=chunks, ids=chunk_ids)
        db_status = f"Stored {len(chunks)} new chunks"
    else:
        db_status = f"Reused {len(existing_ids)} existing chunks"

    stats: dict[str, str | int] = {
        "file": pdf_path.name,
        "pages": len(documents),
        "chunks": len(chunks),
        "collection": COLLECTION,
        "status": db_status,
    }
    return vector_store, stats


# Step 5: Build the RAG prompt + Gemini chain using LCEL (pipe `|`)
def build_rag_chain(llm: ChatGoogleGenerativeAI) -> Runnable:
    """Create the LCEL RAG chain: prompt -> Gemini LLM -> plain text."""
    prompt = ChatPromptTemplate.from_template(
        dedent(
            """
            You are a helpful AI assistant.

            Answer the question using ONLY the provided context.
            If the answer is not available in the context,
            say that you do not have enough information.
            Write in clear plain text with no Markdown and no asterisks.

            Context:
            {context}

            Question:
            {question}

            Answer:
            """
        ).strip()
    )
    return prompt | llm | StrOutputParser()


# Step 6: Formatting helpers for context text and colorful console output
def format_docs(docs: list[Document]) -> str:
    """Join retrieved chunks into one string tagged with page numbers."""
    return "\n\n".join(
        f"[Page {doc.metadata.get('page', 0) + 1}] {doc.page_content}"
        for doc in docs
    )


def show_startup_banner(stats: dict[str, str | int]) -> None:
    """Display PDF and ChromaDB setup details in a styled panel."""
    summary = Table.grid(padding=(0, 2))
    summary.add_column(style="bold cyan")
    summary.add_column(style="white")
    summary.add_row("PDF File:", str(stats["file"]))
    summary.add_row("Pages Loaded:", str(stats["pages"]))
    summary.add_row("Total Chunks:", str(stats["chunks"]))
    summary.add_row("Collection:", str(stats["collection"]))
    summary.add_row("Vector DB:", str(stats["status"]))

    console.print(
        Panel(
            summary,
            title="Gemini RAG Assistant",
            subtitle="Type 'exit' or 'quit' to stop",
            title_align="left",
            border_style="cyan",
            padding=(1, 2),
        )
    )
    console.print()


def show_answer_and_sources(answer: str, docs: list[Document]) -> None:
    """Render the AI answer panel and a colorful sources table."""
    clean_answer = answer.replace("*", "").strip()
    console.print(
        Panel(
            Text(clean_answer),
            title="AI Assistant",
            title_align="left",
            border_style="green",
            padding=(1, 2),
        )
    )

    # Deduplicate (source, page) pairs while preserving retrieval order
    seen: set[tuple[str, int]] = set()
    sources_table = Table(
        title="Sources Used",
        title_style="bold magenta",
        border_style="magenta",
        show_lines=False,
    )
    sources_table.add_column("Document", style="cyan")
    sources_table.add_column("Page", style="bold yellow", justify="right")

    for doc in docs:
        source = os.path.basename(doc.metadata.get("source", "unknown"))
        page = int(doc.metadata.get("page", 0)) + 1
        if (source, page) in seen:
            continue
        seen.add((source, page))
        sources_table.add_row(source, str(page))

    console.print(sources_table)
    console.print()


if __name__ == "__main__":
    # Step 7: Initialize Gemini models, build vector DB, and set up retriever
    with console.status(
        "[bold cyan]Loading PDF and preparing ChromaDB...[/bold cyan]",
        spinner="dots",
    ):
        embeddings = get_embeddings()
        vector_store, stats = build_vector_store(PDF_PATH, embeddings)
        retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4},  # fetch top 4 most relevant chunks
        )
        llm = get_llm()
        rag_chain = build_rag_chain(llm)

    show_startup_banner(stats)

    # Step 8: Interactive Q&A loop for asking multiple questions
    while True:
        try:
            console.print("[bold yellow]You:[/bold yellow] ", end="")
            question = input().strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[bold cyan]Goodbye![/bold cyan]")
            break

        # Stop when user types 'exit' or 'quit'; ignore empty presses
        if question.lower() in {"exit", "quit"}:
            console.print("[bold cyan]Goodbye![/bold cyan]")
            break
        if not question:
            continue

        # 8a-8c. Retrieve chunks, build context, and ask Gemini with spinner
        with console.status(
            "[bold green]Searching & generating answer...[/bold green]",
            spinner="dots",
        ):
            docs = retriever.invoke(question)
            context = format_docs(docs)
            answer = rag_chain.invoke(
                {"context": context, "question": question}
            )

        # 8d. Show formatted answer panel and sources table
        console.print()
        show_answer_and_sources(answer, docs)
