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
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import SecretStr
from rich.console import Console
from rich.panel import Panel

# Load environment variables (GEMINI_API_KEY, GEMINI_MODEL) from .env
load_dotenv(find_dotenv())

# Resolve paths relative to the project root so the script runs from anywhere
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PDF_PATH = (
    PROJECT_ROOT
    / "docs"
    / "A Comprehensive Survey of Retrieval-Augmented Generation (RAG).pdf"
)
CHROMA_DIR = PROJECT_ROOT / "chroma_langchain_db"

console = Console()


def show_panel(title: str, body: str, border_style: str = "cyan") -> None:
    """Print organized text inside a titled terminal panel."""
    console.print(
        Panel(
            body.strip(),
            title=title,
            title_align="left",
            border_style=border_style,
            padding=(1, 2),
        )
    )
    console.print()


def load_pdf_documents(pdf_path: Path) -> list[Document]:
    """Step 1: Load all pages from the PDF file as Document objects."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    loader = PyPDFLoader(str(pdf_path))
    return loader.load()


def split_documents(documents: list[Document]) -> list[Document]:
    """Step 2: Split long pages into smaller overlapping chunks for RAG."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", " ", ""],
        add_start_index=True,
    )
    return splitter.split_documents(documents)


def get_embeddings() -> HuggingFaceEmbeddings:
    """Step 3: Initialize the local HuggingFace sentence embedding model."""
    # Vector = list of numbers; Embedding = vector capturing semantic meaning
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        encode_kwargs={"normalize_embeddings": True},
    )


def build_vector_store(
    chunks: list[Document],
    embeddings: HuggingFaceEmbeddings,
) -> tuple[Chroma, str]:
    """Step 4: Open ChromaDB and store chunks once (no duplicates)."""
    vector_store = Chroma(
        collection_name="langchain_rag",
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )

    existing_ids = vector_store.get()["ids"]
    chunk_ids = [
        f"p{doc.metadata.get('page', 0)}_s{doc.metadata.get('start_index', i)}"
        for i, doc in enumerate(chunks)
    ]

    # Re-index only if DB is empty or has old/duplicate records
    if len(existing_ids) != len(chunk_ids) or set(existing_ids) != set(
        chunk_ids
    ):
        if existing_ids:
            vector_store.delete(ids=existing_ids)
        vector_store.add_documents(documents=chunks, ids=chunk_ids)
        status = f"Indexed {len(chunks)} unique chunks into ChromaDB."
    else:
        status = f"Loaded {len(existing_ids)} existing unique chunks."

    return vector_store, status


def get_llm() -> ChatGoogleGenerativeAI:
    """Initialize the Gemini chat model using keys from .env."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    return ChatGoogleGenerativeAI(
        model=model,
        # ChatGoogleGenerativeAI expects SecretStr | None instead of plain str
        api_key=SecretStr(api_key) if api_key else None,
    )


def build_rag_chain(llm: ChatGoogleGenerativeAI) -> Runnable:
    """Create the LCEL RAG chain: prompt | llm | StrOutputParser."""
    prompt = ChatPromptTemplate.from_template(
        dedent(
            """
            You are a helpful AI assistant.

            Answer the question using only the provided context.
            If the answer is not in the context, say you do not have
            enough information.
            Write in clear plain text with no Markdown and no asterisks.

            Context:
            {context}

            Question:
            {question}

            Answer:
            """
        ).strip()
    )
    # Single pipe `|` connects steps in LangChain Expression Language (LCEL)
    return prompt | llm | StrOutputParser()


def format_chunks(docs: list[Document], label: str) -> str:
    """Format retrieved documents cleanly with page numbers and dividers."""
    sections = []
    for index, doc in enumerate(docs, start=1):
        page = doc.metadata.get("page_label", doc.metadata.get("page", "?"))
        sections.append(
            f"[{label} {index} | Page {page}]\n{doc.page_content.strip()}"
        )
    return "\n\n".join(sections)


if __name__ == "__main__":
    # --- 1. Load PDF & 2. Split into chunks ---
    documents = load_pdf_documents(PDF_PATH)
    chunks = split_documents(documents)

    # --- 3. Create embeddings & 4. Store unique chunks in ChromaDB ---
    embeddings = get_embeddings()
    vector_store, db_status = build_vector_store(chunks, embeddings)

    summary_text = (
        f"PDF File: {PDF_PATH.name}\n"
        f"Pages Loaded: {len(documents)}\n"
        f"Total Chunks: {len(chunks)}\n"
        f"ChromaDB: {db_status}"
    )
    show_panel("1. PDF & Vector Store Summary", summary_text)

    # --- 5. Similarity search (direct vector lookup) ---
    search_query = "How did hybrid NLP models evolve into modern RAG systems?"
    search_results = vector_store.similarity_search(search_query, k=4)
    show_panel(
        "2. Similarity Search (Top 4)",
        f"Query: {search_query}\n\n"
        + format_chunks(search_results, "Result"),
    )

    # --- 6. Retriever lookup + build context string ---
    question = (
        "What role do re-rankers and attention mechanisms play in RAG?"
    )
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    retrieved_docs = retriever.invoke(question)
    show_panel(
        "3. Retrieved Chunks (Top 3)",
        f"Question: {question}\n\n"
        + format_chunks(retrieved_docs, "Chunk"),
    )

    context = "\n\n".join(doc.page_content for doc in retrieved_docs)

    # --- 7. Generate final grounded answer with Gemini ---
    llm = get_llm()
    chain = build_rag_chain(llm)
    response = chain.invoke({"context": context, "question": question})
    # Safety cleanup in case the model includes any stray asterisks
    clean_response = response.replace("*", "")

    show_panel(
        "4. Final RAG Answer",
        f"Question: {question}\n\n{clean_response}",
        border_style="green",
    )
