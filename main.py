"""Streamlit interface for asking questions about uploaded documents."""

from __future__ import annotations

import hashlib
import io
import uuid

import streamlit as st
from deepagents import create_deep_agent
from deepagents.backends import StateBackend
from langchain.chat_models import init_chat_model
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.memory import InMemorySaver
from dotenv import load_dotenv

from filereader import read_pdf_pages
from tools import create_search_documentation_tool

load_dotenv()


from prompts import (
    CHUNK_ANALYST_INSTRUCTIONS,
    RAG_WORKFLOW_INSTRUCTIONS,
    SUBAGENT_DELEGATION_INSTRUCTIONS,
)


def apply_dashboard_theme() -> None:
    """Apply the dark emerald dashboard styling used by the project thumbnail."""
    st.markdown(
        """
        <style>
        :root {
            --emerald: #18b66a;
            --emerald-bright: #4ade80;
            --emerald-dark: #087443;
            --surface: #111716;
            --surface-raised: #17201e;
            --border: #2a3834;
            --muted: #9aaba5;
        }

        .stApp {
            color: #f4f7f5;
            background:
                radial-gradient(circle at 85% 0%, rgba(18, 143, 83, 0.20), transparent 32rem),
                radial-gradient(circle at 10% 100%, rgba(5, 95, 54, 0.16), transparent 28rem),
                #090d0c;
        }

        [data-testid="stHeader"] {
            background: transparent;
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #101715 0%, #0b100f 100%);
            border-right: 1px solid var(--border);
        }

        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] label {
            color: #c9d4d0;
        }

        .block-container {
            max-width: 1180px;
            padding-top: 2.2rem;
            padding-bottom: 4rem;
        }

        .rag-hero {
            position: relative;
            overflow: hidden;
            margin-bottom: 1.5rem;
            padding: 1.7rem 2rem;
            border: 1px solid #254237;
            border-radius: 18px;
            background: linear-gradient(115deg, rgba(21, 44, 36, .96), rgba(14, 21, 19, .96));
            box-shadow: 0 18px 50px rgba(0, 0, 0, .28);
        }

        .rag-hero::after {
            content: "";
            position: absolute;
            width: 280px;
            height: 280px;
            right: -80px;
            top: -150px;
            border-radius: 50%;
            background: rgba(24, 182, 106, .18);
            filter: blur(20px);
        }

        .rag-eyebrow {
            margin-bottom: .45rem;
            color: var(--emerald-bright);
            font-size: .76rem;
            font-weight: 800;
            letter-spacing: .16em;
            text-transform: uppercase;
        }

        .rag-title {
            margin: 0;
            color: #ffffff;
            font-size: clamp(2rem, 4vw, 3.25rem);
            font-weight: 850;
            letter-spacing: -.045em;
            line-height: 1;
        }

        .rag-title span { color: var(--emerald-bright); }

        .rag-subtitle {
            max-width: 690px;
            margin: .85rem 0 0;
            color: var(--muted);
            font-size: 1rem;
        }

        [data-testid="stFileUploaderDropzone"],
        [data-testid="stChatMessage"],
        div[data-testid="stAlert"] {
            border: 1px solid var(--border);
            border-radius: 14px;
            background: rgba(20, 29, 27, .90);
        }

        [data-testid="stChatMessage"] {
            margin-bottom: .7rem;
            padding: .35rem .45rem;
        }

        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
            border-left: 3px solid var(--emerald);
        }

        .stButton > button[kind="primary"] {
            border: 1px solid #31ce80;
            background: linear-gradient(135deg, #15975a, #087443);
            color: white;
            font-weight: 750;
            box-shadow: 0 8px 24px rgba(18, 166, 93, .22);
        }

        .stButton > button[kind="primary"]:hover {
            border-color: #65e59d;
            background: linear-gradient(135deg, #1db86c, #09864d);
        }

        .stButton > button[kind="secondary"] {
            border-color: var(--border);
            background: var(--surface-raised);
            color: #dbe5e1;
        }

        [data-testid="stChatInput"] {
            border: 1px solid #315144;
            border-radius: 14px;
            background: #121a18;
            box-shadow: 0 10px 35px rgba(0, 0, 0, .25);
        }

        [data-testid="stChatInput"]:focus-within {
            border-color: var(--emerald);
            box-shadow: 0 0 0 2px rgba(24, 182, 106, .14);
        }

        [data-testid="stFileUploaderDropzone"] button {
            border-color: #277e55;
            background: #163326;
            color: #dff8e9;
        }

        h1, h2, h3 { letter-spacing: -.025em; }
        a { color: var(--emerald-bright) !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def uploaded_file_to_documents(uploaded_file) -> list[Document]:
    """Extract text from a supported Streamlit UploadedFile as Documents.

    PDFs are returned as one Document per non-empty page with ``source`` and
    1-based ``page`` metadata. Plain text and Markdown files return one Document.
    """
    raw_data = uploaded_file.getvalue()
    suffix = uploaded_file.name.rsplit(".", 1)[-1].lower()

    if suffix == "pdf":
        documents = read_pdf_pages(io.BytesIO(raw_data), filename=uploaded_file.name)
        if not documents:
            raise ValueError(f"No readable text was found in {uploaded_file.name}.")
        return documents

    text = raw_data.decode("utf-8", errors="replace").strip()
    if not text:
        raise ValueError(f"No readable text was found in {uploaded_file.name}.")

    return [Document(page_content=text, metadata={"source": uploaded_file.name})]


def file_set_id(uploaded_files) -> str:
    """Return a stable identifier for the currently uploaded file contents."""
    digest = hashlib.sha256()
    for uploaded_file in uploaded_files:
        digest.update(uploaded_file.name.encode("utf-8"))
        digest.update(uploaded_file.getvalue())
    return digest.hexdigest()


@st.cache_resource(show_spinner="Loading embedding model...")
def load_embeddings() -> HuggingFaceEmbeddings:
    """Load and cache the local HuggingFace embedding model across reruns."""
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


@st.cache_resource
def get_checkpointer() -> InMemorySaver:
    """Return a single shared LangGraph InMemorySaver checkpointer."""
    return InMemorySaver()


def new_thread_id() -> str:
    """Generate a unique conversation thread ID for LangGraph checkpointing."""
    return f"conv-{uuid.uuid4().hex}"


def thread_config(thread_id: str) -> dict:
    """Build the LangGraph runnable config for a conversation thread."""
    return {"configurable": {"thread_id": thread_id}}


def dedupe_and_group_sources(sources: list[dict]) -> list[dict]:
    """Deduplicate identical chunks and group excerpts by (source, page)."""
    seen_chunks: set[tuple[str, int | None, str]] = set()
    grouped: dict[tuple[str, int | None], dict] = {}

    for item in sources:
        source = item.get("source", "unknown")
        page = item.get("page")
        content = (item.get("content") or "").strip()
        chunk_key = (source, page, content)
        if not content or chunk_key in seen_chunks:
            continue
        seen_chunks.add(chunk_key)

        group_key = (source, page)
        if group_key not in grouped:
            grouped[group_key] = {
                "source": source,
                "page": page,
                "chunks": [],
            }
        grouped[group_key]["chunks"].append(content)

    return list(grouped.values())


def get_thread_messages(agent, thread_id: str) -> list[dict]:
    """Read persisted messages and per-turn retrieved sources from LangGraph."""
    snapshot = agent.get_state(thread_config(thread_id))
    raw_messages = snapshot.values.get("messages", []) if snapshot and snapshot.values else []
    display_messages: list[dict] = []
    pending_sources: list[dict] = []

    for message in raw_messages:
        if isinstance(message, HumanMessage):
            pending_sources = []
            text = getattr(message, "text", "") or str(message.content)
            if text:
                display_messages.append({"role": "user", "content": text, "sources": []})
        elif isinstance(message, ToolMessage):
            if message.name == "search_documentation" and isinstance(message.artifact, list):
                pending_sources.extend(message.artifact)
        elif isinstance(message, AIMessage):
            text = getattr(message, "text", "")
            if text and not getattr(message, "tool_calls", None):
                display_messages.append(
                    {
                        "role": "assistant",
                        "content": text,
                        "sources": dedupe_and_group_sources(pending_sources),
                    }
                )
                pending_sources = []

    return display_messages


def render_sources(sources: list[dict]) -> None:
    """Render retrieved document sources inside a collapsible Sources section."""
    with st.expander("Sources"):
        if not sources:
            st.caption("No document sources were retrieved for this response.")
            return
        for group in sources:
            source = group["source"]
            page = group["page"]
            heading = (
                f"**Source: {source}, Page: {page}**"
                if page is not None
                else f"**Source: {source}**"
            )
            st.markdown(heading)
            for idx, chunk_text in enumerate(group["chunks"], start=1):
                if len(group["chunks"]) > 1:
                    st.caption(f"Excerpt {idx}")
                st.code(chunk_text, language=None, wrap_lines=True)


def start_new_conversation() -> None:
    """Create and activate a new isolated conversation thread ID."""
    new_id = new_thread_id()
    st.session_state.thread_ids.append(new_id)
    st.session_state.active_thread_id = new_id


def build_agent(documents: list[Document]):
    """Build a session-local vector index and checkpointed Deep Agent."""
    embeddings = load_embeddings()
    vector_store = InMemoryVectorStore(embeddings)
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)
    vector_store.add_documents(chunks)

    backend = StateBackend()
    search_documentation = create_search_documentation_tool(vector_store, backend, k=4)

    instructions = (
        RAG_WORKFLOW_INSTRUCTIONS
        + "\n\n"
        + SUBAGENT_DELEGATION_INSTRUCTIONS.format(max_concurrent_analysts=3)
    )
    analyst = {
        "name": "chunk-analyst",
        "description": "Analyze one retrieved document chunk for the user's question.",
        "system_prompt": CHUNK_ANALYST_INSTRUCTIONS,
    }
    agent = create_deep_agent(
        model=init_chat_model(model="groq:openai/gpt-oss-120b"),
        tools=[search_documentation],
        backend=backend,
        system_prompt=instructions,
        subagents=[analyst],
        checkpointer=get_checkpointer(),
    )
    return agent, len(chunks)


def final_text(result: dict) -> str:
    """Extract the last readable model message from an agent result."""
    for message in reversed(result.get("messages", [])):
        text = getattr(message, "text", "")
        if text:
            return text
    return "The agent completed the request but did not return a text response."


def main() -> None:
    st.set_page_config(
        page_title="Document Q&A",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_dashboard_theme()
    st.markdown(
        """
        <section class="rag-hero">
            <div class="rag-eyebrow">LangChain · Retrieval augmented generation</div>
            <h1 class="rag-title">Chat with your <span>knowledge</span></h1>
            <p class="rag-subtitle">
                Upload your documents, build a semantic index, and get grounded answers
                from an agent that searches before it speaks.
            </p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    if "thread_ids" not in st.session_state:
        initial_thread = new_thread_id()
        st.session_state.thread_ids = [initial_thread]
        st.session_state.active_thread_id = initial_thread

    with st.sidebar:
        st.markdown("### ◈ Knowledge base")
        uploaded_files = st.file_uploader(
            "Upload one or more files",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
        )
        process_clicked = st.button(
            "Process documents",
            type="primary",
            disabled=not uploaded_files,
            width="stretch",
        )

        if process_clicked:
            try:
                current_file_set = file_set_id(uploaded_files)
                with st.spinner("Reading, splitting, and indexing documents..."):
                    documents: list[Document] = []
                    for item in uploaded_files:
                        documents.extend(uploaded_file_to_documents(item))
                    agent, chunk_count = build_agent(documents)
                st.session_state.agent = agent
                st.session_state.file_set_id = current_file_set
                fresh_thread = new_thread_id()
                st.session_state.thread_ids = [fresh_thread]
                st.session_state.active_thread_id = fresh_thread
                st.success(
                    f"Indexed {len(uploaded_files)} files ({len(documents)} pages/docs) "
                    f"into {chunk_count} chunks."
                )
            except Exception as exc:
                st.error(f"Could not process the documents: {exc}")

        if uploaded_files and "file_set_id" in st.session_state:
            if file_set_id(uploaded_files) != st.session_state.file_set_id:
                st.warning("The selected files changed. Process them before asking questions.")

        if len(st.session_state.thread_ids) > 1:
            st.selectbox(
                "Conversation",
                options=st.session_state.thread_ids,
                format_func=lambda tid: f"Chat {st.session_state.thread_ids.index(tid) + 1} ({tid[-6:]})",
                key="active_thread_id",
            )

        st.button(
            "New conversation",
            on_click=start_new_conversation,
            width="stretch",
        )

    active_thread_id = st.session_state.active_thread_id

    if "agent" in st.session_state:
        for message in get_thread_messages(st.session_state.agent, active_thread_id):
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message["role"] == "assistant":
                    render_sources(message["sources"])

    question = st.chat_input(
        "Ask a question about your documents",
        disabled="agent" not in st.session_state,
    )
    if question:
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching and analyzing your documents..."):
                try:
                    st.session_state.agent.invoke(
                        {"messages": [HumanMessage(content=question)]},
                        config=thread_config(active_thread_id),
                    )
                except Exception as exc:
                    st.error(f"I couldn't answer that question: {exc}")
                else:
                    st.rerun()

    if "agent" not in st.session_state:
        st.info("Upload and process at least one document in the sidebar (click `>>` at the top-left if collapsed) to begin.")


if __name__ == "__main__":
    main()