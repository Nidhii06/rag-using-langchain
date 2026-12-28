# Chat with Your Knowledge — Agentic RAG with LangChain

An interactive **Agentic Retrieval-Augmented Generation (RAG)** web app built with **Streamlit**, **LangChain DeepAgents**, **LangGraph**, **Groq**, and local **HuggingFace** embeddings.

Upload PDFs, text, or Markdown files and ask multi-turn questions grounded strictly in your documents—complete with **exact page-number citations**, **per-turn retrieved chunk inspection**, and **isolated conversation threads**.

## Features

- **Multi-format document ingestion** — Upload one or more `.pdf`, `.txt`, or `.md` files directly from the Streamlit sidebar.
- **1-based PDF page preservation** — Each non-empty PDF page becomes a separate LangChain `Document` carrying `source` (original filename) and `page` (1-based page number) metadata through chunking, embedding, storage, and retrieval.
- **Agentic RAG workflow** — Uses LangChain **DeepAgents** with a `search_documentation` retrieval tool and a `chunk-analyst` subagent that reads saved chunks from `StateBackend` before synthesizing an answer.
- **Fast local embeddings (cached)** — Uses `sentence-transformers/all-MiniLM-L6-v2` locally via `HuggingFaceEmbeddings`, cached across reruns with `@st.cache_resource` so re-indexing is fast.
- **Groq LLM inference** — Powered by `groq:openai/gpt-oss-120b` via `langchain-groq` (no OpenAI API key required).
- **True multi-turn conversation memory** — Uses LangGraph's `InMemorySaver` checkpointer and per-conversation `thread_id`s (messages are read back from LangGraph state, not stored in `st.session_state`). Start and switch between multiple isolated conversations right in the sidebar.
- **Verifiable source tracking** — Every assistant answer includes a collapsible **Sources** expander showing the exact PDF chunks retrieved for that turn, grouped by `(source, page)` with no duplicate citations. Source records are carried on `ToolMessage.artifact` via `content_and_artifact`, keeping them strictly separate from LLM message text.
- **Prompt-injection safeguards** — Retrieved document content is treated as reference data only, and the agent is instructed not to invent URLs or answer from memory when document evidence is missing.
- **Dark emerald theme** — Configured natively in `.streamlit/config.toml` with a custom hero header.

## Architecture

```mermaid
flowchart LR
    U[Uploaded PDF / TXT / MD] --> R[filereader.py<br/>1 Document per PDF page]
    R --> S[RecursiveCharacterTextSplitter<br/>preserves source & page]
    S --> E[HuggingFaceEmbeddings<br/>all-MiniLM-L6-v2, cached]
    E --> V[InMemoryVectorStore]
    Q[User Question] --> A[DeepAgent<br/>Groq + InMemorySaver]
    A -->|search_documentation| V
    V -->|k=4 chunks + metadata| T[StateBackend /retrieved/<br/>+ ToolMessage.artifact]
    T --> Sub[chunk-analyst subagent]
    Sub --> A
    A --> Out[Grounded Answer<br/>Source: file.pdf, Page: N]
    T --> Exp[Collapsible Sources Expander]
```

## Tech Stack

| Component | Technology |
| --- | --- |
| UI | [Streamlit](https://streamlit.io/) (`>=1.69.0`) |
| Agent Framework | [DeepAgents](https://docs.langchain.com/oss/python/deepagents/overview) (`create_deep_agent`, `StateBackend`) |
| Memory / Checkpointing | [LangGraph](https://langchain-ai.github.io/langgraph/) (`InMemorySaver` + `thread_id`) |
| LLM | [Groq](https://console.groq.com/) via `langchain-groq` (`groq:openai/gpt-oss-120b`) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` via `langchain-huggingface` |
| Vector Store | `InMemoryVectorStore` (`langchain-core`) |
| PDF Parsing | `pypdf` |
| Package Manager | [`uv`](https://docs.astral.sh/uv/) |

## Project Structure

```text
.
├── .streamlit/
│   └── config.toml      # Native dark emerald Streamlit theme
├── pdfs/                # Sample PDF folder
├── filereader.py        # Page-level PDF loader preserving filename & 1-based page metadata
├── tools.py             # search_documentation tool factory (content_and_artifact)
├── prompts.py           # Grounded RAG, chunk-analyst, and delegation system prompts
├── main.py              # Streamlit app (upload, cached embeddings, DeepAgent, memory, Sources UI)
├── indexing.py          # Standalone indexing script reading PDFs from DOC_PATHS
├── agent.py             # Standalone CLI agent prototype (requires local search_documentation/backend)
├── pyproject.toml       # Project dependencies and Python version
└── uv.lock              # Locked dependency versions
```

## Quick Start

### Prerequisites

- **Python `>=3.14`** (or adjust `requires-python` in `pyproject.toml` if targeting an earlier supported version)
- **[`uv`](https://docs.astral.sh/uv/)** installed
- A free **[Groq API key](https://console.groq.com/keys)**

### 1. Clone and install dependencies

```bash
git clone https://github.com/Nidhii06/rag-using-langchain.git
cd rag-using-langchain
uv sync
```

### 2. Configure environment variables

Create a `.env` file in the project root (already ignored by `.gitignore`):

```env
GROQ_API_KEY=gsk_your_groq_api_key_here
```

> **Tip:** Always use uppercase `GROQ_API_KEY` so it works on Linux/macOS and cloud hosts (environment variables are case-sensitive outside Windows).

### 3. Run the Streamlit app

```bash
uv run streamlit run main.py
```

The first time you process a document, `sentence-transformers/all-MiniLM-L6-v2` (~90 MB) will download from Hugging Face Hub and stay cached locally.

## Using the App

1. Open the **Knowledge base** sidebar on the left (click `>>` at the top-left if collapsed).
2. Upload one or more `.pdf`, `.txt`, or `.md` files and click **Process documents**.
3. Ask a question in the chat input.
4. Expand **Sources** below any answer to inspect the exact filenames, page numbers, and retrieved excerpts used for that response.
5. Ask follow-up questions in the same thread—context persists automatically via `InMemorySaver`.
6. Click **New conversation** to start an isolated thread, and use the **Conversation** dropdown to switch between threads.

## Deployment Notes

Because the embedding model (`all-MiniLM-L6-v2`) runs locally via PyTorch, it downloads automatically on first use in the cloud—no external embedding API is required:

- **Hugging Face Spaces (recommended free option):** Use the **Streamlit** SDK on the free CPU Basic tier (2 vCPU / 16 GB RAM, plenty of headroom for PyTorch + `sentence-transformers`). Add `GROQ_API_KEY` under *Settings → Variables and secrets*.
- **Streamlit Community Cloud:** Set the entry file to `main.py` and add `GROQ_API_KEY = "gsk_..."` under *Advanced settings → Secrets*. Note that the free tier has tighter RAM limits (~1 GB) when installing Linux PyTorch wheels, and you may want to align the Python version if `3.14` isn't available yet.
- **State lifetime:** `InMemoryVectorStore` and `InMemorySaver` are in-memory, so uploaded indexes and conversation checkpoints reset when the container restarts.

## Notes

- `.env` is ignored by `.gitignore` so API keys are never committed.
- If you want to customize the LLM, change the model string in `main.py` (e.g., `groq:openai/gpt-oss-20b` for a smaller/faster Groq model).
- `indexing.py` and `agent.py` are standalone scripts alongside the main Streamlit app (`main.py`).
