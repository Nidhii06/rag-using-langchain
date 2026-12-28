"""Retrieval tool factory for the DeepAgents RAG application."""

from __future__ import annotations

import uuid
from typing import Any

from deepagents.backends import StateBackend
from langchain.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore


def create_search_documentation_tool(
    vector_store: InMemoryVectorStore,
    backend: StateBackend,
    k: int = 4,
):
    """Create a ``search_documentation`` tool bound to a vector store and backend.

    Uses ``content_and_artifact`` so retrieved source metadata and chunk text are
    stored on ``ToolMessage.artifact`` inside LangGraph's checkpointed state
    (isolated per ``thread_id`` and kept separate from LLM message text).
    """

    @tool(response_format="content_and_artifact", parse_docstring=True)
    def search_documentation(query: str) -> tuple[str, list[dict[str, Any]]]:
        """Search uploaded documents and save matching chunks to the agent filesystem.

        Args:
            query: Natural-language search query.

        Returns:
            File paths where retrieved chunks were saved under /retrieved/, plus
            structured source records stored on the ToolMessage artifact.
        """
        retrieved_docs = vector_store.similarity_search(query, k=k)
        batch_id = uuid.uuid4().hex[:8]
        uploads: list[tuple[str, bytes]] = []
        saved_paths: list[str] = []
        sources: list[dict[str, Any]] = []

        for index, doc in enumerate(retrieved_docs, start=1):
            path = f"/retrieved/{batch_id}/chunk_{index}.md"
            source = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page")
            citation = (
                f"Source: {source}, Page: {page}"
                if page is not None
                else f"Source: {source}"
            )
            content = f"# {citation}\n\n{doc.page_content}"
            uploads.append((path, content.encode("utf-8")))
            saved_paths.append(path)
            sources.append(
                {
                    "source": source,
                    "page": page,
                    "content": doc.page_content,
                    "path": path,
                }
            )

        backend.upload_files(uploads)
        message = f"Saved {len(saved_paths)} document chunks:\n" + "\n".join(saved_paths)
        return message, sources

    return search_documentation
