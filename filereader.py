"""PDF reading helpers that preserve original filenames and 1-based page numbers."""

from __future__ import annotations

import io
import os
from collections.abc import Iterable
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader


def read_pdf_pages(
    source: str | os.PathLike[str] | io.IOBase,
    filename: str | None = None,
) -> list[Document]:
    """Read a PDF and return one Document per non-empty page.

    Args:
        source: File path or binary stream for the PDF.
        filename: Original PDF filename to store in metadata["source"].
            Defaults to the basename of ``source`` when a path is provided.

    Returns:
        List of page-level Documents with ``source`` and 1-based ``page`` metadata.
    """
    if filename is not None:
        source_name = Path(filename).name
    elif isinstance(source, (str, os.PathLike)):
        source_name = Path(source).name
    else:
        source_name = Path(getattr(source, "name", "unknown.pdf")).name

    reader = PdfReader(source)
    documents: list[Document] = []

    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": source_name,
                    "page": page_num,
                },
            )
        )

    return documents


def read_multiple_pdfs(pdf_paths: Iterable[str | os.PathLike[str]]) -> list[Document]:
    """Read multiple PDF files and return a combined list of page-level Documents."""
    all_docs: list[Document] = []
    for pdf_path in pdf_paths:
        all_docs.extend(read_pdf_pages(pdf_path))
    return all_docs
