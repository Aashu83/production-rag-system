"""Load `.txt`, `.md`, and `.pdf` documents with citation metadata."""

from __future__ import annotations

from pathlib import Path

from src.models import Document

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


def load_file(path: str | Path) -> list[Document]:
    """Load a single file into one or more `Document` objects.

    PDFs emit one `Document` per non-empty page with 1-based `page` metadata.
    Text and Markdown files emit one `Document` with `file_name` metadata.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    if suffix == ".pdf":
        return _load_pdf(file_path)

    text = file_path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    return [
        Document(
            text=text,
            source=str(file_path.as_posix()),
            metadata={"file_name": file_path.name, "file_type": suffix.lstrip(".")},
        )
    ]


def _load_pdf(file_path: Path) -> list[Document]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - optional runtime dependency
        raise ImportError(
            "Loading PDF files requires `pypdf`. Install it with `pip install pypdf`."
        ) from exc

    reader = PdfReader(str(file_path))
    docs: list[Document] = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        docs.append(
            Document(
                text=text,
                source=str(file_path.as_posix()),
                metadata={
                    "file_name": file_path.name,
                    "file_type": "pdf",
                    "page": page_num,
                },
            )
        )
    return docs


def load_directory(directory: str | Path, recursive: bool = True) -> list[Document]:
    """Load all supported documents from a directory in deterministic path order."""
    root = Path(directory)
    if not root.is_dir():
        raise NotADirectoryError(f"Not a directory: {root}")

    pattern = "**/*" if recursive else "*"
    files = sorted(
        p for p in root.glob(pattern) if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    documents: list[Document] = []
    for file_path in files:
        documents.extend(load_file(file_path))
    return documents
