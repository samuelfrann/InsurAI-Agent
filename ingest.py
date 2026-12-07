"""Build or cleanly rebuild the ChromaDB vector store from insurance_docs/."""

from __future__ import annotations

import shutil
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT_DIR = Path(__file__).resolve().parent
DOCS_DIR = ROOT_DIR / "insurance_docs"
CHROMA_DIR = ROOT_DIR / "chroma_db"
CHROMA_TMP_DIR = ROOT_DIR / "chroma_db_build"
CHROMA_BACKUP_DIR = ROOT_DIR / "chroma_db_backup"

# Skip noisy web-scrape artifacts that add clutter without domain value
SKIP_NAME_PARTS = (
    "cdn-cgi",
    "email-protection",
    "account-registration",
    "account-forgotpassword",
    "application-form",
    "data-update-form",
    "2021-data-form",
    "associates-form",
    "shortcodes",
)


def _should_skip(path: Path) -> bool:
    if "_archived" in path.parts:
        return True
    name = path.name.lower()
    return any(part in name for part in SKIP_NAME_PARTS)


def _load_pdf_file(path: Path, source_type: str, doc_role: str) -> list[Document]:
    try:
        pages = PyPDFLoader(str(path)).load()
    except Exception as exc:
        print(f"  Skipped PDF {path.name}: {exc}")
        return []
    out: list[Document] = []
    for doc in pages:
        if not (doc.page_content or "").strip():
            continue
        doc.metadata.update({
            "source": str(path.relative_to(ROOT_DIR)),
            "filename": path.name,
            "source_type": source_type,
            "doc_role": doc_role,
        })
        out.append(doc)
    return out


def _load_text_file(path: Path, source_type: str, doc_role: str) -> list[Document]:
    try:
        content = path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError as exc:
        print(f"  Skipped text {path.name}: {exc}")
        return []
    if not content:
        return []
    return [
        Document(
            page_content=content,
            metadata={
                "source": str(path.relative_to(ROOT_DIR)),
                "filename": path.name,
                "source_type": source_type,
                "doc_role": doc_role,
            },
        )
    ]


def _collect_documents() -> list[Document]:
    docs: list[Document] = []

    sources = [
        (DOCS_DIR / "ciin_books", "*.pdf", "textbook", "principles_only", _load_pdf_file),
        (DOCS_DIR / "naicom_docs", "*.pdf", "regulatory", "current_regulatory", _load_pdf_file),
        (DOCS_DIR / "nia_txt", "*.txt", "regulatory", "current_regulatory", _load_text_file),
        (DOCS_DIR / "market_md", "*.md", "market_md", "market_reference", _load_text_file),
    ]

    for folder, pattern, source_type, doc_role, loader in sources:
        if not folder.is_dir():
            continue
        loaded_count = 0
        for path in sorted(folder.glob(pattern)):
            if _should_skip(path):
                continue
            items = loader(path, source_type, doc_role)
            docs.extend(items)
            loaded_count += len(items)
        print(f"Loaded {loaded_count} doc/page entries from {folder.relative_to(ROOT_DIR)}")

    bodies_dir = DOCS_DIR / "bodies"
    if bodies_dir.is_dir():
        for body_folder in sorted(bodies_dir.iterdir()):
            if not body_folder.is_dir():
                continue
            body_name = body_folder.name
            body_count = 0
            for path in sorted(body_folder.rglob("*")):
                if not path.is_file() or _should_skip(path):
                    continue
                if path.suffix.lower() == ".pdf":
                    items = _load_pdf_file(path, f"body:{body_name}", "body_reference")
                elif path.suffix.lower() in (".md", ".txt"):
                    items = _load_text_file(path, f"body:{body_name}", "body_reference")
                else:
                    continue
                docs.extend(items)
                body_count += len(items)
            print(f"Loaded {body_count} doc/page entries from bodies/{body_name}")

    return docs


def build_vector_database() -> None:
    """Split, embed, and atomically replace chroma_db without duplicating chunks."""
    all_docs = _collect_documents()
    print(f"\nTotal raw doc/page entries: {len(all_docs)}")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(all_docs)
    chunks = [c for c in chunks if c.page_content.strip()]
    for chunk in chunks:
        fname = chunk.metadata.get("filename", "")
        stype = chunk.metadata.get("source_type", "")
        if fname and not chunk.page_content.startswith("[Source:"):
            chunk.page_content = f"[Source: {fname} | {stype}]\n{chunk.page_content}"

    print(f"{len(chunks)} valid chunks after splitting")
    if not chunks:
        print("ERROR: No valid chunks found. Check insurance_docs/ contents.")
        return

    if CHROMA_TMP_DIR.exists():
        shutil.rmtree(CHROMA_TMP_DIR)

    print("\nBuilding embeddings into staging index...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory=str(CHROMA_TMP_DIR),
    )

    if CHROMA_BACKUP_DIR.exists():
        shutil.rmtree(CHROMA_BACKUP_DIR)
    if CHROMA_DIR.exists():
        CHROMA_DIR.rename(CHROMA_BACKUP_DIR)
    CHROMA_TMP_DIR.rename(CHROMA_DIR)

    print(f"\nDone. {len(chunks)} chunks stored cleanly in {CHROMA_DIR.name}/.")


if __name__ == "__main__":
    build_vector_database()
