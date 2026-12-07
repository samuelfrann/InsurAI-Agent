"""Read-only listing of the documents the agent's RAG tool is built from.

Mirrors the folders ingest.py loads into ChromaDB, so the Knowledge base page
shows exactly what the agent can search.
"""
from pathlib import Path

from fastapi import APIRouter, Depends

from backend.core.security import get_current_user

router = APIRouter()

DOCS_ROOT = Path(__file__).resolve().parents[2] / "insurance_docs"

COLLECTIONS = [
    {
        "id": "naicom_docs",
        "name": "NAICOM regulation",
        "kind": "Regulatory",
        "description": "NIIRA 2025, circulars, SLAs, and guidelines issued by the National Insurance Commission.",
    },
    {
        "id": "ciin_books",
        "name": "CIIN study texts",
        "kind": "Textbook",
        "description": "Chartered Insurance Institute of Nigeria texts on law, underwriting, claims and practice.",
    },
    {
        "id": "nia_txt",
        "name": "NIA reference",
        "kind": "Regulatory",
        "description": "Nigerian Insurers Association background and FAQs.",
    },
    {
        "id": "market_md",
        "name": "Market guides & scraped notices",
        "kind": "Market",
        "description": "Standard Nigerian motor wording and spooled regulatory/industry articles.",
    },
    {
        "id": "bodies/ecowas_brown_card",
        "name": "ECOWAS Brown Card",
        "kind": "Body",
        "description": "Nigeria National Bureau rules, protocols, and cross-border third-party motor cover.",
    },
    {
        "id": "bodies/niid",
        "name": "NIID / NIIP",
        "kind": "Body",
        "description": "Nigerian Insurance Industry Database verification guides and FAQs.",
    },
    {
        "id": "bodies/ncrib",
        "name": "NCRIB",
        "kind": "Body",
        "description": "Nigerian Council of Registered Insurance Brokers circulars and member references.",
    },
    {
        "id": "bodies/ilan",
        "name": "ILAN",
        "kind": "Body",
        "description": "Institute of Loss Adjusters of Nigeria guides and publications.",
    },
    {
        "id": "bodies/frsc",
        "name": "FRSC",
        "kind": "Body",
        "description": "Federal Road Safety Corps road crash, vehicle registration, and licensing guides.",
    },
]

ALLOWED = {".pdf", ".txt", ".md"}


def _title(stem: str) -> str:
    for junk in (".docx", ".doc"):
        if stem.lower().endswith(junk):
            stem = stem[: -len(junk)]
    return " ".join(stem.replace("_", " ").replace("-", " ").split())


@router.get("/knowledge/sources")
def list_sources(current_user: str = Depends(get_current_user)):
    out = []
    for col in COLLECTIONS:
        folder = DOCS_ROOT / col["id"]
        docs = []
        if folder.is_dir():
            for f in sorted(folder.rglob("*"), key=lambda p: p.name.lower()):
                if f.is_file() and f.suffix.lower() in ALLOWED and "_archived" not in f.parts:
                    docs.append({
                        "title": _title(f.stem),
                        "file": f.name,
                        "type": f.suffix.lower().lstrip("."),
                        "size_kb": round(f.stat().st_size / 1024),
                    })
        out.append({**col, "documents": docs})
    return out
