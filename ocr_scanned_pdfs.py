"""Helper to detect and OCR scanned (0-text) PDFs inside insurance_docs/.

Requires either `ocrmypdf` + `tesseract` installed in WSL:
    sudo apt update && sudo apt install -y ocrmypdf tesseract-ocr

Usage:
    .venv/bin/python ocr_scanned_pdfs.py
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from pypdf import PdfReader

DOCS_ROOT = Path(__file__).resolve().parent / "insurance_docs"


def find_scanned_pdfs(root: Path = DOCS_ROOT) -> list[Path]:
    """Return PDFs under root whose sampled pages contain zero selectable text."""
    scanned: list[Path] = []
    for pdf_path in sorted(root.rglob("*.pdf")):
        if "_archived" in pdf_path.parts:
            continue
        try:
            reader = PdfReader(str(pdf_path))
            sample = reader.pages[: min(5, len(reader.pages))]
            text_pages = sum(1 for p in sample if (p.extract_text() or "").strip())
            if len(reader.pages) > 0 and text_pages == 0:
                scanned.append(pdf_path)
        except Exception as exc:
            print(f"Skipped unreadable PDF {pdf_path.name}: {exc}")
    return scanned


def ocr_pdf_inplace(pdf_path: Path) -> bool:
    """Run ocrmypdf on pdf_path and atomically replace it with a searchable PDF."""
    with tempfile.NamedTemporaryFile(suffix=".pdf", dir=pdf_path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        cmd = ["ocrmypdf", "--skip-text", "--optimize", "1", str(pdf_path), str(tmp_path)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"FAILED {pdf_path.name}: {res.stderr.strip()}")
            tmp_path.unlink(missing_ok=True)
            return False
        tmp_path.replace(pdf_path)
        print(f"OCR complete: {pdf_path.relative_to(DOCS_ROOT)}")
        return True
    except Exception as exc:
        print(f"ERROR {pdf_path.name}: {exc}")
        tmp_path.unlink(missing_ok=True)
        return False


def main() -> None:
    scanned = find_scanned_pdfs()
    if not scanned:
        print("No scanned (0-text) PDFs found.")
        return

    print(f"Found {len(scanned)} scanned PDF(s):")
    for p in scanned:
        print(f"  - {p.relative_to(DOCS_ROOT)}")

    if not shutil.which("ocrmypdf"):
        print(
            "\n`ocrmypdf` is not installed yet. Run:\n"
            "  sudo apt update && sudo apt install -y ocrmypdf tesseract-ocr\n"
            "Then re-run: .venv/bin/python ocr_scanned_pdfs.py"
        )
        return

    ok = sum(1 for p in scanned if ocr_pdf_inplace(p))
    print(f"\nDone. OCR succeeded on {ok}/{len(scanned)} file(s).")


if __name__ == "__main__":
    main()
