"""Spool public NIA PDFs, FAQs, and market articles into insurance_docs/."""

from __future__ import annotations

import urllib3
from bs4 import BeautifulSoup

from spool_utils import (
    NAICOM_PDF_DIR,
    NIA_TXT_DIR,
    create_session,
    spool_wordpress_site,
)

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

BASE_URL = "https://nigeriainsurers.org"
ALLOWED_DOMAINS = ("nigeriainsurers.org", "niid.org", "naicom.gov.ng")

# Skip legacy pre-2020 digests; discover current NIA publications dynamically via WP API / sitemap
KNOWN_PDFS: list[str] = []

NIA_TXT_PAGES = [
    ("https://nigeriainsurers.org/faqs/", "NIA_FAQs.txt"),
    ("https://nigeriainsurers.org/", "NIA_About.txt"),
]

NIA_HTML_PAGES = [
    f"{BASE_URL}/faqs/",
    f"{BASE_URL}/publications/",
    f"{BASE_URL}/motor-insurance/",
    f"{BASE_URL}/niid/",
    f"{BASE_URL}/about-us/",
    f"{BASE_URL}/member-companies/",
]

SITEMAP_KEYWORDS = (
    "faq", "motor", "niid", "claim", "digest", "publication", "member", "news",
)


def spool_nia() -> None:
    """Download NIA PDFs, txt references, and Markdown articles into insurance_docs/."""
    session = create_session()

    NIA_TXT_DIR.mkdir(parents=True, exist_ok=True)
    for url, filename in NIA_TXT_PAGES:
        out_path = NIA_TXT_DIR / filename
        if out_path.exists() and out_path.stat().st_size > 0:
            continue
        print(f"Scraping txt: {url}")
        try:
            resp = session.get(url, timeout=20)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "lxml")
            for tag in soup(["script", "style", "nav", "footer"]):
                tag.decompose()
            text = soup.get_text(separator="\n", strip=True)
            out_path.write_text(f"Source: {url}\n\n{text}", encoding="utf-8")
        except Exception as exc:
            print(f"  FAILED {filename}: {exc}")

    counts, md_saved = spool_wordpress_site(
        session=session,
        base_url=BASE_URL,
        prefix="nia",
        allowed_domains=ALLOWED_DOMAINS,
        scrape_pages=NIA_HTML_PAGES,
        known_pdfs=KNOWN_PDFS,
        sitemap_keywords=SITEMAP_KEYWORDS,
        pdf_dir=NAICOM_PDF_DIR,
    )
    print(
        f"\nNIA done. PDFs -> {counts['saved']} saved, {counts['skip']} skipped, "
        f"{counts['failed']} failed. Markdown articles saved -> {md_saved}."
    )


if __name__ == "__main__":
    spool_nia()
