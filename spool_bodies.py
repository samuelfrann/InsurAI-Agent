"""Spool public documents from Nigerian insurance and motor-related bodies into insurance_docs/bodies/."""

from __future__ import annotations

import sys

import urllib3

from spool_utils import (
    BODIES_DIR,
    create_session,
    spool_wordpress_site,
)

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

BODIES = {
    "ecowas_brown_card": {
        "base_url": "https://browncardnigeria.org",
        "allowed_domains": ("browncardnigeria.org", "browncard.org"),
        "scrape_pages": [
            "https://browncardnigeria.org/",
            "https://browncardnigeria.org/about/",
            "https://browncardnigeria.org/claims/",
            "https://www.browncard.org/",
        ],
        "keywords": ("brown", "claim", "motor", "ecowas", "card", "faq", "guide", "about", "bureau"),
        "known_pdfs": [],
    },
    "niid": {
        "base_url": "https://www.askniid.org",
        "allowed_domains": ("askniid.org", "niip.ng", "nigeriainsurers.org"),
        "scrape_pages": [
            "https://www.askniid.org/",
            "https://www.niip.ng/",
        ],
        "keywords": ("niid", "niip", "verify", "verification", "motor", "marine", "faq", "about", "ussd"),
        "known_pdfs": [],
    },
    "ncrib": {
        "base_url": "https://ncrib.net",
        "allowed_domains": ("ncrib.net",),
        "scrape_pages": [
            "https://ncrib.net/",
            "https://ncrib.net/about-us/",
            "https://ncrib.net/publications/",
            "https://ncrib.net/guidelines/",
            "https://ncrib.net/code-of-conduct/",
        ],
        "keywords": ("broker", "code", "guideline", "publication", "circular", "act", "niira", "news", "member"),
        "known_pdfs": [],
    },
    "ilan": {
        "base_url": "https://ilan.com.ng",
        "allowed_domains": ("ilan.com.ng",),
        "scrape_pages": [
            "https://ilan.com.ng/",
            "https://ilan.com.ng/about/",
            "https://ilan.com.ng/publications/",
        ],
        "keywords": ("adjuster", "claim", "survey", "code", "publication", "guideline", "news", "about"),
        "known_pdfs": [],
    },
    "frsc": {
        "base_url": "https://frsc.gov.ng",
        "allowed_domains": ("frsc.gov.ng", "ndlverification.frsc.gov.ng", "nigeriadriverslicence.frsc.gov.ng"),
        "scrape_pages": [
            "https://frsc.gov.ng/",
            "https://frsc.gov.ng/driver-licence/",
            "https://frsc.gov.ng/vehicle-registration/",
            "https://frsc.gov.ng/road-crash/",
        ],
        "keywords": ("licence", "license", "crash", "accident", "vehicle", "plate", "road", "safety", "regulation", "faq"),
        "known_pdfs": [],
    },
}


def ensure_body_folders() -> None:
    """Create dedicated subfolders (and pdfs/ directories) for each body."""
    for name in BODIES:
        (BODIES_DIR / name / "pdfs").mkdir(parents=True, exist_ok=True)


def spool_all(selected: list[str] | None = None) -> None:
    """Spool Markdown pages and PDFs for all configured bodies (or selected names)."""
    ensure_body_folders()
    session = create_session()
    targets = selected or list(BODIES.keys())

    for name in targets:
        cfg = BODIES.get(name)
        if not cfg:
            print(f"Unknown body '{name}'. Available: {', '.join(BODIES)}")
            continue
        body_dir = BODIES_DIR / name
        pdf_dir = body_dir / "pdfs"
        print(f"\n=== Spooling {name} -> {body_dir} ===")
        counts, md_saved = spool_wordpress_site(
            session=session,
            base_url=cfg["base_url"],
            prefix=name,
            allowed_domains=cfg["allowed_domains"],
            scrape_pages=cfg["scrape_pages"],
            known_pdfs=cfg["known_pdfs"],
            sitemap_keywords=cfg["keywords"],
            pdf_dir=pdf_dir,
            md_dir=body_dir,
        )
        print(
            f"{name} done: PDFs -> {counts['saved']} saved, {counts['skip']} skipped, "
            f"{counts['failed']} failed | Markdown -> {md_saved} saved."
        )


if __name__ == "__main__":
    spool_all(sys.argv[1:] or None)
