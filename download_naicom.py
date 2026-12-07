"""Spool public NAICOM PDFs and regulatory articles into insurance_docs/."""

from __future__ import annotations

import urllib3

from spool_utils import (
    NAICOM_PDF_DIR,
    create_session,
    spool_wordpress_site,
)

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

BASE_URL = "https://naicom.gov.ng"
ALLOWED_DOMAINS = ("naicom.gov.ng", "storage.naicom.website")

SCRAPE_PAGES = [
    f"{BASE_URL}/regulatory-instruments/",
    f"{BASE_URL}/guidelines/",
    f"{BASE_URL}/naicom-circulars/",
    f"{BASE_URL}/law/",
    f"{BASE_URL}/news/",
    f"{BASE_URL}/press-releases/",
    f"{BASE_URL}/operators/",
]

SITEMAP_KEYWORDS = (
    "circular", "guideline", "motor", "tariff", "claim",
    "news", "press", "niira", "sla", "law", "operator",
)

KNOWN_PDFS = [
    # Laws (Official Gazette NIIRA 2025 supersedes Insurance Act 2003 & pre-assent Bill)
    "https://naicom.gov.ng/wp-content/uploads/2026/04/NAICOM-Act-1997.pdf",
    "https://naicom.gov.ng/wp-content/uploads/2025/10/NIGERIA-INDUSTRY-INSURANCE_052600.pdf",
    "https://naicom.gov.ng/wp-content/uploads/2026/05/NAICOMs-Recapitalisation-Circular-NIIRA-2025.pdf",
    # Guidelines
    "https://naicom.gov.ng/wp-content/uploads/2026/05/Guidelines-for-the-Operation-of-Foreign-or-International-Health-Insurance-Reinsurance-Providers-FINAL-1.pdf",
    "https://naicom.gov.ng/wp-content/uploads/2026/04/Guidelines-on-Insurance-Policyholders-Protection-Fund.pdf",
    "https://naicom.gov.ng/wp-content/uploads/2026/01/Guidelines-on-Licensing-and-Renewal-for-Insurance-Institutions-in-Nigeria-FINAL.pdf",
    "https://naicom.gov.ng/wp-content/uploads/2025/08/Approved-Bancassurance-Guidelines-2017-1.pdf",
    "https://naicom.gov.ng/wp-content/uploads/2025/10/Approved-Regulatory-Sandbox-May-2023.docx.pdf",
    "https://naicom.gov.ng/wp-content/uploads/2025/08/National-Insurance-Commission-Corporate-Governance-Guidelines-For-Insurance-And-Reinsurance-Companies-In-Nigeria.pdf",
    "https://naicom.gov.ng/wp-content/uploads/2025/08/JANUARY-2024-REVISED-MARKET-CONDUCT-AND-BUSINESS-PRACTICE-GUIDELINES-FOR-INSURANCE-REINSURANCE-COMPANIES-JAN.-2024.pdf",
    "https://naicom.gov.ng/wp-content/uploads/2025/08/4_REVISED-PRUDENTIAL-GUIDELINES-FOR-INS-INSTIT-IN-NIG-OCT-2022.pdf",
    "https://naicom.gov.ng/wp-content/uploads/2025/07/Guidelines-for-Insurtech-Operations-in-Nigeria.pdf",
    "https://naicom.gov.ng/wp-content/uploads/2025/05/Guideline-for-Insurance-of-Government-Assets-2.pdf",
    "https://storage.naicom.website/naicom/files/no%20premiun%20no%20cover%20circular.pdf",
    "https://storage.naicom.website/naicom/files/GUIDELINES%20ON%20WEBB%20AGGRE%202022.pdf",
    "https://storage.naicom.website/naicom/files/MicroInsurance%20Guidelines%202018.pdf",
    "https://storage.naicom.website/naicom/files/Prudential%20Guidelines%20For%20tnsurers%20and%20Reinsurers%20In%20Nigeria.pdf",
    "https://storage.naicom.website/naicom/files/Takaful%20Guidelines%20Approved.pdf",
    # Circulars
    "https://naicom.gov.ng/wp-content/uploads/2026/05/Prohibition-of-Coinsurance-Arrangements-Between-Takaful-Companies-and-Conventional-Insurance-Companies-1.pdf",
    "https://naicom.gov.ng/wp-content/uploads/2026/05/cirs-2022-to-2025.pdf",
    "https://naicom.gov.ng/wp-content/uploads/2026/05/CIRCULAR-ON-ADVERT-JUNE-2025.pdf",
    "https://naicom.gov.ng/wp-content/uploads/2026/04/Circular-on-Underwriting-of-Annuity-Biz-%E2%80%93-2025Final.pdf",
    "https://naicom.gov.ng/wp-content/uploads/2026/05/NAICOM-SLA.pdf",
]


def spool_naicom() -> None:
    """Download NAICOM PDFs to insurance_docs/naicom_docs and articles to insurance_docs/market_md."""
    session = create_session()
    counts, md_saved = spool_wordpress_site(
        session=session,
        base_url=BASE_URL,
        prefix="naicom",
        allowed_domains=ALLOWED_DOMAINS,
        scrape_pages=SCRAPE_PAGES,
        known_pdfs=KNOWN_PDFS,
        sitemap_keywords=SITEMAP_KEYWORDS,
        pdf_dir=NAICOM_PDF_DIR,
        insecure_pdf_hosts=("storage.naicom.website",),
    )
    print(
        f"\nNAICOM done. PDFs -> {counts['saved']} saved, {counts['skip']} skipped, "
        f"{counts['failed']} failed. Markdown articles saved -> {md_saved}."
    )


if __name__ == "__main__":
    spool_naicom()
