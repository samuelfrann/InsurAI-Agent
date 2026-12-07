"""Shared utilities for spooling public Nigerian insurance documents into insurance_docs/."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse

import requests
from bs4 import BeautifulSoup, Tag

ROOT_DIR = Path(__file__).resolve().parent
DOCS_DIR = ROOT_DIR / "insurance_docs"
NAICOM_PDF_DIR = DOCS_DIR / "naicom_docs"
NIA_TXT_DIR = DOCS_DIR / "nia_txt"
MARKET_MD_DIR = DOCS_DIR / "market_md"
BODIES_DIR = DOCS_DIR / "bodies"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )
}


def create_session() -> requests.Session:
    """Create a requests session with standard browser headers."""
    session = requests.Session()
    session.headers.update(HEADERS)
    return session


def slugify(text: str, max_len: int = 90) -> str:
    """Convert a title or URL path into a safe filename stem."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    return (cleaned[:max_len].strip("-")) or "document"


def _table_to_md(table: Tag) -> str:
    rows = []
    for tr in table.find_all("tr"):
        cells = [
            " ".join(td.get_text(" ", strip=True).split()).replace("|", "\\|")
            for td in tr.find_all(["th", "td"])
        ]
        if any(cells):
            rows.append(cells)
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    norm = [r + [""] * (width - len(r)) for r in rows]
    lines = [
        "| " + " | ".join(norm[0]) + " |",
        "| " + " | ".join(["---"] * width) + " |",
    ]
    for row in norm[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def html_to_markdown(html: str) -> str:
    """Convert an HTML page or WordPress post body into clean Markdown."""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside", "form", "iframe"]):
        tag.decompose()

    root = soup.find("main") or soup.find("article") or soup.body or soup
    blocks: list[str] = []

    for el in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "table", "blockquote"], recursive=True):
        if el.name != "table" and el.find_parent("table") is not None:
            continue
        if el.name == "p" and el.find_parent(["li", "blockquote"]) is not None:
            continue

        if el.name in ("h1", "h2", "h3", "h4"):
            text = " ".join(el.get_text(" ", strip=True).split())
            if text:
                blocks.append(f"{'#' * int(el.name[1])} {text}")
        elif el.name == "li":
            text = " ".join(el.get_text(" ", strip=True).split())
            if text:
                blocks.append(f"- {text}")
        elif el.name == "blockquote":
            text = " ".join(el.get_text(" ", strip=True).split())
            if text:
                blocks.append(f"> {text}")
        elif el.name == "table":
            md_table = _table_to_md(el)
            if md_table:
                blocks.append(md_table)
        elif el.name == "p":
            text = " ".join(el.get_text(" ", strip=True).split())
            if text:
                blocks.append(text)

    if not blocks:
        raw = root.get_text(separator="\n", strip=True)
        return re.sub(r"\n{3,}", "\n\n", raw).strip()

    deduped: list[str] = []
    for block in blocks:
        if not deduped or deduped[-1] != block:
            deduped.append(block)
    return "\n\n".join(deduped).strip()


def extract_pdf_links(html: str, base_url: str, allowed_domains: tuple[str, ...]) -> set[str]:
    """Extract all PDF URLs from an HTML snippet that match allowed domains."""
    soup = BeautifulSoup(html, "lxml")
    pdfs: set[str] = set()
    for a in soup.find_all("a", href=True):
        href = urljoin(base_url, a["href"].strip()).split("#")[0]
        parsed = urlparse(href)
        if parsed.path.lower().endswith(".pdf") and any(d in parsed.netloc for d in allowed_domains):
            pdfs.add(href)
    return pdfs


def extract_page_links(
    html: str,
    base_url: str,
    allowed_domains: tuple[str, ...],
    keywords: tuple[str, ...] = (),
    limit: int = 25,
) -> list[str]:
    """Extract same-site HTML page links matching optional keywords."""
    soup = BeautifulSoup(html, "lxml")
    skip_exts = (".pdf", ".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg", ".zip", ".docx", ".xlsx")
    links: list[str] = []
    for a in soup.find_all("a", href=True):
        href = urljoin(base_url, a["href"].strip()).split("#")[0]
        parsed = urlparse(href)
        if parsed.scheme not in ("http", "https"):
            continue
        if not any(d in parsed.netloc for d in allowed_domains):
            continue
        if parsed.path.lower().endswith(skip_exts):
            continue
        if keywords and not any(k in href.lower() for k in keywords):
            continue
        if href not in links:
            links.append(href)
            if len(links) >= limit:
                break
    return links


def save_markdown(
    dest_dir: Path,
    prefix: str,
    title: str,
    source_url: str,
    body_md: str,
    published: str = "",
    min_chars: int = 450,
) -> bool:
    """Save a scraped document as Markdown if it contains substantive content."""
    body_clean = body_md.strip()
    if len(body_clean) < min_chars:
        return False

    lines = [ln.strip() for ln in body_clean.splitlines() if ln.strip()]
    if lines:
        short_bullets = sum(1 for ln in lines if ln.startswith("- ") and len(ln.split()) <= 5)
        if (short_bullets / len(lines)) > 0.65:
            return False

    dest_dir.mkdir(parents=True, exist_ok=True)
    slug = slugify(title or urlparse(source_url).path)
    out_path = dest_dir / f"{prefix}_{slug}.md"

    pub_str = published[:10] if published else "unknown"
    content = (
        f"# {title.strip() or slug}\n\n"
        f"- **Source:** {source_url}\n"
        f"- **Published:** {pub_str}\n"
        f"- **Scraped:** {date.today().isoformat()}\n\n"
        f"---\n\n"
        f"{body_clean}\n"
    )
    out_path.write_text(content, encoding="utf-8")
    return True


def fetch_wp_items(
    session: requests.Session,
    base_url: str,
    endpoints: tuple[str, ...] = ("posts", "pages"),
    max_pages: int = 10,
) -> list[dict]:
    """Fetch published items from a WordPress REST API if available."""
    items: list[dict] = []
    for endpoint in endpoints:
        for page in range(1, max_pages + 1):
            api_url = f"{base_url.rstrip('/')}/wp-json/wp/v2/{endpoint}"
            try:
                resp = session.get(
                    api_url,
                    params={"per_page": 50, "page": page, "_fields": "title,link,date,content"},
                    timeout=20,
                )
                if resp.status_code in (400, 404):
                    break
                resp.raise_for_status()
                batch = resp.json()
                if not isinstance(batch, list) or not batch:
                    break
                items.extend(batch)
                total_pages = int(resp.headers.get("X-WP-TotalPages", page))
                if page >= total_pages:
                    break
            except Exception as exc:
                print(f"  WP API {endpoint} page {page} skipped ({exc})")
                break
    return items


def discover_sitemap_urls(
    session: requests.Session,
    base_url: str,
    max_sitemaps: int = 12,
) -> list[str]:
    """Discover public URLs from standard WordPress XML sitemaps."""
    candidates = [
        f"{base_url.rstrip('/')}/sitemap_index.xml",
        f"{base_url.rstrip('/')}/wp-sitemap.xml",
        f"{base_url.rstrip('/')}/sitemap.xml",
    ]
    found_urls: list[str] = []
    visited: set[str] = set()
    queue = list(candidates)

    while queue and len(visited) < max_sitemaps:
        sm_url = queue.pop(0)
        if sm_url in visited:
            continue
        visited.add(sm_url)
        try:
            resp = session.get(sm_url, timeout=20)
            if resp.status_code != 200 or "<" not in resp.text:
                continue
            root = ET.fromstring(resp.content)
        except Exception:
            continue

        ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
        for loc in root.findall(".//sm:sitemap/sm:loc", ns):
            if loc.text:
                queue.append(loc.text.strip())
        for loc in root.findall(".//sm:url/sm:loc", ns):
            if loc.text:
                found_urls.append(loc.text.strip())
        if found_urls or queue:
            continue
        for loc in root.iter():
            if loc.tag.endswith("loc") and loc.text:
                txt = loc.text.strip()
                if txt.endswith(".xml"):
                    queue.append(txt)
                else:
                    found_urls.append(txt)

    return list(dict.fromkeys(found_urls))


def download_pdf(
    session: requests.Session,
    pdf_url: str,
    dest_dir: Path,
    verify_ssl: bool = True,
) -> str:
    """Download a PDF into dest_dir if missing and valid. Returns status: saved|skip|failed."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    filename = unquote(urlparse(pdf_url).path.split("/")[-1]) or "document.pdf"
    if not filename.lower().endswith(".pdf"):
        filename += ".pdf"
    out_path = dest_dir / filename

    if out_path.exists() and out_path.stat().st_size > 0:
        return "skip"

    try:
        resp = session.get(pdf_url, timeout=30, verify=verify_ssl)
        resp.raise_for_status()
        content_type = resp.headers.get("Content-Type", "").lower()
        if not (resp.content.startswith(b"%PDF-") or "application/pdf" in content_type):
            print(f"    skipped non-PDF response for {filename}")
            return "failed"
        out_path.write_bytes(resp.content)
        print(f"    saved {filename} ({len(resp.content) // 1024} KB)")
        return "saved"
    except Exception as exc:
        print(f"    FAILED {filename}: {exc}")
        return "failed"


def spool_wordpress_site(
    session: requests.Session,
    base_url: str,
    prefix: str,
    allowed_domains: tuple[str, ...],
    scrape_pages: list[str],
    known_pdfs: list[str],
    sitemap_keywords: tuple[str, ...],
    pdf_dir: Path = NAICOM_PDF_DIR,
    md_dir: Path = MARKET_MD_DIR,
    insecure_pdf_hosts: tuple[str, ...] = (),
) -> tuple[dict[str, int], int]:
    """Spool posts, pages, sitemap matches, and PDFs from a WordPress-backed site."""
    all_pdfs: set[str] = set(known_pdfs)
    md_saved = 0
    seen_urls: set[str] = set()

    print(f"Scanning {base_url} WordPress API...")
    for item in fetch_wp_items(session, base_url, endpoints=("posts", "pages"), max_pages=10):
        link = item.get("link", "")
        content_html = (item.get("content") or {}).get("rendered", "")
        title_html = (item.get("title") or {}).get("rendered", "")
        title = BeautifulSoup(title_html, "lxml").get_text(" ", strip=True)
        all_pdfs.update(extract_pdf_links(content_html, link or base_url, allowed_domains))
        if link and content_html:
            seen_urls.add(link)
            if save_markdown(md_dir, prefix, title, link, html_to_markdown(content_html), item.get("date", "")):
                md_saved += 1

    sitemap_urls = [
        u for u in discover_sitemap_urls(session, base_url)
        if any(k in u.lower() for k in sitemap_keywords)
    ]
    queue = list(dict.fromkeys(scrape_pages + sitemap_urls))
    idx = 0
    while idx < len(queue) and len(seen_urls) < 60:
        url = queue[idx]
        idx += 1
        if url in seen_urls:
            continue
        seen_urls.add(url)
        print(f"Scanning {url} ...")
        try:
            resp = session.get(url, timeout=20)
            if resp.status_code != 200 or "html" not in resp.headers.get("Content-Type", "text/html").lower():
                continue
            all_pdfs.update(extract_pdf_links(resp.text, url, allowed_domains))
            # Discover relevant subpages from seed pages for non-WordPress sites
            if url in scrape_pages:
                for sub in extract_page_links(resp.text, url, allowed_domains, keywords=sitemap_keywords, limit=15):
                    if sub not in seen_urls and sub not in queue:
                        queue.append(sub)
            soup = BeautifulSoup(resp.text, "lxml")
            title = soup.title.get_text(" ", strip=True) if soup.title else urlparse(url).path
            if save_markdown(md_dir, prefix, title, url, html_to_markdown(resp.text)):
                md_saved += 1
        except Exception as exc:
            print(f"  scan failed: {exc}")

    print(f"\nFound {len(all_pdfs)} PDFs for {prefix}. Downloading to {pdf_dir}...\n")
    counts = {"saved": 0, "skip": 0, "failed": 0}
    for pdf_url in sorted(all_pdfs):
        verify = not any(host in pdf_url for host in insecure_pdf_hosts)
        status = download_pdf(session, pdf_url, pdf_dir, verify_ssl=verify)
        counts[status] += 1

    return counts, md_saved
