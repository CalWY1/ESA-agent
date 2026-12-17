"""Download Ontario's *Your guide to the Employment Standards Act* and split it into chunks.

The crawler reads the guide's table of contents, downloads each chapter page and splits it by
section. Each chunk keeps its chapter, section and the chapter's real URL, so answers can cite
where they came from.

Usage:
    python -m esa_agent.ingest              # crawl ontario.ca -> data/chunks.jsonl
    python -m esa_agent.ingest --dir DIR    # chunk chapter pages you saved from a browser (*.html)
"""
import argparse
import glob
import json
import os
import re
import time
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

GUIDE_URL = "https://www.ontario.ca/document/your-guide-employment-standards-act-0"
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/131.0 Safari/537.36",
           "Accept-Language": "en-CA,en;q=0.9"}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw")
CHUNKS_PATH = os.path.join(ROOT, "data", "chunks.jsonl")

MAX_WORDS = 350
SLUG_STOPWORDS = {"of", "the", "and", "a", "an", "to", "for", "in", "on"}
HEADINGS = ["h1", "h2", "h3", "h4"]


def fetch(url):
    r = requests.get(url, timeout=60, headers=HEADERS)
    r.raise_for_status()
    return r.text


def chapter_links(index_html, base=GUIDE_URL):
    """Chapter pages are the links under the guide's own path, in table-of-contents order."""
    soup = BeautifulSoup(index_html, "html.parser")
    prefix = urlparse(base).path.rstrip("/") + "/"
    seen = []
    for a in soup.find_all("a", href=True):
        url = urljoin(base, a["href"]).split("#")[0].split("?")[0].rstrip("/")
        if urlparse(url).path.startswith(prefix) and url not in seen:
            seen.append(url)
    return seen


def crawl(base=GUIDE_URL, raw_dir=RAW_DIR, delay=0.5):
    """Download the index and every chapter page; keep raw copies so re-chunking needs no network."""
    os.makedirs(raw_dir, exist_ok=True)
    links = chapter_links(fetch(base), base)
    if not links:
        raise SystemExit("No chapter links found on %s. Save the pages manually and use --dir." % base)
    pages = []
    for i, url in enumerate(links, 1):
        html = fetch(url)
        name = url.rstrip("/").split("/")[-1] + ".html"
        with open(os.path.join(raw_dir, name), "w", encoding="utf-8") as f:
            f.write(html)
        pages.append((html, url))
        print("  [%d/%d] %s" % (i, len(links), url))
        time.sleep(delay)  # be polite to ontario.ca
    return pages


def chapter_url(chapter):
    """ontario.ca chapter pages drop small words: 'Termination of employment' -> /termination-employment."""
    words = re.findall(r"[a-z0-9]+", chapter.lower())
    slug = "-".join(w for w in words if w not in SLUG_STOPWORDS)
    return "%s/%s" % (GUIDE_URL, slug) if slug else GUIDE_URL


def clean(text):
    return re.sub(r"\s+", " ", text).strip()


def _blocks(root):
    """Yield ('h', level, text) for headings and ('t', None, text) for content, in document order."""
    for el in root.find_all(HEADINGS + ["p", "li", "table"]):
        if el.name in HEADINGS:
            yield "h", int(el.name[1]), clean(el.get_text(" "))
        elif el.name == "table":
            rows = [" | ".join(clean(c.get_text(" ")) for c in tr.find_all(["th", "td"])) for tr in el.find_all("tr")]
            yield "t", None, "\n".join(r for r in rows if r)
        elif not el.find_parent("table") and not (el.name == "p" and el.find_parent("li")):
            text = clean(el.get_text(" "))
            if text:
                yield "t", None, ("- " + text) if el.name == "li" else text


def _split(paragraphs, max_words=MAX_WORDS):
    """Group paragraphs into pieces of at most max_words (a single long paragraph stays whole)."""
    piece, count = [], 0
    for p in paragraphs:
        n = len(p.split())
        if piece and count + n > max_words:
            yield "\n".join(piece)
            piece, count = [], 0
        piece.append(p)
        count += n
    if piece:
        yield "\n".join(piece)


def chunk_html(html, chapter_level=None):
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "form"]):
        tag.decompose()
    root = soup.find("main") or soup.body or soup
    blocks = list(_blocks(root))

    levels = sorted({lvl for kind, lvl, _ in blocks if kind == "h"})
    if chapter_level is None:
        # the book title is the single top heading; chapters are the next level down
        top = levels[0] if levels else 1
        n_top = sum(1 for k, l, _ in blocks if k == "h" and l == top)
        chapter_level = levels[1] if n_top == 1 and len(levels) > 1 else top

    chunks, chapter, section, buf = [], "", "", []

    def flush():
        if chapter and buf:
            for i, text in enumerate(_split(buf)):
                chunks.append({
                    "id": "c%04d" % len(chunks),
                    "chapter": chapter,
                    "section": section or chapter,
                    "url": chapter_url(chapter),
                    "text": text,
                    "part": i,
                })
        buf.clear()

    for kind, level, text in blocks:
        if kind == "h":
            if level < chapter_level:
                continue
            flush()
            if level == chapter_level:
                chapter, section = text, ""
            else:
                section = text
        else:
            buf.append(text)
    flush()
    return chunks


def page_url(html, fallback=None):
    """The canonical URL a saved page declares about itself."""
    soup = BeautifulSoup(html, "html.parser")
    tag = soup.find("link", rel="canonical") or soup.find("meta", property="og:url")
    url = tag and (tag.get("href") or tag.get("content"))
    return url or fallback


def chunk_page(html, url=None):
    """One chapter page. The chapter is the h1, unless the h1 is the guide's own title
    (then the chapter is the first h2). Every other heading starts a new section."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "form", "aside"]):
        tag.decompose()
    root = soup.find("main") or soup.body or soup
    blocks = list(_blocks(root))
    url = page_url(html, url) or GUIDE_URL

    headings = [(lvl, text) for kind, lvl, text in blocks if kind == "h"]
    if not headings:
        return []
    chapter_heading = headings[0]
    if "employment standards act" in headings[0][1].lower():
        chapter_heading = next(((l, t) for l, t in headings[1:] if l == 2), headings[0])
    chapter = chapter_heading[1]

    chunks, section, buf, started = [], chapter, [], False

    def flush():
        for i, text in enumerate(_split(buf)):
            chunks.append({"id": "", "chapter": chapter, "section": section, "url": url, "text": text, "part": i})
        buf.clear()

    for kind, level, text in blocks:
        if kind == "h":
            if (level, text) == chapter_heading:
                started = True
                continue
            if not started or level == 1:
                continue
            flush()
            section = text
        elif started:
            buf.append(text)
    flush()
    return chunks


def renumber(chunks):
    for i, c in enumerate(chunks):
        c["id"] = "c%04d" % i
    return chunks


def write_jsonl(chunks, path=CHUNKS_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", help="chunk chapter pages saved from a browser (*.html) instead of crawling")
    ap.add_argument("--html", help="chunk one HTML file that contains the whole guide")
    ap.add_argument("--out", default=CHUNKS_PATH)
    args = ap.parse_args()

    if args.html:
        with open(args.html, encoding="utf-8") as f:
            chunks = chunk_html(f.read())
    else:
        if args.dir:
            pages = []
            for path in sorted(glob.glob(os.path.join(args.dir, "*.htm*"))):
                with open(path, encoding="utf-8") as f:
                    pages.append((f.read(), None))
        else:
            pages = crawl()
        chunks = []
        for html, url in pages:
            chunks.extend(chunk_page(html, url))
    chunks = renumber(chunks)
    write_jsonl(chunks, args.out)
    chapters = list(dict.fromkeys(c["chapter"] for c in chunks))
    print("%d chunks from %d chapters -> %s" % (len(chunks), len(chapters), args.out))
    for name in chapters[:50]:
        print("  -", name)


if __name__ == "__main__":
    main()
