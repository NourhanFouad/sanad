"""Openly licensed evaluation material: two Wikipedia articles (CC BY-SA 4.0).

The synthetic corpus is what the demo shows; this is independent material the
retrievers were not built around. Text is cached under data/wiki so a run does
not need the network, and the articles are chunked into pages so a citation
points at one chunk.
"""

import pathlib
import re

CHUNK_WORDS = 120

SOURCES = {
    "aswan": {
        "lang": "en",
        "title": "Aswan High Dam",
        "url": "https://en.wikipedia.org/wiki/Aswan_High_Dam",
        "path": "data/wiki/en-Aswan-High-Dam.txt",
    },
    "museum": {
        "lang": "ar",
        "title": "المتحف المصري",
        "url": "https://ar.wikipedia.org/wiki/المتحف_المصري",
        "path": "data/wiki/ar-المتحف-المصري.txt",
    },
}


def load_document(doc_id, root="."):
    source = SOURCES[doc_id]
    text = (pathlib.Path(root) / source["path"]).read_text()
    return source, text


def chunks(text, words=CHUNK_WORDS):
    """Split an article into page-sized pieces on sentence boundaries."""
    pieces = [piece.strip() for piece in re.split(r"(?<=[.!?])\s+", text.replace("\n", " ")) if piece.strip()]
    out, current, count = [], [], 0
    for piece in pieces:
        length = len(piece.split())
        if count + length > words and current:
            out.append(" ".join(current))
            current, count = [], 0
        current.append(piece)
        count += length
    if current:
        out.append(" ".join(current))
    return out


def build_pages(root="."):
    """(doc_id, page_no, text) for every chunk of every source."""
    pages = []
    for doc_id in SOURCES:
        _, text = load_document(doc_id, root)
        for number, chunk in enumerate(chunks(text), start=1):
            pages.append((doc_id, number, chunk))
    return pages


def find_page(pages, doc_id, needle):
    """The first page of a document whose text contains this answer string."""
    for page_doc, number, text in pages:
        if page_doc == doc_id and needle.lower() in text.lower():
            return number
    return None
