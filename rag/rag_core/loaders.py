"""
Chapter 5 - Getting text out of files.

One function per format, plus `load_corpus()` which loads every file in data/raw.

The most interesting part is `extract_pdf()`, which implements the PAGE and BLOCK
ROUTING idea from the course:

    for each page:
        if the page has (almost) no text but has images   -> it is a scan: OCR the page
        else:
            tables      -> extract as Markdown tables (keeps rows and columns)
            text blocks -> take the digital text directly (fast, exact)
            big images  -> OCR only that image region (cheap: no OCR on text we already have)

OCR uses Tesseract (free, local). If Tesseract is not installed we print a warning and
skip OCR, so the rest of the pipeline still runs.

Many practitioners say extraction and cleaning are a large share of the work in a real RAG project, much like data cleaning in classic machine learning.
Garbage text means garbage chunks, garbage embeddings and garbage answers.
Extraction quality caps the quality of everything after it
And the failure is silent: a scanned PDF simply contributes nothing, and nobody notices until a user asks about it.
"""
from __future__ import annotations

import csv
import io
import json
import re
import shutil
import warnings
from html.parser import HTMLParser
from pathlib import Path

from .documents import Document, Page

# -----------------FILE CONTENT EXTRACTORS INTO TXT AND IMG------------------------------

# ----------------------------------------------------------------------------- OCR

_TESSERACT_WARNED = False


def tesseract_available() -> bool:
    return shutil.which("tesseract") is not None

# Tesseract was created at HP (1985–1994), open-sourced in 2005, developed by Google from 2006 to 2017, and is now maintained by the open-source community (version 5.x).
def _ocr_image_bytes(png_bytes: bytes, psm: int = 3, lang: str = "eng") -> str:
    """Run Tesseract on a PNG image. Returns '' if Tesseract is missing."""
    global _TESSERACT_WARNED
    if not tesseract_available():
        if not _TESSERACT_WARNED:
            warnings.warn(
                "Tesseract is not installed, so scanned pages are skipped. "
                "Install it (see README: 'Install Tesseract') to enable OCR.",
                stacklevel=2,
            )
            _TESSERACT_WARNED = True
        return ""
    import pytesseract
    from PIL import Image

    img = Image.open(io.BytesIO(png_bytes))
    return pytesseract.image_to_string(img, lang=lang, config=f"--psm {psm}")


def _ocr_page_region(page, rect=None, dpi: int = 200, psm: int = 3) -> str:
    import pymupdf

    pix = page.get_pixmap(dpi=dpi, clip=rect, colorspace=pymupdf.csGRAY)
    return _ocr_image_bytes(pix.tobytes("png"), psm=psm)


def _require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing data file: {path.resolve()}")


# ----------------------------------------------------------------------------- PDF

# Layout-Aware PDF Extraction
def _text_blocks_with_headings(page, skip_rects) -> list[tuple[float, str]]:
    """Read text blocks with their font sizes. A short block whose font is clearly bigger
    than the body text is a heading, so we mark it with Markdown '#'.

    This is a tiny example of LAYOUT-AWARE extraction: we use how the text looks
    (font size), not only what it says, to recover the document structure.
    """
    import statistics

    import pymupdf

    blocks = [b for b in page.get_text("dict")["blocks"] if b.get("type") == 0]
    sizes = [s["size"] for b in blocks for l in b["lines"] for s in l["spans"] if s["text"].strip()]
    if not sizes:
        return []
    body = statistics.median(sizes)
    out: list[tuple[float, str]] = []
    for b in blocks:
        rect = pymupdf.Rect(b["bbox"])
        if any(rect.intersects(r) for r in skip_rects):
            continue  # this text is already inside a Markdown table
        text = "\n".join("".join(s["text"] for s in l["spans"]) for l in b["lines"]).strip()
        if not text:
            continue
        biggest = max(s["size"] for l in b["lines"] for s in l["spans"])
        if biggest >= body * 1.15 and len(text) < 80 and "\n" not in text:
            # A short line in a clearly bigger font is a heading; we mark it with #
            level = "#" if biggest >= body * 1.45 else "##"
            text = f"{level} {text}"
        out.append((b["bbox"][1], text))
    return out

"""
PDF stores characters at x/y positions, not sentences. 
Reading order, columns and tables must be reconstructed
"""
def extract_pdf(path: Path, ocr: bool = True, min_chars: int = 50, min_image_share: float = 0.05,
                dpi: int = 200) -> list[Page]:
    """Extract a PDF page by page, routing each page (and each image block) to the right method.

    min_chars        A page with fewer characters than this AND an image is treated as scanned.
    min_image_share  Images smaller than this share of the page (logos, icons) are ignored.
    """
    _require_file(path)
    import pymupdf

    pages: list[Page] = []
    with pymupdf.open(path) as pdf:
        for number, page in enumerate(pdf, start=1):
            text = page.get_text("text")
            images = page.get_image_info()
            # page_area = page.rect.width * page.rect.height

            # ---- Route 1: a scanned page -> OCR the whole page
            if len(text.strip()) < min_chars and images:
                ocr_text = _ocr_page_region(page, dpi=dpi) if ocr else ""
                pages.append(Page(number, ocr_text.strip(), method="ocr"))
                continue

            # ---- Route 2: a digital page -> tables + text blocks (+ OCR only for big images)
            # PyMuPDF's find_tables() detects ruled tables
            tables = page.find_tables().tables
            table_rects = [pymupdf.Rect(t.bbox) for t in tables]

            parts: list[tuple[float, str]] = []  # (y position on page, text) so we keep reading order
            for t in tables:
                # Flattened tables lose which number belongs to which column; the LLM then guesses.
                # to_markdown() keeps rows and columns because LLMs read Markdown tables well.
                # convert tables to Markdown instead of plain text so that each value stays attached to its row and column header
                parts.append((t.bbox[1], t.to_markdown().strip()))

            # Layout-aware PDF extraction
            for y0, block_text in _text_blocks_with_headings(page, table_rects):
                parts.append((y0, block_text))

            method = "digital" if not tables else "digital+table"
            
            for img_info in images:
                img_rect = pymupdf.Rect(img_info["bbox"])
                # min_image_share = threshold measure of how big the image should be at least to be OCR scanned 
                if img_rect.width * img_rect.height < min_image_share * page.rect.width * page.rect.height:
                    continue  # skip logos and icons
                if ocr:
                    ocr_text = _ocr_page_region(page, rect=img_rect, dpi=dpi, psm=6).strip()
                    if ocr_text:
                        parts.append((img_rect.y0, ocr_text))
                        method = "mixed"

            parts.sort(key=lambda p: p[0])  # simple top-to-bottom order (fine for 1-column pages)
            pages.append(Page(number, "\n\n".join(t for _, t in parts if t), method=method))
    return pages


# ----------------------------------------------------------------------------- HTML


class _HTMLToMarkdown(HTMLParser):
    """Turn HTML into Markdown-ish text: keep headings, paragraphs, lists and tables;
    drop scripts, styles, navigation and footers (boilerplate that pollutes chunks)."""

    SKIP = {"script", "style", "nav", "footer", "noscript", "svg", "form", "button", "head"}
    BLOCK = {"p", "div", "section", "article", "main", "header", "br", "ul", "ol"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.lines: list[str] = []
        self.buf: list[str] = []
        self.skip_depth = 0
        self.prefix = ""
        self.table: list[list[str]] | None = None
        self.row: list[str] | None = None
        self.cell: list[str] | None = None

    def _flush(self) -> None:
        text = " ".join("".join(self.buf).split())
        if text:
            self.lines.append(self.prefix + text)
        self.buf, self.prefix = [], ""

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip_depth += 1
            return
        if self.skip_depth:
            return
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self._flush()
            self.prefix = "#" * int(tag[1]) + " "
        elif tag == "li":
            self._flush()
            self.prefix = "- "
        elif tag == "table":
            self._flush()
            self.table = []
        elif tag == "tr" and self.table is not None:
            self.row = []
        elif tag in {"td", "th"} and self.row is not None:
            self.cell = []
        elif tag in self.BLOCK:
            self._flush()

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self.skip_depth = max(0, self.skip_depth - 1)
            return
        if self.skip_depth:
            return
        if tag in {"td", "th"} and self.cell is not None and self.row is not None:
            self.row.append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif tag == "tr" and self.row is not None and self.table is not None:
            if self.row:
                self.table.append(self.row)
            self.row = None
        elif tag == "table" and self.table is not None:
            self.lines.append(_rows_to_markdown(self.table))
            self.table = None
        elif tag in {"h1", "h2", "h3", "h4", "h5", "h6", "li", "p"} or tag in self.BLOCK:
            self._flush()

    def handle_data(self, data):
        if self.skip_depth:
            return
        if self.cell is not None:
            self.cell.append(data)
        elif self.table is None:
            self.buf.append(data)

    def markdown(self) -> str:
        self._flush()
        return "\n\n".join(self.lines)


def _rows_to_markdown(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    out = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out)


def extract_html(path: Path) -> list[Page]:
    _require_file(path)
    parser = _HTMLToMarkdown()
    parser.feed(path.read_text(encoding="utf-8"))
    return [Page(1, parser.markdown(), method="text")]


# ----------------------------------------------------------------------------- CSV


def extract_csv(path: Path, title: str | None = None) -> list[Page]:
    """Turn each table row into a small, self-describing section.

    A bare row like "NM-PHN-4821,Nimbu Volt 5G,...,18999,12,7" means nothing to an
    embedding model. Writing every value next to its column name ("price_inr: 18999")
    makes each row searchable on its own, and one row becomes one chunk.
    """
    _require_file(path)
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    lines = [f"# {title or path.stem.replace('_', ' ').title()}",
             "Each section below is one row of the table, written out as text."]
    for row in rows:
        values = list(row.values())
        heading = " - ".join(v for v in values[:2] if v)
        lines.append(f"## {heading}")
        lines.extend(f"- {k}: {v}" for k, v in row.items())
    return [Page(1, "\n\n".join(lines[:2]) + "\n\n" + "\n".join(lines[2:]), method="table")]


# ----------------------------------------------------------------------------- dispatcher

# File Extractor Dispatcher extracts document by auto-detecing doc extension type and dispatching to the appropriate extractor function
def extract_file(path: Path, ocr: bool = True, title: str | None = None) -> list[Page]:
    _require_file(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return extract_pdf(path, ocr=ocr)
    if suffix in {".html", ".htm"}:
        return extract_html(path)
    if suffix == ".csv":
        return extract_csv(path, title=title)
    if suffix in {".md", ".txt"}:
        return [Page(1, path.read_text(encoding="utf-8"), method="text")]
    raise ValueError(f"Unsupported file type: {path.name}")


# ---------------------------DOCUMENT LOADERS----------------------------------------- 

# Metadata powers post-retrieval filters, permissions, citations and updates
# Store with every chunk: 
#   a)document id, 
#   b) title, 
#   c) section path, 
#   d) page, 
#   e) chunk index, 
#   f) version, 
#   g) effective date, 
#   h) status (active/archived), 
#   i) department, 
#   j) access groups, 
#   k) language, 
#   l) trust level, 
#   m) sometimes the embedding model
# Below Method Expects metadata to be stored in _metadata.json for all files stored within the unstructured data directory > raw subfolder
# load metadata from the _metadata.json file and return json file as dict
def _load_metadata(data_dir: Path) -> dict:
    meta_path = data_dir / "_metadata.json"
    if not meta_path.exists():
        return {}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.pop("_about", None)
    return meta

# Load a single document from doc file path into a Document object, optionally cleaning it and adding metadata
def load_document(path: Path, metadata: dict | None = None, ocr: bool = True, clean: bool = True) -> Document:
    """Extract (and by default clean) one file into a Document."""
    from .cleaning import clean_pages

    metadata = dict(metadata or {})

    # if title doesnot exist, set it based on the file stem with underscores replaced by spaces and title-cased
    metadata.setdefault("title", path.stem.replace("_", " ").title())

    # overwrite other metadata value while loading file
    metadata["source_file"] = path.name
    pages = extract_file(path, ocr=ocr, title=metadata.get("title"))
    if clean:
        pages, report = clean_pages(pages)
        metadata["cleaning_report"] = report
    metadata["extraction_methods"] = sorted({p.method for p in pages})
    metadata["num_pages"] = len(pages)
    text = "\n\n".join(p.text for p in pages if p.text)
    # doc id resembles the name of doc file (including extension)
    return Document(doc_id=path.name, text=text, metadata=metadata, pages=pages)


# Load all documents in the raw data directory into a list of Document objects, using caching to speed up repeated loads
# And writing the extracted documents to the cache for future use
def load_corpus(data_dir: Path | None = None, cache_dir: Path | None = None, ocr: bool = True,
                clean: bool = True, use_cache: bool = True, verbose: bool = False) -> list[Document]:
    """Load every document in data/raw (with metadata from _metadata.json).

    Extraction (especially OCR) is the slowest step, so results are cached as JSON in
    data/processed/. The cache is reused only if the source file has not changed.
    This is the same idea as production: extract once, index many times.
    """
    from config import get_settings

    s = get_settings()
    data_dir = data_dir or s.data_dir
    cache_dir = cache_dir or s.processed_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    all_meta = _load_metadata(data_dir)
    docs: list[Document] = []
    # for each file in the data directory, attempt to load it with caching
    for path in sorted(data_dir.iterdir()):
        # skip all directories and hidden files i.e., files starting with _ or .
        if path.name.startswith(("_", ".")) or path.is_dir():
            continue

        # A. If exists in cache
        # If does not exist in cache
        # generate a unique stamp/version for caching based on file last modification time, size, OCR, and cleaning options
        # and store it in the cache file to verify later if the file has changed
        # whenever new document version is uploaded even with same name, size and latest modified timestamp is bound to change
        stamp = f"{path.stat().st_mtime_ns}-{path.stat().st_size}-ocr{int(ocr)}-clean{int(clean)}"
        cache_file = cache_dir / f"{path.name}.json"
        # if the cached file with same name exists, check if its latest modification stamp/version matches the current one
        if use_cache and cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8")) # cache is loaded json obj of cache file
            # if the cached stamp matches the current stamp to infer that the file is exact same version (i.e, with same content) as last time
            if cached.get("stamp") == stamp:
                # then simply load the document from cache instead of re-extracting
                # pages = [Page(**p) for p in cached["pages"]]
                docs.append(Document(cached["doc_id"], cached["text"], cached["metadata"], [Page(**p) for p in cached["pages"]]))
                continue

        # B. If does not exist in cache
        # if cache is not used or cache is invalid, proceed to extract and cache the document by treating it as a fresh new one
        if verbose:
            print(f"  extracting {path.name} ...")

        # Load the document obj from file path
        doc = load_document(path, metadata=all_meta.get(path.name), ocr=ocr, clean=clean)
        # write the extracted document object to the cache for future lookup
        cache_file.write_text(json.dumps(
                                            {
                                                "stamp": stamp, # needed for unique versioning of future cache lookup
                                                "doc_id": doc.doc_id, # doc id resembles the name of doc file (including extension)
                                                "text": doc.text,
                                                "metadata": doc.metadata,
                                                "pages": [p.dict() for p in doc.pages] # [p.__dict__ for p in doc.pages]
                                            }, 
                                            ensure_ascii=False, indent=1
                                        ), 
                                encoding="utf-8"
                            )
        docs.append(doc)
        
    return docs


# ---------------------------DOCUMENT LOADERS----------------------------------------- 

def strip_markdown(text: str) -> str:
    """Remove Markdown symbols for display (not used for indexing)."""
    text = re.sub(r"^#+\s*", "", text, flags=re.M)
    return text.replace("**", "")
