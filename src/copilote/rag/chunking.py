"""Chargement des documents et découpage en passages (« chunks ») à indexer.

- Markdown : découpage par titres ; chaque passage garde le chemin de titres (section), ce qui
  permet de citer précisément la source. Les sections longues sont redécoupées par paragraphes.
- Texte brut et PDF : fenêtres glissantes avec chevauchement.
"""

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

MAX_CHARS = 1200
OVERLAP_CHARS = 200
SUPPORTED = {".md", ".txt", ".pdf"}

_FRONTMATTER = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


@dataclass
class Document:
    source: str  # chemin relatif, sert de référence de citation
    title: str
    text: str
    fictional: bool = False


@dataclass
class Chunk:
    source: str
    title: str
    section: str
    content: str
    fictional: bool = False
    position: int = 0
    content_hash: str = field(init=False)

    def __post_init__(self) -> None:
        key = f"{self.source}\n{self.section}\n{self.content}"
        self.content_hash = hashlib.sha256(key.encode("utf-8")).hexdigest()


def _clean_pdf_page(text: str) -> str:
    """Recolle les mots coupés en fin de ligne et les lignes d'un même paragraphe."""
    text = text.replace("�", "-")
    # Certaines polices encodent le trait d'union comme « 0 » : « model0based » -> « model-based »
    text = re.sub(r"(?<=[A-Za-z])0(?=[A-Za-z])", "-", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]*\n[ \t]*", " ", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def load_document(path: Path, root: Path) -> Document:
    source = path.relative_to(root).as_posix()
    if path.suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(path)
        text = "\n\n".join(_clean_pdf_page(page.extract_text() or "") for page in reader.pages)
        # Le titre interne des PDF est souvent inexploitable (« Microsoft Word - … ») :
        # on nomme les fichiers du corpus de façon explicite et on s'en sert comme titre.
        return Document(source, path.stem.replace("_", " "), text)

    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    meta: dict[str, str] = {}
    match = _FRONTMATTER.match(text)
    if match:
        for line in match.group(1).splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                meta[key.strip()] = value.strip()
        text = text[match.end() :]
    title = meta.get("titre") or next(
        (m.group(2) for line in text.splitlines() if (m := _HEADING.match(line))), path.stem
    )
    fictional = "FICTIF" in meta.get("statut", "").upper()
    return Document(source, title, text, fictional)


def _pack_paragraphs(text: str, max_chars: int) -> list[str]:
    """Regroupe des paragraphes entiers jusqu'à max_chars (un paragraphe trop long est coupé)."""
    parts: list[str] = []
    current = ""
    for para in (p.strip() for p in text.split("\n\n")):
        if not para:
            continue
        while len(para) > max_chars:
            parts.append(para[:max_chars])
            para = para[max_chars - OVERLAP_CHARS :]
        if current and len(current) + len(para) + 2 > max_chars:
            parts.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        parts.append(current)
    return parts


def split_markdown(doc: Document, max_chars: int = MAX_CHARS) -> list[Chunk]:
    chunks: list[Chunk] = []
    path: list[str] = []
    body: list[str] = []

    def flush() -> None:
        text = "\n".join(body).strip()
        if text:
            section = " > ".join(path) or doc.title
            for part in _pack_paragraphs(text, max_chars):
                chunks.append(
                    Chunk(doc.source, doc.title, section, part, doc.fictional, len(chunks))
                )
        body.clear()

    for line in doc.text.splitlines():
        heading = _HEADING.match(line)
        if heading:
            flush()
            level = len(heading.group(1))
            path[:] = path[: level - 1] + [heading.group(2)]
        else:
            body.append(line)
    flush()
    return chunks


def split_text(doc: Document, max_chars: int = MAX_CHARS) -> list[Chunk]:
    parts = _pack_paragraphs(doc.text, max_chars)
    return [
        Chunk(doc.source, doc.title, doc.title, p, doc.fictional, i) for i, p in enumerate(parts)
    ]


def chunk_document(doc: Document) -> list[Chunk]:
    return split_markdown(doc) if doc.source.endswith(".md") else split_text(doc)


def iter_documents(root: Path):
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED:
            yield load_document(path, root)
