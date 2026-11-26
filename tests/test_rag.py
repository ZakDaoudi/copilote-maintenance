import hashlib
import os
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from copilote.rag.chunking import MAX_CHARS, chunk_document, iter_documents, load_document
from copilote.rag.embeddings import EMBEDDING_DIM

CORPUS = Path(__file__).resolve().parents[1] / "docs" / "corpus"


class FakeEmbedder:
    """Sac de mots haché, déterministe : aucun appel réseau, mêmes mots => vecteurs proches."""

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += len(texts)
        out = []
        for text in texts:
            v = np.zeros(EMBEDDING_DIM, dtype=np.float32)
            for word in re.findall(r"\w+", text.lower()):
                v[int(hashlib.md5(word.encode()).hexdigest(), 16) % EMBEDDING_DIM] += 1  # noqa: S324
            out.append((v / (np.linalg.norm(v) or 1.0)).tolist())
        return out


def test_markdown_frontmatter_and_sections():
    doc = load_document(CORPUS / "manuel_fictif/01_capteurs_et_symptomes.md", CORPUS)
    assert doc.fictional
    assert doc.title.startswith("Manuel de maintenance TF-100")
    chunks = chunk_document(doc)
    t50 = [c for c in chunks if "T50" in c.section]
    assert t50 and "1402,7" in t50[0].content
    assert all(len(c.content) <= MAX_CHARS for c in chunks)
    assert len({c.content_hash for c in chunks}) == len(chunks)


def test_nasa_readme_is_not_fictional():
    docs = {d.source: d for d in iter_documents(CORPUS)}
    assert not docs["nasa/cmapss_readme.txt"].fictional
    assert docs["manuel_fictif/03_procedures_intervention.md"].fictional


# --- Tests sur une vraie base PostgreSQL + pgvector (service de la CI) -------------------

DB_URL = os.getenv("TEST_DATABASE_URL")
needs_db = pytest.mark.skipif(not DB_URL, reason="TEST_DATABASE_URL non défini")


@pytest.fixture
def conn():
    from copilote.rag.store import connect, ensure_schema

    with connect(DB_URL) as c:
        c.execute("DROP TABLE IF EXISTS doc_chunks")
        ensure_schema(c)
        yield c


@needs_db
def test_ingest_is_incremental(conn, tmp_path):
    from copilote.rag.ingest import ingest

    corpus = tmp_path / "corpus"
    shutil.copytree(CORPUS, corpus)
    embedder = FakeEmbedder()
    first = ingest(conn, corpus, embedder)
    assert first.embedded == first.chunks > 0

    second = ingest(conn, corpus, embedder)
    assert second.embedded == 0 and second.deleted == 0  # rien à refaire

    (corpus / "nasa/cmapss_readme.txt").unlink()
    third = ingest(conn, corpus, embedder)
    assert third.deleted > 0  # document retiré => passages supprimés


@needs_db
def test_hybrid_search_finds_sensor_section(conn):
    from copilote.rag.ingest import ingest
    from copilote.rag.store import search

    embedder = FakeEmbedder()
    ingest(conn, CORPUS, embedder)
    # Le faux embedder est un simple sac de mots : requête précise (codes capteur), top 5.
    query = "T50 capteur s4 température sortie turbine basse pression"
    hits = search(conn, query, embedder.embed([query])[0], k=5)
    assert hits
    assert any("T50" in h.section for h in hits)
    assert hits[0].score >= hits[-1].score
