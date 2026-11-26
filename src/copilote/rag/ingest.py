"""Indexation incrémentale du corpus documentaire dans pgvector.

Usage :
    python -m copilote.rag.ingest docs/corpus

Idempotent : seuls les passages nouveaux ou modifiés sont envoyés au modèle d'embeddings
(identifiés par leur empreinte SHA-256) ; les passages et documents disparus sont supprimés.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import psycopg

from copilote.rag.chunking import chunk_document, iter_documents
from copilote.rag.embeddings import Embedder
from copilote.rag.store import delete_missing_sources, delete_stale, existing_hashes, insert_chunks


@dataclass
class IngestReport:
    documents: int = 0
    chunks: int = 0
    embedded: int = 0
    deleted: int = 0


def ingest(conn: psycopg.Connection, root: Path, embedder: Embedder) -> IngestReport:
    report = IngestReport()
    sources: set[str] = set()
    for doc in iter_documents(root):
        chunks = chunk_document(doc)
        sources.add(doc.source)
        report.documents += 1
        report.chunks += len(chunks)
        known = existing_hashes(conn, doc.source)
        new = [c for c in chunks if c.content_hash not in known]
        if new:
            insert_chunks(conn, new, embedder.embed([f"{c.section}\n{c.content}" for c in new]))
            report.embedded += len(new)
        report.deleted += delete_stale(conn, doc.source, {c.content_hash for c in chunks})
    report.deleted += delete_missing_sources(conn, sources)
    return report


def main() -> None:
    from copilote.config import get_settings
    from copilote.rag.embeddings import AzureEmbedder
    from copilote.rag.store import connect, ensure_schema

    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="dossier du corpus (md, txt, pdf)")
    args = parser.parse_args()

    settings = get_settings()
    with connect(settings.database_url) as conn:
        ensure_schema(conn)
        r = ingest(conn, args.root, AzureEmbedder(settings))
    print(
        f"{r.documents} documents, {r.chunks} passages, {r.embedded} nouveaux embeddings, "
        f"{r.deleted} passages supprimés"
    )


if __name__ == "__main__":
    main()
