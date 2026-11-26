"""Stockage des passages dans PostgreSQL + pgvector, et recherche hybride.

Recherche hybride = similarité vectorielle (sens) + recherche plein texte (mots exacts, utile
pour les codes capteurs « s11 », « T50 », « PRO-03 »), fusionnées par Reciprocal Rank Fusion.
"""

import re
from dataclasses import dataclass

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from copilote.rag.chunking import Chunk
from copilote.rag.embeddings import EMBEDDING_DIM

SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS doc_chunks (
    id BIGSERIAL PRIMARY KEY,
    source TEXT NOT NULL,
    title TEXT NOT NULL,
    section TEXT NOT NULL,
    content TEXT NOT NULL,
    fictional BOOLEAN NOT NULL DEFAULT FALSE,
    position INT NOT NULL DEFAULT 0,
    content_hash TEXT NOT NULL UNIQUE,
    embedding vector({EMBEDDING_DIM}) NOT NULL,
    tsv tsvector GENERATED ALWAYS AS (
        to_tsvector('simple', title || ' ' || section || ' ' || content)
    ) STORED,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS doc_chunks_embedding_idx
    ON doc_chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS doc_chunks_tsv_idx ON doc_chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS doc_chunks_source_idx ON doc_chunks (source);
"""

RRF_K = 60  # constante standard de la Reciprocal Rank Fusion
CANDIDATES = 20


@dataclass
class SearchHit:
    source: str
    title: str
    section: str
    content: str
    fictional: bool
    score: float


def connect(database_url: str) -> psycopg.Connection:
    conn = psycopg.connect(database_url)
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn.commit()
    register_vector(conn)
    return conn


def ensure_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA)
    conn.commit()


def existing_hashes(conn: psycopg.Connection, source: str) -> set[str]:
    rows = conn.execute("SELECT content_hash FROM doc_chunks WHERE source = %s", (source,))
    return {r[0] for r in rows}


def insert_chunks(conn: psycopg.Connection, chunks: list[Chunk], vectors: list[list[float]]) -> int:
    with conn.cursor() as cur:
        cur.executemany(
            """INSERT INTO doc_chunks
               (source, title, section, content, fictional, position, content_hash, embedding)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
               ON CONFLICT (content_hash) DO NOTHING""",
            [
                (c.source, c.title, c.section, c.content, c.fictional, c.position,
                 c.content_hash, np.asarray(v, dtype=np.float32))
                for c, v in zip(chunks, vectors, strict=True)
            ],
        )  # fmt: skip
    conn.commit()
    return len(chunks)


def delete_stale(conn: psycopg.Connection, source: str, keep: set[str]) -> int:
    """Supprime les passages d'un document qui n'existent plus (document modifié)."""
    cur = conn.execute(
        "DELETE FROM doc_chunks WHERE source = %s AND NOT (content_hash = ANY(%s))",
        (source, list(keep)),
    )
    conn.commit()
    return cur.rowcount


def delete_missing_sources(conn: psycopg.Connection, sources: set[str]) -> int:
    """Supprime les documents retirés du corpus."""
    cur = conn.execute("DELETE FROM doc_chunks WHERE NOT (source = ANY(%s))", (list(sources),))
    conn.commit()
    return cur.rowcount


def _or_tsquery(text: str) -> str:
    """Requête plein texte en OU sur les mots de la question (au moins 2 caractères)."""
    words = {w.lower() for w in re.findall(r"\w+", text) if len(w) >= 2}
    return " | ".join(sorted(words))


def search(
    conn: psycopg.Connection, query: str, query_vector: list[float], k: int = 5
) -> list[SearchHit]:
    vec = np.asarray(query_vector, dtype=np.float32)
    tsquery = _or_tsquery(query) or "''"
    rows = conn.execute(
        f"""
        WITH v AS (
            SELECT id, ROW_NUMBER() OVER (ORDER BY embedding <=> %(vec)s) AS r
            FROM doc_chunks ORDER BY embedding <=> %(vec)s LIMIT {CANDIDATES}
        ),
        t AS (
            SELECT id, ROW_NUMBER() OVER (ORDER BY ts_rank_cd(tsv, q) DESC) AS r
            FROM doc_chunks, to_tsquery('simple', %(tsq)s) AS q
            WHERE tsv @@ q ORDER BY ts_rank_cd(tsv, q) DESC LIMIT {CANDIDATES}
        ),
        fused AS (
            SELECT COALESCE(v.id, t.id) AS id,
                   COALESCE(1.0 / ({RRF_K} + v.r), 0) + COALESCE(1.0 / ({RRF_K} + t.r), 0) AS score
            FROM v FULL OUTER JOIN t ON v.id = t.id
        )
        SELECT c.source, c.title, c.section, c.content, c.fictional, f.score
        FROM fused f JOIN doc_chunks c ON c.id = f.id
        ORDER BY f.score DESC LIMIT %(k)s
        """,  # noqa: S608 (constantes numériques internes uniquement)
        {"vec": vec, "tsq": tsquery, "k": k},
    ).fetchall()
    return [SearchHit(*row[:5], score=float(row[5])) for row in rows]
