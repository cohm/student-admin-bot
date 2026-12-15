"""Embedding + Chroma upsert.

The e5 family REQUIRES specific prefixes:
  passages:  "passage: <text>"
  queries:   "query: <text>"
Without them retrieval quality drops silently. Centralised here so callers
just pass plain text.
"""

from __future__ import annotations

from functools import lru_cache
import json
from typing import Iterable
from pathlib import Path

import chromadb
import numpy as np
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer

from student_bot.config import Config
from student_bot.ingest.chunk import Chunk


COLLECTION_NAME = "kth_kb"


@lru_cache(maxsize=1)
def _embedder(cfg_key: tuple) -> SentenceTransformer:
    model, device = cfg_key
    return SentenceTransformer(model, device=device)


def get_embedder(cfg: Config) -> SentenceTransformer:
    return _embedder((cfg.embedding.model, cfg.embedding.device))


def token_count_fn(cfg: Config):
    """Returns a fast token counter using the embedder's tokenizer."""
    tok = get_embedder(cfg).tokenizer

    def count(text: str) -> int:
        if not text:
            return 0
        return len(tok.encode(text, add_special_tokens=False))

    return count


def encode_passages(cfg: Config, texts: list[str]) -> np.ndarray:
    prefixed = [cfg.embedding.passage_prefix + t for t in texts]
    return get_embedder(cfg).encode(
        prefixed,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
        batch_size=16,
    )


def encode_query(cfg: Config, text: str) -> np.ndarray:
    return get_embedder(cfg).encode(
        cfg.embedding.query_prefix + text,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )


def get_chroma_collection(cfg: Config):
    persist_dir = cfg.absolute(cfg.paths.chroma_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(
        path=str(persist_dir),
        settings=ChromaSettings(
            anonymized_telemetry=False,
            chroma_product_telemetry_impl=("student_bot.ingest._chroma_telemetry.NoopTelemetry"),
            allow_reset=False,
        ),
    )
    # Cosine on normalised vectors == dot product == proper similarity.
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def existing_hashes(collection) -> dict[str, str]:
    """Return {chunk_id: content_hash} for what's already in Chroma."""
    out: dict[str, str] = {}
    res = collection.get(include=["metadatas"])
    for cid, meta in zip(res.get("ids", []), res.get("metadatas", [])):
        if meta and "content_hash" in meta:
            out[cid] = meta["content_hash"]
    return out


def _source_url_map(cfg: Config) -> dict[str, str]:
    path = cfg.absolute(Path(cfg.url_ingest.source_map_file))
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    out: dict[str, str] = {}
    if isinstance(raw, dict):
        for rel, meta in raw.items():
            if isinstance(meta, dict) and isinstance(meta.get("canonical_url"), str):
                out[str(rel)] = str(meta["canonical_url"])
            elif isinstance(meta, dict) and isinstance(meta.get("source_url"), str):
                out[str(rel)] = str(meta["source_url"])
    return out


def upsert_chunks(cfg: Config, chunks: Iterable[Chunk], batch_size: int = 64) -> int:
    """Embed and upsert. Skips chunks whose content_hash already matches."""
    collection = get_chroma_collection(cfg)
    seen = existing_hashes(collection)
    source_urls = _source_url_map(cfg)

    pending: list[Chunk] = []
    for c in chunks:
        if seen.get(c.chunk_id) == c.content_hash:
            continue
        pending.append(c)

    written = 0
    for i in range(0, len(pending), batch_size):
        batch = pending[i : i + batch_size]
        embeddings = encode_passages(cfg, [c.text for c in batch])
        collection.upsert(
            ids=[c.chunk_id for c in batch],
            embeddings=embeddings.tolist(),
            documents=[c.text for c in batch],
            metadatas=[
                {
                    "rel_source": c.rel_source,
                    "source_url": source_urls.get(c.rel_source, c.metadata.get("source_url", "")),
                    "doc_title": c.doc_title,
                    "doc_type": c.doc_type,
                    "language": c.language,
                    "section_path": " > ".join(c.section_path) if c.section_path else "",
                    "chunk_index": c.chunk_index,
                    "content_hash": c.content_hash,
                    "page_start": c.page_start if c.page_start is not None else 0,
                }
                for c in batch
            ],
        )
        written += len(batch)
    return written


def delete_stale_chunks(
    cfg: Config,
    *,
    on_disk: set[str],
    read: set[str],
    produced_ids: set[str],
) -> tuple[int, set[str]]:
    """Drop the chunks that no longer belong in the index, and only those.
    Returns (chunks deleted, files on disk not read this run that still
    have chunks in the index).

    - `on_disk`: rel_source of every corpus file present now, whether or not
      this run read it. A chunk whose file is gone from disk is deleted.
    - `read`: the files this run parsed and chunked. For these, a chunk whose
      id is no longer produced is deleted too, e.g. when a file's chunk count
      shrinks because the chunker started packing siblings together; without
      it, stale chunk indices from a previous reindex pile up.

    A file on disk that this run did not read (a parse failure, an empty
    parse, a file `--limit` left out) keeps the chunks it has (#156): the old
    content is a better answer source than none, and the run reports it.
    """
    collection = get_chroma_collection(cfg)
    res = collection.get(include=["metadatas"])
    to_delete: list[str] = []
    kept: set[str] = set()
    for cid, meta in zip(res.get("ids", []), res.get("metadatas", [])):
        if not meta:
            continue
        rs = meta.get("rel_source")
        if rs not in on_disk:
            to_delete.append(cid)
        elif rs not in read:
            kept.add(rs)
        elif cid not in produced_ids:
            to_delete.append(cid)
    if to_delete:
        collection.delete(ids=to_delete)
    return len(to_delete), kept


__all__ = [
    "COLLECTION_NAME",
    "encode_passages",
    "encode_query",
    "get_embedder",
    "token_count_fn",
    "get_chroma_collection",
    "upsert_chunks",
    "delete_stale_chunks",
]
