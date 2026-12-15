"""Walk the corpus, parse, chunk, embed, upsert. Idempotent via content hashes.

Deletes only what is gone: chunks of files no longer on disk, and chunk ids a
file read in this run no longer produces. A file that fails to parse, parses
empty, or is left out by --limit keeps its chunks (#156). The last line,
`parse_failed=F kept_unparsed=K`, is what scripts/maintain.sh turns into a
warning: F files raised while parsing, K files were not read but still have
(now possibly outdated) chunks in the index. A file that always parses empty
and has no chunks counts in neither, so it does not warn every week.

Exits 1 before writing anything when the corpus has no files or none parses.
"""

from __future__ import annotations

import sys
from collections import Counter

import click
from rich.console import Console
from rich.table import Table

from student_bot.config import get_config
from student_bot.ingest.chunk import chunk_document
from student_bot.ingest.embed import (
    delete_stale_chunks,
    get_chroma_collection,
    token_count_fn,
    upsert_chunks,
)
from student_bot.ingest.parse import iter_corpus, parse_file, rel_source_of


@click.command()
@click.option("--dry-run", is_flag=True, help="Parse and chunk but don't embed/write.")
@click.option("--limit", type=int, default=None, help="Process at most N files.")
def main(dry_run: bool, limit: int | None):
    cfg = get_config()
    # No wrapping: rich breaks lines at 80 columns when not on a terminal,
    # which split file paths in `parse fail` / `kept old chunks` lines across
    # two lines of the log maintain.sh points to (and broke a test in CI).
    console = Console(soft_wrap=True)
    docs_root = cfg.absolute(cfg.paths.docs_dir).resolve()
    if not docs_root.exists():
        console.print(f"[red]docs_dir does not exist: {docs_root}[/red]")
        sys.exit(1)

    all_files = iter_corpus(cfg)
    if not all_files:
        # An empty corpus would otherwise delete the whole index.
        console.print(f"[red]no corpus files under {docs_root}; nothing written[/red]")
        sys.exit(1)
    on_disk = {rel_source_of(p, docs_root) for p in all_files}
    files = all_files[:limit] if limit else all_files
    console.print(f"Found [bold]{len(files)}[/bold] candidate files under {docs_root}")

    if dry_run:
        # cheap approx; avoids loading the embedding model
        def count_tokens(s: str) -> int:
            return max(1, len(s) // 4)
    else:
        count_tokens = token_count_fn(cfg)

    docs = []
    # Files this run tried and could not read; they keep their old chunks.
    not_parsed: list[str] = []
    failed: list[str] = []
    for path in files:
        rel = rel_source_of(path, docs_root)
        try:
            d = parse_file(path, cfg, docs_root)
        except Exception as e:
            console.print(f"[red]parse fail[/red] {rel}: {e}")
            not_parsed.append(rel)
            failed.append(rel)
            continue
        if d is None:
            console.print(f"[yellow]parsed empty[/yellow] {rel}")
            not_parsed.append(rel)
            continue
        docs.append(d)

    if not docs:
        console.print("[red]no file parsed; nothing written[/red]")
        sys.exit(1)

    all_chunks = []
    per_file_counts: list[tuple[str, int, str, str]] = []
    for d in docs:
        chunks = chunk_document(d, cfg, count_tokens)
        all_chunks.extend(chunks)
        per_file_counts.append((d.rel_source, len(chunks), d.language, d.doc_type))

    type_counts = Counter(d.doc_type for d in docs)
    lang_counts = Counter(d.language for d in docs)

    table = Table(title="Ingest summary")
    table.add_column("metric")
    table.add_column("value")
    table.add_row("files parsed", str(len(docs)))
    table.add_row("files not parsed", str(len(not_parsed)))
    table.add_row("chunks total", str(len(all_chunks)))
    table.add_row("by type", str(dict(type_counts)))
    table.add_row("by language", str(dict(lang_counts)))
    console.print(table)

    if dry_run:
        sample = Table(title="Per-file chunk counts (first 20)")
        sample.add_column("rel_source")
        sample.add_column("chunks", justify="right")
        sample.add_column("lang")
        sample.add_column("type")
        for row in per_file_counts[:20]:
            sample.add_row(row[0], str(row[1]), row[2], row[3])
        console.print(sample)
        return

    written = upsert_chunks(cfg, all_chunks)
    deleted, kept = delete_stale_chunks(
        cfg,
        on_disk=on_disk,
        read={d.rel_source for d in docs},
        produced_ids={c.chunk_id for c in all_chunks},
    )
    coll = get_chroma_collection(cfg)
    kept_unparsed = sorted(kept & set(not_parsed))
    for rel in kept_unparsed:
        console.print(f"[yellow]kept old chunks[/yellow] {rel}")
    # maintain.sh greps both summary lines; keep their shape.
    console.print(
        f"[green]upserted={written}[/green] [yellow]deleted={deleted}[/yellow] "
        f"collection_size={coll.count()}"
    )
    console.print(f"parse_failed={len(failed)} kept_unparsed={len(kept_unparsed)}")


if __name__ == "__main__":
    main()
