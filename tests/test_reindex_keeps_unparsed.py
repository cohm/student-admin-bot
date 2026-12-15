"""scripts/reindex.py deletes only what is gone from disk (#156).

A file that fails to parse, parses empty, or is left out by --limit used to
lose all its chunks, and the run still reported success. Runs the real reindex
against a temporary corpus and Chroma directory, with a stub embedder.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
from click.testing import CliRunner

from scripts import reindex
from student_bot.config import get_config
from student_bot.ingest import embed


def _vec(text: str) -> list[float]:
    h = hashlib.sha256(text.encode()).digest()
    v = np.frombuffer(h[:32], dtype=np.uint8).astype(np.float32) + 1.0
    return (v / np.linalg.norm(v)).tolist()


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    c = get_config().model_copy(deep=True)
    c.paths.docs_dir = tmp_path / "corpus"
    c.paths.chroma_dir = tmp_path / "chroma"
    c.paths.docs_dir.mkdir()
    monkeypatch.setattr(reindex, "get_config", lambda: c)
    monkeypatch.setattr(reindex, "token_count_fn", lambda cfg: lambda s: max(1, len(s) // 4))
    monkeypatch.setattr(
        embed, "encode_passages", lambda cfg, texts: np.array([_vec(t) for t in texts])
    )
    return c


def _doc(title: str, sections: int = 1) -> str:
    body = "".join(
        f"## Avsnitt {i}\n\n" + f"{title} regel {i} gäller för alla studenter. " * 40 + "\n\n"
        for i in range(sections)
    )
    return f"# {title}\n\n{body}"


def write(cfg, name: str, text: str) -> None:
    (cfg.paths.docs_dir / name).write_text(text, encoding="utf-8")


def run(*args: str):
    return CliRunner().invoke(reindex.main, list(args), catch_exceptions=False)


def index(cfg) -> dict[str, set[str]]:
    """rel_source → chunk ids currently in Chroma."""
    res = embed.get_chroma_collection(cfg).get(include=["metadatas"])
    out: dict[str, set[str]] = {}
    for cid, meta in zip(res["ids"], res["metadatas"]):
        out.setdefault(meta["rel_source"], set()).add(cid)
    return out


@pytest.fixture
def indexed(cfg):
    for name in ("a.md", "b.md", "c.md"):
        write(cfg, name, _doc(name))
    result = run()
    assert result.exit_code == 0, result.output
    before = index(cfg)
    assert set(before) == {"a.md", "b.md", "c.md"}
    return before


def test_a_file_that_fails_to_parse_keeps_its_chunks(cfg, indexed, monkeypatch):
    real = reindex.parse_file

    def flaky(path, *a, **kw):
        if path.name == "b.md":
            raise RuntimeError("parser broke")
        return real(path, *a, **kw)

    monkeypatch.setattr(reindex, "parse_file", flaky)
    result = run()
    assert result.exit_code == 0
    assert index(cfg) == indexed
    lines = result.output.splitlines()
    assert "parse_failed=1 kept_unparsed=1" in lines
    assert "kept old chunks b.md" in lines
    assert "parse fail b.md: parser broke" in lines


def test_a_broken_pdf_is_reported_and_nothing_else_is_touched(cfg, indexed):
    (cfg.paths.docs_dir / "rules.pdf").write_bytes(b"%PDF-1.7\n truncated")
    result = run()
    assert result.exit_code == 0
    assert index(cfg) == indexed
    assert any(line.startswith("parse fail rules.pdf: ") for line in result.output.splitlines())
    # New and broken: nothing of it was in the index, so nothing was kept.
    assert "parse_failed=1 kept_unparsed=0" in result.output


def test_limit_leaves_the_other_files_alone(cfg, indexed):
    result = run("--limit", "1")
    assert result.exit_code == 0
    assert index(cfg) == indexed
    # Left out on purpose, not unread: no warning.
    assert "parse_failed=0 kept_unparsed=0" in result.output


def test_a_file_gone_from_disk_loses_its_chunks(cfg, indexed):
    (cfg.paths.docs_dir / "c.md").unlink()
    assert run().exit_code == 0
    assert set(index(cfg)) == {"a.md", "b.md"}


def test_chunks_a_reread_file_no_longer_produces_are_dropped(cfg):
    write(cfg, "a.md", _doc("a.md", sections=6))
    assert run().exit_code == 0
    many = index(cfg)["a.md"]
    assert len(many) > 1

    write(cfg, "a.md", _doc("a.md", sections=1))
    assert run().exit_code == 0
    few = index(cfg)["a.md"]
    assert len(few) < len(many)


def test_an_always_empty_file_without_chunks_does_not_warn(cfg, indexed):
    write(cfg, "empty.md", "   \n")
    result = run()
    assert result.exit_code == 0
    assert "parsed empty" in result.output
    assert "parse_failed=0 kept_unparsed=0" in result.output


def test_an_empty_corpus_exits_without_touching_the_index(cfg, indexed):
    for p in cfg.paths.docs_dir.iterdir():
        p.unlink()
    result = run()
    assert result.exit_code == 1
    assert f"no corpus files under {cfg.paths.docs_dir}; nothing written" in (
        result.output.splitlines()
    )
    assert index(cfg) == indexed


def test_nothing_parsing_exits_without_touching_the_index(cfg, indexed, monkeypatch):
    def broken(*a, **kw):
        raise RuntimeError("parser broke")

    monkeypatch.setattr(reindex, "parse_file", broken)
    result = run()
    assert result.exit_code == 1
    assert "no file parsed" in result.output
    assert index(cfg) == indexed
