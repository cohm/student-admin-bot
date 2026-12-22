"""Where the admission round of a programme answer came from (#165).

Since #161 a programme question without a round is answered for the newest
started cohort instead of being asked about, so it no longer counts as a
clarification. qa_log now records, per turn, the round used, its source —
"stated" (typed in this message), "picker" (the web year picker), "memory"
(typed earlier in the thread), "assumed" — whether the answer rests on that
round's study plan, and whether the turn is a reply that only states a round,
to an answer that assumed one.

The round and its source are logged whether or not the answer used the plan
(agreed on #189): an answer citing only the corpus is logged with
`admission_term_in_answer` 0, so the stats can leave it out and still show how
often a plan is fetched for nothing.

Inside the pipeline a picked year and a typed one look the same (the web layer
writes the picker into memory first), so memory keeps the origin.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest
from click.testing import CliRunner

import student_bot.bot.pipeline as pipeline
import student_bot.bot.web_retrieval as wr
from scripts import stats
from student_bot.bot.memory import ConversationMemory
from student_bot.bot.pipeline import answer, remember_turn, turn_priors
from student_bot.bot.retrieval import RetrievalResult, RetrievedChunk
from student_bot.bot.web_retrieval import WebFetchResult
from student_bot.config import get_config
from student_bot.logging_db import LogDB

_ROOT = "https://www.kth.se/student/kurser/program/CTFYS"
_Q = "Vilka kurser är obligatoriska i årskurs 3 på CTFYS?"


# --- the router tags what it used -------------------------------------------

_TERMS = ["20252", "20242", "20241", "20232"]
_PAGE = (Path(__file__).parent / "fixtures" / "program_CTFYS_20242_arskurs3.html").read_text(
    encoding="utf-8"
)


class _NoCache:
    def put(self, *_a, **_k):
        return None

    def get(self, *_a, **_k):
        return None


@pytest.fixture
def kth(monkeypatch):
    """Every KTH programme page is the CTFYS fixture; autumn 2026."""
    monkeypatch.setattr(wr.time, "localtime", lambda: time.strptime("2026-11-26", "%Y-%m-%d"))
    monkeypatch.setattr(wr, "_get_program_aliases", lambda _cfg: {"ctfys": "CTFYS"})
    monkeypatch.setattr(wr, "_fetch_html", lambda url, _cfg, **_kw: (url, _PAGE))
    monkeypatch.setattr(wr, "_normalized_programme_terms_from_store", lambda _s: list(_TERMS))
    monkeypatch.setattr(wr, "WebCache", lambda _cfg: _NoCache())
    cfg = get_config().model_copy(deep=True)
    cfg.dynamic_web.enabled = True
    cfg.dynamic_web.default_newest_term = True
    return cfg


@pytest.mark.parametrize(
    "question, priors, source",
    [
        ("Vad gäller i årskurs 3 på CTFYS?", {}, "assumed"),
        ("Vad gäller i årskurs 3 på CTFYS, VT2024?", {}, "stated"),
        ("Vad gäller i årskurs 3 på CTFYS?", {"admission_term_prior": "20241"}, "prior"),
        ("Vad gäller i årskurs 3 på CTFYS?", {"admission_year_prefix_prior": "2023"}, "prior"),
        # A round in the text wins over the prior.
        ("Vad gäller i årskurs 3 på CTFYS, VT2024?", {"admission_term_prior": "20232"}, "stated"),
    ],
)
def test_the_router_reports_where_the_round_came_from(kth, question, priors, source):
    r = wr.maybe_fetch_dynamic_web(kth, question, "sv", **priors)
    assert r is not None and r.chunks
    assert r.admission_term_source == source


def test_a_year_with_several_rounds_counts_as_assumed(kth):
    """The year was given, but which of its rounds was not."""
    r = wr.maybe_fetch_dynamic_web(kth, "Vad gäller i årskurs 3 på CTFYS, antagen 2024?", "sv")
    assert r.defaulted_admission_term == "20242"
    assert r.admission_term_source == "assumed"


# --- the pipeline tells the picker apart ------------------------------------


@pytest.fixture
def router(monkeypatch):
    """A study-plan answer for CTFYS 20242. Set `router.next` to the
    WebFetchResult fields the next call returns."""
    url = f"{_ROOT}/20242/arskurs3"
    chunk = RetrievedChunk(
        chunk_id=f"web:{url}",
        text="Obligatoriska kurser i årskurs 3.",
        rel_source=url,
        doc_title="CTFYS årskurs 3",
        doc_type="html",
        language="sv",
        section_path="",
        chunk_index=0,
        chroma_distance=0.0,
        rerank_score=3.5,
        source_url=url,
    )

    class _Router:
        next: dict = {}

        def __call__(self, _cfg, question, *_a, **_kw):
            return WebFetchResult(
                chunks=[chunk], source_urls=[url], resolved_program_code="CTFYS", **self.next
            )

    r = _Router()
    monkeypatch.setattr(pipeline, "maybe_fetch_dynamic_web", r)
    monkeypatch.setattr(wr, "_get_program_aliases", lambda _cfg: {"ctfys": "CTFYS"})
    monkeypatch.setattr(pipeline, "_jargon", lambda _cfg: None)
    monkeypatch.setattr(pipeline, "_rerank_web_chunks", lambda _cfg, _q, _l, cands: list(cands))
    monkeypatch.setattr(pipeline, "retrieve", lambda _cfg, q, **_kw: RetrievalResult(query=q))
    monkeypatch.setattr(pipeline, "_stream_answer", lambda *_a, **_kw: iter(["Svar."]))
    return r


_ASSUMED = dict(defaulted_admission_term="20242", admission_term_source="assumed")


def _turn(memory, question, **kw):
    result = answer(question, cfg=get_config(), **turn_priors(memory, "u", "t"), **kw)
    remember_turn(memory, "u", "t", question, result)
    return result


def _row(r):
    return (r.admission_term_used, r.admission_term_source, r.assumed_round_reply)


def test_a_round_typed_in_the_question_then_remembered(router):
    memory = ConversationMemory(get_config())
    router.next = dict(applied_admission_year_prefix="2023", admission_term_source="stated")
    assert _row(_turn(memory, "Vilka kurser har jag i årskurs 3 på CTFYS? Antagen HT2023")) == (
        "2023",
        "stated",
        False,
    )
    router.next = dict(applied_admission_year_prefix="2023", admission_term_source="prior")
    assert _row(_turn(memory, "Och i årskurs 2?")) == ("2023", "memory", False)


def test_an_assumed_round_and_a_typed_correction(router):
    memory = ConversationMemory(get_config())
    router.next = _ASSUMED
    assert _row(_turn(memory, _Q)) == ("20242", "assumed", False)

    router.next = dict(applied_admission_year_prefix="2023", admission_term_source="stated")
    assert _row(_turn(memory, "HT2023")) == ("2023", "stated", True)

    router.next = dict(applied_admission_year_prefix="2023", admission_term_source="prior")
    assert _row(_turn(memory, "Och i årskurs 2?")) == ("2023", "memory", False)


def test_an_assumed_round_corrected_with_the_year_picker(router):
    memory = ConversationMemory(get_config())
    router.next = _ASSUMED
    _turn(memory, _Q)

    # What the web layer does: the picker goes into memory, the pick is the reply.
    memory.apply_picker("u", "t", None, "2023")
    router.next = dict(applied_admission_year_prefix="2023", admission_term_source="stated")
    assert _row(_turn(memory, "2023", year_picker_reply=True)) == ("2023", "picker", True)
    assert memory.get_admission_source("u", "t") == "picker"

    # Later turns keep reading the picker's year from memory.
    router.next = dict(applied_admission_year_prefix="2023", admission_term_source="prior")
    assert _row(_turn(memory, "Och i årskurs 2?")) == ("2023", "picker", False)


def test_a_year_set_in_the_picker_before_asking(router):
    memory = ConversationMemory(get_config())
    memory.apply_picker("u", "t", "CTFYS", "2024")
    router.next = dict(applied_admission_year_prefix="2024", admission_term_source="prior")
    assert _row(_turn(memory, "Vilka kurser har jag i årskurs 3?")) == ("2024", "picker", False)


def test_typing_a_round_takes_over_from_the_picker(router):
    memory = ConversationMemory(get_config())
    memory.apply_picker("u", "t", "CTFYS", "2024")
    router.next = dict(applied_admission_year_prefix="2022", admission_term_source="stated")
    _turn(memory, "Vad gäller för antagna HT2022 i årskurs 3?")
    assert memory.get_admission_source("u", "t") == "stated"

    # The client moves the picker to the typed year; showing it changes nothing.
    memory.apply_picker("u", "t", "CTFYS", "2022")
    router.next = dict(applied_admission_year_prefix="2022", admission_term_source="prior")
    assert _row(_turn(memory, "Och i årskurs 2?")) == ("2022", "memory", False)


def test_an_assumed_round_the_answer_does_not_rest_on_is_still_recorded(router):
    """The fetched page is 20242: an assumed 20252 never reached the model. It
    is logged, as not in the answer, and the answer has no note about it."""
    router.next = dict(defaulted_admission_term="20252", admission_term_source="assumed")
    result = answer(_Q, cfg=get_config())
    assert _row(result) == ("20252", "assumed", False)
    assert result.admission_term_in_answer is False
    assert result.defaulted_admission_term is None


def test_an_assumed_round_the_answer_rests_on(router):
    router.next = _ASSUMED
    result = answer(_Q, cfg=get_config())
    assert _row(result) == ("20242", "assumed", False)
    assert result.admission_term_in_answer is True


def test_no_programme_no_round(router, monkeypatch):
    monkeypatch.setattr(pipeline, "maybe_fetch_dynamic_web", lambda *_a, **_kw: None)
    result = answer("När är omtentan i SF1625?", cfg=get_config())
    assert _row(result) == (None, None, False)
    assert result.admission_term_in_answer is None


# --- memory -------------------------------------------------------------------


def test_the_picker_marks_its_year_only_when_it_changes_it():
    memory = ConversationMemory(get_config())
    memory.set_admission_hints("u", "t", year_prefix="2023", source="stated")
    memory.apply_picker("u", "t", None, "2023")  # shows the held year
    assert memory.get_admission_source("u", "t") == "stated"
    memory.apply_picker("u", "t", None, "2021")
    assert memory.get_admission_source("u", "t") == "picker"
    memory.apply_picker("u", "t", None, "")  # emptied: no round held
    assert memory.get_admission_source("u", "t") is None


# --- storage and stats ----------------------------------------------------------


@pytest.fixture
def db(tmp_path):
    cfg = get_config().model_copy(deep=True)
    cfg.paths.logs_db = tmp_path / "logs.sqlite"
    cfg.user_id_hash_salt = "salt"
    return LogDB(cfg), cfg


TURN = dict(
    channel_id="c", bot_post_id=None, root_id=None, question="q", lang="sv",
    retrieved_chunk_ids=[], rerank_top1=0.0, rerank_meanK=0.0, distinct_sources=0,
    gate_pass=True, gate_reason="pass", answer="a", latency_ms=1,
)  # fmt: skip


def _log(db, channel_type, term, source, reply=False, in_answer=True):
    db.record_qa(
        user_id="u",
        channel_type=channel_type,
        admission_term=term,
        admission_term_source=source,
        assumed_round_reply=reply,
        admission_term_in_answer=in_answer if source else None,
        **TURN,
    )


def test_an_old_qa_log_gains_the_columns(tmp_path):
    path = tmp_path / "logs.sqlite"
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE qa_log (id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER NOT NULL, "
            "user_id_hash TEXT NOT NULL, channel_type TEXT NOT NULL, channel_id TEXT, "
            "bot_post_id TEXT, root_id TEXT, question TEXT NOT NULL, lang TEXT NOT NULL, "
            "retrieved_chunk_ids TEXT NOT NULL, rerank_top1 REAL NOT NULL, "
            "rerank_meanK REAL NOT NULL, distinct_sources INTEGER NOT NULL, "
            "gate_pass INTEGER NOT NULL, gate_reason TEXT NOT NULL, answer TEXT NOT NULL, "
            "latency_ms INTEGER NOT NULL, topic TEXT, topic_confidence REAL)"
        )
    cfg = get_config().model_copy(deep=True)
    cfg.paths.logs_db = path
    LogDB(cfg)
    with sqlite3.connect(path) as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(qa_log)")}
    assert {
        "admission_term",
        "admission_term_source",
        "assumed_round_reply",
        "admission_term_in_answer",
    } <= cols


def test_the_in_answer_flag_is_stored(db):
    log, cfg = db
    _log(log, "W", "20242", "assumed", in_answer=False)
    _log(log, "W", "2023", "stated")
    _log(log, "W", None, None)
    with sqlite3.connect(cfg.paths.logs_db) as conn:
        flags = [r[0] for r in conn.execute("SELECT admission_term_in_answer FROM qa_log")]
    assert flags == [0, 1, None]


def test_source_counts_replies_and_channel_filter(db):
    log, _cfg = db
    _log(log, "W", "20242", "assumed")
    _log(log, "W", "2023", "picker", reply=True)
    _log(log, "W", "2023", "picker")
    _log(log, "D", "20242", "assumed")
    _log(log, "D", "2023", "stated", reply=True)
    _log(log, "D", None, None)  # no programme: not counted
    # A plan fetched but not used: left out of the sources, counted apart.
    _log(log, "W", "20242", "assumed", in_answer=False)
    _log(log, "D", "2023", "memory", in_answer=False)

    s = log.admission_source_stats()
    assert s["by_source"] == {"stated": 1, "picker": 2, "memory": 0, "assumed": 2}
    assert (s["total"], s["assumed"], s["replies"], s["unused"]) == (5, 2, 2, 2)
    web = log.admission_source_stats(channel="web")
    assert web["by_source"]["picker"] == 2 and web["replies"] == 1 and web["unused"] == 1
    assert log.admission_source_stats(channel="mm")["by_source"]["picker"] == 0


def test_the_cli_and_stats_page_show_the_sources(db, monkeypatch):
    log, cfg = db
    _log(log, "W", "20242", "assumed")
    _log(log, "W", "2023", "stated", reply=True)
    _log(log, "W", "20242", "assumed", in_answer=False)
    monkeypatch.setattr(stats, "get_config", lambda: cfg)
    out = CliRunner().invoke(stats.main, [], catch_exceptions=False).output
    assert "Admission round" in out and "assumed" in out
    assert "replies stating the round after an assumed one: 1 of 1 assumed (100%)" in out
    assert "study plans fetched but not used: 1" in out

    from student_bot.web.app import _stats_page

    page = _stats_page(cfg, log).body.decode()
    assert 'data-i18n="stats.rounds"' in page
    assert 'data-assumed="1"' in page and 'data-replies="1"' in page
    assert 'data-unused="1"' in page


def test_only_unused_plans_still_show_the_line(db):
    log, cfg = db
    _log(log, "W", "20242", "assumed", in_answer=False)
    from student_bot.web.app import _stats_page

    page = _stats_page(cfg, log).body.decode()
    assert 'data-unused="1"' in page and 'data-assumed="0"' in page
