"""What the corpus contributes to the context when a web fetch also fired.

With a programme known the router fetches its study plan for any question that
names a study year, including general ones the corpus answers ("Hur söker jag
studieuppehåll under år 2?"). The fetch must add to the context the bot would
have answered from, not replace it, and an answer drawn from the corpus alone
is the one the bot gives without the fetch.
"""

from __future__ import annotations

import pytest

import student_bot.bot.pipeline as pipeline
import student_bot.bot.web_retrieval as wr
from student_bot.bot.citations import confidence_badge
from student_bot.bot.gate import evaluate as evaluate_gate
from student_bot.bot.memory import ConversationMemory
from student_bot.bot.pipeline import answer, remember_turn
from student_bot.bot.retrieval import RetrievalResult, RetrievedChunk
from student_bot.bot.web_retrieval import WebFetchResult
from student_bot.config import get_config

_TERM = "20252"
_PLAN_URL = f"https://www.kth.se/student/kurser/program/CTFYS/{_TERM}/arskurs2"


def _chunk(name: str, score: float, *, plan: bool = False, section: str = "") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"web:{_PLAN_URL}#{name}" if plan else name,
        text=f"Text {name}.",
        rel_source=f"{_PLAN_URL}#{name}" if plan else f"web_import/{name}.md",
        doc_title=name,
        doc_type="html" if plan else "md",
        language="sv",
        section_path=section,
        chunk_index=0,
        chroma_distance=0.0,
        rerank_score=score,
        source_url=_PLAN_URL if plan else "",
    )


@pytest.fixture
def run(monkeypatch):
    """Runs a question through `answer` with the given study-plan and corpus
    chunks (both already scored), the model's text `body`, and the admission
    `term` the router defaulted to."""

    def _run(
        plan: list[RetrievedChunk],
        corpus: list[RetrievedChunk],
        question: str | None = None,
        *,
        body: str = "Svar.",
        term: str | None = None,
        cfg=None,
        source_prior: str | None = None,
        **web,
    ):
        fetched = WebFetchResult(
            chunks=plan,
            source_urls=[_PLAN_URL],
            resolved_program_code="CTFYS",
            defaulted_admission_term=term,
            **web,
        )
        monkeypatch.setattr(pipeline, "maybe_fetch_dynamic_web", lambda *_a, **_kw: fetched)
        # The pipeline looks the code up to name the programme; not over the network.
        monkeypatch.setattr(wr, "_get_program_aliases", lambda _cfg: {"ctfys": "CTFYS"})
        monkeypatch.setattr(pipeline, "_jargon", lambda _cfg: None)
        monkeypatch.setattr(pipeline, "_rerank_web_chunks", lambda _c, _q, _l, cands: list(cands))
        monkeypatch.setattr(
            pipeline,
            "retrieve",
            lambda _cfg, q, **_kw: RetrievalResult(query=q, candidates=corpus, reranked=corpus),
        )
        monkeypatch.setattr(pipeline, "_stream_answer", lambda *_a, **_kw: iter([body]))
        return answer(
            question or _Q,
            cfg=cfg or get_config(),
            program_prior="CTFYS",
            admission_source_prior=source_prior,
        )

    return _run


def _context(result) -> list[str]:
    return [c.doc_title for c in result.retrieval.reranked]


def _passes(corpus: list[RetrievedChunk], cfg=None) -> bool:
    """Whether `corpus` passes the gate on its own."""
    return evaluate_gate(cfg or get_config(), RetrievalResult(query="", reranked=corpus)).passed


_Q = "Hur söker jag studieuppehåll under år 2?"
_PLAN = [_chunk("plan1", 0.7, plan=True), _chunk("plan2", -1.0, plan=True)]
# Passes the gate on its own; the best score has a lower badge than a fetch's 3.5.
_CORPUS = [_chunk("corpus-a", 2.2), _chunk("corpus-b", 1.0), _chunk("corpus-c", 0.1)]
# Top-1 clears the gate, the mean of the top chunks does not.
_WEAK = 3 * get_config().gate.rerank_meanK_min - 10
_FAILING = [
    _chunk("good", 0.4),
    _chunk("fair", -0.2),
    _chunk("weak1", _WEAK),
    _chunk("weak2", _WEAK),
]
_NOTE = "utbildningsplanen för antagna"


# --- the merged context ------------------------------------------------------


def test_a_corpus_that_passes_the_gate_keeps_every_chunk_after_the_fetched_ones(run):
    """The chunks that answer this question are the corpus's two weakest."""
    names = [f"corpus{i}" for i in range(7)]
    corpus = [_chunk(n, s) for n, s in zip(names, [4.7, 2.2, 2.0, 1.7, 1.0, 0.1, -0.6])]

    assert _passes(corpus)
    assert _context(run(_PLAN, corpus)) == ["plan1", "plan2", *names]


def test_a_corpus_that_fails_the_gate_adds_only_chunks_at_or_above_the_floor(run):
    assert not _passes(_FAILING)
    assert _context(run(_PLAN, _FAILING)) == ["plan1", "plan2", "good"]


def test_a_corpus_that_fails_the_gate_adds_at_most_two(run):
    cfg = get_config().model_copy(deep=True)
    cfg.gate.rerank_top1_min = 5.0  # above every score below
    corpus = [_chunk("c0", 3.0), _chunk("c1", 2.0), _chunk("c2", 1.0)]
    assert _passes(corpus) and not _passes(corpus, cfg)

    assert pipeline._CORPUS_MERGE_KEEP == 2
    assert _context(run(_PLAN, corpus, cfg=cfg)) == ["plan1", "plan2", "c0", "c1"]


def test_a_master_eligibility_question_takes_only_master_sections_from_the_corpus(run):
    question = "Vilka kurser krävs för behörighet till masterprogrammet i teknisk fysik?"
    assert wr._question_is_master_eligibility(question)
    corpus = [
        _chunk("faq", 4.0),
        _chunk("mapping", 3.0, section="Behörighetsgivande kurser per masterprogram"),
        _chunk("tracks", 2.0, section="Inriktningar"),
    ]
    assert _passes(corpus)

    assert _context(run(_PLAN, corpus, question)) == ["plan1", "plan2", "mapping"]


# --- an answer that cites only the corpus ----------------------------------------


def test_a_corpus_answer_names_no_admission_round_and_leaves_nothing_pending(run):
    memory = ConversationMemory(get_config())

    result = run(_PLAN, _CORPUS, body="Svar [corpus-a].", term=_TERM)
    remember_turn(memory, "u", "t", _Q, result)

    assert [c.doc_title for c in result.cited_chunks] == ["corpus-a"]
    assert _NOTE not in result.rendered
    assert result.defaulted_admission_term is None
    assert memory.get_pending_question("u", "t") is None


def test_a_corpus_answer_takes_the_corpus_gate(run):
    assert _passes(_CORPUS)
    result = run(_PLAN, _CORPUS, body="Svar [corpus-a].", term=_TERM)

    assert result.gate.reason == "pass" and result.gate.top1 == 2.2
    assert confidence_badge("sv", 2.2) != confidence_badge("sv", 3.5)
    assert f"_Tillförlitlighet: {confidence_badge('sv', 2.2)}_" in result.rendered
    assert f"_Tillförlitlighet: {confidence_badge('sv', 3.5)}_" not in result.rendered


@pytest.mark.parametrize("body", ["Svar [plan1].", "Svar [plan1] och [corpus-a].", "Svar."])
def test_an_answer_citing_the_fetch_or_nothing_keeps_the_round_and_the_fetch_gate(run, body):
    memory = ConversationMemory(get_config())

    result = run(_PLAN, _CORPUS, body=body, term=_TERM)
    remember_turn(memory, "u", "t", _Q, result)

    assert _NOTE in result.rendered
    assert result.defaulted_admission_term == _TERM
    assert memory.get_pending_question("u", "t") == _Q
    assert result.gate.reason == "web_live"


def test_a_corpus_answer_from_a_corpus_that_failed_its_gate_keeps_the_fetch_gate(run):
    result = run(_PLAN, _FAILING, body="Svar [good].", term=_TERM)

    assert [c.doc_title for c in result.cited_chunks] == ["good"]
    assert _NOTE not in result.rendered and result.defaulted_admission_term is None
    assert result.gate.reason == "web_live"


# --- what qa_log records about the round (#165, agreed on #189) -----------------

# Emil's cases: the fetch fires on "år 2" / "årskurs 2", the answer comes from
# the corpus. The round and its source are kept, marked as not in the answer.
_SOURCES = [
    (dict(term=_TERM, admission_term_source="assumed"), None, (_TERM, "assumed")),
    (dict(applied_admission_term=_TERM, admission_term_source="stated"), None, (_TERM, "stated")),
    (dict(applied_admission_year_prefix="2025", admission_term_source="prior"), "picker",
     ("2025", "picker")),
    (dict(applied_admission_year_prefix="2025", admission_term_source="prior"), "stated",
     ("2025", "memory")),
]  # fmt: skip


@pytest.mark.parametrize("web, source_prior, logged", _SOURCES)
def test_a_corpus_answer_logs_the_round_as_not_in_the_answer(run, web, source_prior, logged):
    result = run(_PLAN, _CORPUS, body="Svar [corpus-a].", source_prior=source_prior, **web)

    assert (result.admission_term_used, result.admission_term_source) == logged
    assert result.admission_term_in_answer is False
    assert _NOTE not in result.rendered


@pytest.mark.parametrize("web, source_prior, logged", _SOURCES)
@pytest.mark.parametrize("body", ["Svar [plan1].", "Svar [plan1] och [corpus-a].", "Svar."])
def test_an_answer_on_the_plan_logs_the_round_as_in_the_answer(
    run, web, source_prior, logged, body
):
    result = run(_PLAN, _CORPUS, body=body, source_prior=source_prior, **web)

    assert (result.admission_term_used, result.admission_term_source) == logged
    assert result.admission_term_in_answer is True
