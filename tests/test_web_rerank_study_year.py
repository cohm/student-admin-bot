"""A question that names a study year keeps that year's course lists in the
web top-K (`pipeline._rerank_web_chunks`).

Every `/arskursN` study-plan page carries all five years, and the
cross-encoder ranks prose above bare course-code lists. Before the year-aware
adjustment, "Vilka kurser läser man i CTFYS årskurs 3?" got the information
texts of years 4 and 5 in its top 8 and lost "Årskurs 3 – Obligatoriska (O)".
The scores below mirror that measured shape: other years' prose high, the
asked year's course lists low.
"""

from __future__ import annotations

import numpy as np
import pytest

from student_bot.bot import pipeline
from student_bot.bot.retrieval import RetrievedChunk
from student_bot.config import get_config

_PAGE = "https://www.kth.se/student/kurser/program/CTFYS/20242/arskurs3"


def _chunk(fragment: str, section: str, text: str) -> RetrievedChunk:
    rel = f"{_PAGE}#{fragment}"
    return RetrievedChunk(
        chunk_id=f"web:{rel}",
        text=text,
        rel_source=rel,
        doc_title="Teknisk fysik",
        doc_type="html",
        language="sv",
        section_path=section,
        chunk_index=0,
        chroma_distance=0.0,
        source_url=_PAGE,
    )


# fragment, section label, cross-encoder score
_ROWS = [
    ("kurslistaar3", "Årskurs 3 (information)", 12.0),
    ("utbildningensupplagg", "Utbildningens upplägg", 9.0),
    ("kurslistaar4", "Årskurs 4 (information)", 8.0),
    ("kurslistaar5", "Årskurs 5 (information)", 7.9),
    ("arskursinformationAr4", "Valbara masterprogram", 7.8),
    ("kurslistaar2", "Årskurs 2 (information)", 7.5),
    ("kurser", "Kurser", 7.0),
    ("examen", "Examen", 6.8),
    ("villkorForDeltagande", "Villkor för deltagande", 6.6),
    ("arskurs3-VV", "Årskurs 3 – Villkorligt valbara (VV)", 6.0),
    ("arskurs3-O", "Årskurs 3 – Obligatoriska (O)", 5.0),
    ("arskurs3-V", "Årskurs 3 – Valbara (V)", 4.5),
    ("arskurs2-O", "Årskurs 2 – Obligatoriska (O)", 4.4),
]


class _FakeReranker:
    def __init__(self, score_by_text: dict[str, float]):
        self._score_by_text = score_by_text

    def predict(self, pairs, **_kwargs):
        return np.array([self._score_by_text.get(text, 0.0) for _q, text in pairs])


@pytest.fixture
def rerank(monkeypatch):
    cfg = get_config()
    monkeypatch.setattr(cfg.reranker, "keep", 8)
    monkeypatch.setattr(cfg.reranker, "language_bonus", 0.0)
    # No programme-code boost: it would add the same +4 to every chunk here.
    monkeypatch.setattr(
        "student_bot.bot.web_retrieval._get_program_aliases", lambda _cfg: {}, raising=True
    )

    def _run(query: str) -> list[str]:
        chunks = [_chunk(f, s, f"text {f}") for f, s, _ in _ROWS]
        scores = {f"text {f}": score for f, _, score in _ROWS}
        monkeypatch.setattr(pipeline, "get_reranker", lambda _cfg: _FakeReranker(scores))
        kept = pipeline._rerank_web_chunks(cfg, query, "sv", chunks)
        return [c.rel_source.partition("#")[2] for c in kept]

    return _run


def test_asked_year_course_lists_make_the_cut(rerank):
    kept = rerank("Vilka kurser läser man i CTFYS årskurs 3?")
    assert {"arskurs3-O", "arskurs3-VV", "arskurs3-V"} <= set(kept)


def test_other_years_drop_out(rerank):
    kept = rerank("Vilka kurser läser man i CTFYS årskurs 3?")
    assert not {"kurslistaar2", "kurslistaar4", "kurslistaar5", "arskursinformationAr4"} & set(kept)
    assert "arskurs2-O" not in kept


def test_asked_year_information_text_stays_first(rerank):
    """The year's own prose is not penalised; it keeps the top slot."""
    assert rerank("Vilka kurser läser man i CTFYS årskurs 3?")[0] == "kurslistaar3"


def test_english_ordinal_names_the_year_too(rerank):
    kept = rerank("Which courses are in the third year of CTFYS?")
    assert "arskurs3-O" in kept
    assert "kurslistaar4" not in kept


def test_no_year_in_question_leaves_the_order_alone(rerank):
    """Without a year, the cross-encoder's order stands: the original problem."""
    kept = rerank("Vilka kurser läser man i CTFYS?")
    assert kept == [f for f, _, _ in _ROWS[:8]]


def test_master_eligibility_question_is_not_year_adjusted(rerank):
    """There the year-4 "Valbara masterprogram" chunk is wanted, even if the
    question names year 3."""
    kept = rerank("Vilka kurser i årskurs 3 är behörighetsgivande för masterprogram?")
    assert "arskursinformationAr4" in kept


@pytest.mark.parametrize(
    ("fragment", "section", "year"),
    [
        ("arskurs3-O", "Årskurs 3 – Obligatoriska (O)", 3),
        ("kurslistaar4", "Årskurs 4 (information)", 4),
        ("arskursinformationAr5", "Valbara masterprogram", 5),
        ("infoVvkurserAr3", "Villkorligt valbara kurser", 3),
        ("arskurs1", "Årskurs 1 – kurslista", 1),
        ("kurser", "Kurser", None),
        ("specialisations", "Inriktningar (spår)", None),
    ],
)
def test_chunk_study_year(fragment, section, year):
    assert pipeline._chunk_study_year(_chunk(fragment, section, "x")) == year


def test_page_url_does_not_set_the_year():
    """Every `/arskursN` page holds all years: a year-neutral chunk fetched
    from `/arskurs3` is not a year-3 chunk."""
    assert pipeline._chunk_study_year(_chunk("kurser", "Kurser", "x")) is None


def test_course_lists_lifted_only_on_a_course_question(rerank):
    """A year question about something else ("omtentor i årskurs 3") still
    drops other years, but its course lists keep the cross-encoder's order:
    lifting them displaced a neutral chunk and the answer lost its Ladok
    step (sweep case `known-reexam`)."""
    course = rerank("Vilka kurser läser man i CTFYS årskurs 3?")
    assert course.index("arskurs3-VV") < course.index("examen")

    other = rerank("Hur anmäler jag mig till omtentor i årskurs 3?")
    assert other.index("examen") < other.index("arskurs3-VV")
    assert "kurslistaar4" not in other
