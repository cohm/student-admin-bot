"""Regression tests for the cross-cohort eligibility-block fallback.

Background: KTH's per-programme study-plan pages sometimes carry a
"behörighetsgivande kurser per masterprogram" block that maps each target
master to the courses a student must complete to qualify. The block is
critical for "what year-3 electives qualify me for the X master?" questions,
but its presence varies across cohorts (CTFYS HT2023 has it, HT2024 does not)
and across programmes (CFATE has it, CELTE does not).

These tests pin the three behaviours we rely on:

- Extractor finds the block in CTFYS HT2023 and CFATE HT2023, returns None
  for CTFYS HT2024 (block was dropped) and CELTE HT2023 (programme never
  carried it).
- When the requested term carries the block, _studyplan_chunks_from_html
  emits it as a dedicated, citable chunk.
- When the requested term lacks the block, _maybe_emit_fallback_eligibility
  fetches a prior term and surfaces a labeled, caveated chunk pointing back
  at the prior cohort. No fallback fires when the current term already has
  one — and no fallback chunk is added when no prior term has one either.

Fixtures are real KTH HTML captured 2026-05-10 under tests/fixtures/. Refresh
by re-fetching the same URLs if KTH's structure ever changes.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

import student_bot.bot.web_retrieval as wr
from student_bot.config import get_config


FIXTURES = Path(__file__).parent / "fixtures"


def _load(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


# Map of URL -> fixture filename. Used by the stubbed _fetch_html so the
# fallback path can resolve "prior-term" fetches without hitting the network.
_URL_FIXTURES = {
    "https://www.kth.se/student/kurser/program/CTFYS/20232/arskurs3": "program_CTFYS_20232_arskurs3.html",
    "https://www.kth.se/student/kurser/program/CTFYS/20242/arskurs3": "program_CTFYS_20242_arskurs3.html",
    "https://www.kth.se/student/kurser/program/CFATE/20232/arskurs3": "program_CFATE_20232_arskurs3.html",
    "https://www.kth.se/student/kurser/program/CELTE/20232/arskurs3": "program_CELTE_20232_arskurs3.html",
}


@pytest.fixture
def cfg():
    return get_config()


@pytest.fixture
def patterns(cfg):
    return wr._compiled_patterns(cfg)


@pytest.fixture
def stub_network(monkeypatch):
    """Replace network primitives with fixture-backed equivalents.

    `_fetch_html` resolves URLs from `_URL_FIXTURES`; unknown URLs raise so a
    test never silently passes by hitting the real network. `_is_allowed_url`
    is bypassed because the fixture URLs are stable and we don't want allowlist
    drift to bleed into eligibility-fallback tests.
    """

    def _stub_fetch(url, _cfg):
        name = _URL_FIXTURES.get(url)
        if not name:
            raise FileNotFoundError(f"no fixture registered for {url}")
        return url, _load(name)

    monkeypatch.setattr(wr, "_fetch_html", _stub_fetch)
    monkeypatch.setattr(wr, "_is_allowed_url", lambda u, c, p: True)


class _FakeCache:
    """No-op stand-in for WebCache — the eligibility chunk path only ever
    `put`s, never reads. Tests don't assert on cache state."""

    def put(self, *_a, **_k):
        return None

    def get(self, *_a, **_k):
        return None


# -----------------------------------------------------------------------------
# Extractor: _eligibility_text_from_store
# -----------------------------------------------------------------------------


def _store_for(name: str):
    return wr._compressed_application_store(_load(name))


def test_extractor_finds_block_in_ctfys_ht2023():
    text = wr._eligibility_text_from_store(_store_for("program_CTFYS_20232_arskurs3.html"), 3)
    assert text is not None
    # The Datalogi entry (with KTH's own typo) must appear, with all three
    # required courses, so retrieval has the answer the bot needs.
    assert "Datatologi" in text or "datalogi" in text.lower()
    assert "DD2352" in text
    assert "SF1679" in text
    assert "DD1380" in text


def test_extractor_finds_block_in_cfate_ht2023():
    text = wr._eligibility_text_from_store(_store_for("program_CFATE_20232_arskurs3.html"), 3)
    assert text is not None
    # CFATE uses a different format ("Behörighetsgivande kurser till
    # masterprogram" header + master codes in parens). TTFYM (Teknisk fysik)
    # eligibility must surface — that's the user's example.
    assert "TTFYM" in text
    assert "SI1146" in text
    assert "SH1014" in text


def test_extractor_returns_none_for_ctfys_ht2024():
    # KTH dropped the block from CTFYS HT2024. Without this returning None,
    # the cross-cohort fallback would never fire.
    assert (
        wr._eligibility_text_from_store(_store_for("program_CTFYS_20242_arskurs3.html"), 3) is None
    )


def test_extractor_returns_none_for_celte_ht2023():
    # CELTE never carries the block at all. The fallback can't help here;
    # this test pins that the extractor doesn't false-positive on adjacent
    # text like "behörighet" without "behörighetsgivande".
    assert (
        wr._eligibility_text_from_store(_store_for("program_CELTE_20232_arskurs3.html"), 3) is None
    )


# -----------------------------------------------------------------------------
# Term-label helper
# -----------------------------------------------------------------------------


def test_term_label_sv_decodes_kth_term_codes():
    assert wr._term_label_sv("20232") == "HT2023"
    assert wr._term_label_sv("20241") == "VT2024"
    # Junk passes through unchanged so callers don't have to defend against
    # malformed inputs from upstream JSON.
    assert wr._term_label_sv("not-a-term") == "not-a-term"


# -----------------------------------------------------------------------------
# Current-term emission via _studyplan_chunks_from_html
# -----------------------------------------------------------------------------


def _eligibility_chunks(chunks):
    return [c for c in chunks if "behörighetsgivande" in (c.section_path or "").lower()]


def test_current_term_emits_eligibility_chunk_when_block_present():
    html = _load("program_CTFYS_20232_arskurs3.html")
    url = "https://www.kth.se/student/kurser/program/CTFYS/20232/arskurs3"
    chunks = wr._studyplan_chunks_from_html(html, final_url=url, fetched_at=int(time.time()))
    elig = _eligibility_chunks(chunks)
    assert len(elig) == 1, "exactly one eligibility chunk should be emitted"
    c = elig[0]
    assert "behorighet-master" in (c.chunk_id or ""), "chunk-id fragment is the dedup key"
    assert c.section_path.startswith("Årskurs 3"), c.section_path
    assert "DD2352" in c.text
    assert "SF1679" in c.text
    assert "DD1380" in c.text


def test_current_term_emits_no_eligibility_chunk_when_block_missing():
    html = _load("program_CTFYS_20242_arskurs3.html")
    url = "https://www.kth.se/student/kurser/program/CTFYS/20242/arskurs3"
    chunks = wr._studyplan_chunks_from_html(html, final_url=url, fetched_at=int(time.time()))
    assert _eligibility_chunks(chunks) == []


# -----------------------------------------------------------------------------
# Cross-cohort fallback: _maybe_emit_fallback_eligibility
# -----------------------------------------------------------------------------


def test_fallback_fills_missing_block_from_prior_cohort(stub_network, cfg, patterns):
    """Requested term is HT2024 (no block); prior HT2023 has it. The fallback
    must emit one chunk, point back at HT2023, and carry the OBS! caveat so
    the LLM (and the user) can see this isn't current-cohort content."""
    html = _load("program_CTFYS_20242_arskurs3.html")
    url = "https://www.kth.se/student/kurser/program/CTFYS/20242/arskurs3"
    structured = wr._studyplan_chunks_from_html(html, final_url=url, fetched_at=int(time.time()))
    assert _eligibility_chunks(structured) == []

    chunks: list = list(structured)
    source_urls: list = []
    visited: set = {url}

    wr._maybe_emit_fallback_eligibility(
        html=html,
        final_url=url,
        structured=structured,
        cfg=cfg,
        patterns=patterns,
        cache=_FakeCache(),
        visited=visited,
        chunks=chunks,
        source_urls=source_urls,
    )

    fallback = [c for c in chunks if "fallback" in (c.chunk_id or "")]
    assert len(fallback) == 1
    c = fallback[0]
    # Citation hygiene: both must name the PRIOR cohort, never the requested
    # one, so the user can see which läsår the answer was sourced from. They
    # spell it differently on purpose: section_path uses the full term label
    # (HT2023), while _study_plan_title_with_kull rewrites doc_title to the
    # site's own admission-cohort form ("…, Utbildningsplan kull HT23"),
    # derived from the prior term's URL. "HT23" is not a substring of
    # "HT2023", so these assertions cannot pass by accident.
    assert "HT2023" in c.section_path
    assert "HT2024" not in c.section_path
    assert "kull HT23" in c.doc_title
    assert "HT24" not in c.doc_title
    # Caveat must be in the chunk text — it's what the LLM reproduces.
    assert "OBS!" in c.text
    assert "HT2023" in c.text and "HT2024" in c.text
    assert "studievägledaren" in c.text.lower()
    # The user-facing source URL points at the *prior* cohort so click-through
    # lands on the study plan that actually has the block. It is the bundle
    # base, with the /arskurs3 sidebar suffix stripped by
    # _studyplan_bundle_base_url: the KTH SPA renders the same JSON on every
    # sidebar route, so a per-section deep link would mislead a user who
    # opened it expecting to find that section. rel_source keeps the fragment.
    assert c.source_url == "https://www.kth.se/student/kurser/program/CTFYS/20232"
    assert "20232/arskurs3" in c.rel_source
    # And the eligibility data itself made it through extraction.
    assert "DD2352" in c.text
    assert "SF1679" in c.text
    assert "DD1380" in c.text


def test_fallback_noop_when_current_term_already_has_block(stub_network, cfg, patterns):
    """HT2023 carries the block natively — the fallback path must not stack
    a redundant prior-term chunk on top."""
    html = _load("program_CTFYS_20232_arskurs3.html")
    url = "https://www.kth.se/student/kurser/program/CTFYS/20232/arskurs3"
    structured = wr._studyplan_chunks_from_html(html, final_url=url, fetched_at=int(time.time()))
    assert len(_eligibility_chunks(structured)) == 1

    chunks: list = list(structured)
    source_urls: list = []
    visited: set = {url}

    wr._maybe_emit_fallback_eligibility(
        html=html,
        final_url=url,
        structured=structured,
        cfg=cfg,
        patterns=patterns,
        cache=_FakeCache(),
        visited=visited,
        chunks=chunks,
        source_urls=source_urls,
    )

    fallback = [c for c in chunks if "fallback" in (c.chunk_id or "")]
    assert fallback == []


def test_fallback_noop_when_no_prior_term_has_block(stub_network, cfg, patterns, monkeypatch):
    """CELTE never carries the block. The fallback must give up cleanly
    rather than, say, raising or attaching the wrong programme's data."""

    # Drop the prior-term URLs to a single CELTE candidate so the helper
    # only has the one (also-empty) page to try. This isolates the
    # "tried, none had block" path from the cap-on-attempts logic.
    def _only_one_celte_prior(_code, _term, _year, _store, *, limit=3):
        return ["https://www.kth.se/student/kurser/program/CELTE/20232/arskurs3"]

    monkeypatch.setattr(wr, "_prior_term_year_urls", _only_one_celte_prior)

    html = _load("program_CELTE_20232_arskurs3.html")
    # Pretend we requested a non-existent CELTE/20242 URL so the regex
    # accepts it. Helper extracts programme code and year from the URL,
    # not from the HTML.
    url = "https://www.kth.se/student/kurser/program/CELTE/20242/arskurs3"
    structured = wr._studyplan_chunks_from_html(html, final_url=url, fetched_at=int(time.time()))

    chunks: list = list(structured)
    source_urls: list = []
    visited: set = {url}

    wr._maybe_emit_fallback_eligibility(
        html=html,
        final_url=url,
        structured=structured,
        cfg=cfg,
        patterns=patterns,
        cache=_FakeCache(),
        visited=visited,
        chunks=chunks,
        source_urls=source_urls,
    )

    # No fallback chunk added; original structured chunk count unchanged.
    assert len(chunks) == len(structured)
    assert all("fallback" not in (c.chunk_id or "") for c in chunks)


# -----------------------------------------------------------------------------
# The block belongs to one study year
# -----------------------------------------------------------------------------
#
# Every /arskursN page ships the store for all five years. The extractor used to
# walk all of it and take the longest match, so the CTFYS year-4 and year-5
# pages served year 3's course list as "Årskurs 4 – behörighetsgivande kurser"
# — and the bot answered "what is in CTFYS year 4?" with year 3's compulsory
# courses. program_CTFYS_20232_arskurs4.html is the live page, captured
# 2026-12-15: it carries year 3's block in `studyYears` and in
# `studyProgramme.{kurslistaar3,arskursinformationAr3}`.

_Y4_URL = "https://www.kth.se/student/kurser/program/CTFYS/20232/arskurs4"
# Year-3 compulsory courses: in year 3's course list, never in its prerequisites text.
_YEAR3_COMPULSORY = ("EI1320", "EL1000", "SG1218", "SH1015", "SI1336")


def test_extractor_finds_nothing_for_a_year_without_the_block():
    store = _store_for("program_CTFYS_20232_arskurs4.html")
    for year in (1, 2, 4, 5):
        assert wr._eligibility_text_from_store(store, year) is None, year


def test_extractor_still_finds_year_3_in_a_year_4_store():
    text = wr._eligibility_text_from_store(_store_for("program_CTFYS_20232_arskurs4.html"), 3)
    assert text is not None
    assert "SF1677" in text and "DD2352" in text


def test_extractor_prefers_the_information_text_over_the_course_list():
    # kurslistaar3 is longer — the whole course table with the block appended —
    # so "longest wins" picked it and the chunk carried year 3's compulsory courses.
    text = wr._eligibility_text_from_store(_store_for("program_CTFYS_20232_arskurs4.html"), 3)
    assert not any(code in text for code in _YEAR3_COMPULSORY)


def test_extractor_is_year_bound_in_the_older_store_layout_too():
    # Fixtures from 2026-05 predate the studyProgramme fields; the block sat in
    # studyYears[year 3] only, and leaked to other years the same way.
    store = _store_for("program_CTFYS_20232_arskurs3.html")
    assert wr._eligibility_text_from_store(store, 3) is not None
    assert wr._eligibility_text_from_store(store, 4) is None


def test_year_4_page_has_no_eligibility_chunk_and_no_year_3_courses_as_year_4():
    html = _load("program_CTFYS_20232_arskurs4.html")
    chunks = wr._studyplan_chunks_from_html(html, final_url=_Y4_URL, fetched_at=int(time.time()))
    assert _eligibility_chunks(chunks) == []
    for c in chunks:
        if (c.section_path or "").startswith("Årskurs 4"):
            assert not any(code in c.text for code in _YEAR3_COMPULSORY), c.section_path


def _recording_fetch(monkeypatch, url_fixtures: dict[str, str]) -> list[str]:
    fetched: list[str] = []

    def _fetch(url, _cfg):
        fetched.append(url)
        name = url_fixtures.get(url)
        if not name:
            raise FileNotFoundError(f"no fixture registered for {url}")
        return url, _load(name)

    monkeypatch.setattr(wr, "_fetch_html", _fetch)
    monkeypatch.setattr(wr, "_is_allowed_url", lambda u, c, p: True)
    return fetched


def _run_fallback(html, url, cfg, patterns):
    structured = wr._studyplan_chunks_from_html(html, final_url=url, fetched_at=int(time.time()))
    chunks: list = list(structured)
    wr._maybe_emit_fallback_eligibility(
        html=html,
        final_url=url,
        structured=structured,
        cfg=cfg,
        patterns=patterns,
        cache=_FakeCache(),
        visited={url},
        chunks=chunks,
        source_urls=[],
    )
    return [c for c in chunks if "fallback" in (c.chunk_id or "")]


def test_fallback_skips_a_year_whose_cohort_has_the_block_elsewhere(monkeypatch, cfg, patterns):
    # HT2023 has the block for year 3, so year 4 has none by design: looking
    # back at older cohorts would cost up to three fetches for nothing.
    fetched = _recording_fetch(monkeypatch, {})
    html = _load("program_CTFYS_20232_arskurs4.html")
    assert _run_fallback(html, _Y4_URL, cfg, patterns) == []
    assert fetched == []


def test_fallback_stops_at_a_prior_cohort_with_the_block_for_another_year(
    monkeypatch, cfg, patterns
):
    # The requested cohort has no block at all (the HT2024 fixture, posing as a
    # year-4 page), so the fallback looks back. HT2023 has it — for year 3 —
    # which settles that year 4 has none: no further fetch, no chunk.
    prior = "https://www.kth.se/student/kurser/program/CTFYS/20232/arskurs4"
    older = "https://www.kth.se/student/kurser/program/CTFYS/20222/arskurs4"
    monkeypatch.setattr(wr, "_prior_term_year_urls", lambda *_a, **_k: [prior, older])
    fetched = _recording_fetch(monkeypatch, {prior: "program_CTFYS_20232_arskurs4.html"})
    html = _load("program_CTFYS_20242_arskurs3.html")
    url = "https://www.kth.se/student/kurser/program/CTFYS/20242/arskurs4"
    assert _run_fallback(html, url, cfg, patterns) == []
    assert fetched == [prior]
