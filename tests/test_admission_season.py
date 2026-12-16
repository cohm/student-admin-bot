"""The season of an admission round (HT/VT) is not lost (#148).

KTH programmes with spring rounds are few but real: in the cache of
2026-12-16, 18 of 203 programmes had one, and 14 had HT and VT in the same
year (TBASA, TBASD, the KPU programmes, several TBTM masters).
"""

from __future__ import annotations

import pytest

from student_bot.bot.memory import ConversationMemory
from student_bot.bot.web_retrieval import AdmissionHints, _select_programme_urls
from student_bot.config import get_config

_ROOT = "https://www.kth.se/student/kurser/program/XXXXX"
_BOTH = ["20252", "20251", "20242", "20241"]  # TBASD-like: two rounds a year
_AUTUMN = ["20252", "20242", "20232"]  # CTFYS-like
_SPRING_2025 = ["20251", "20242"]


def _sel(terms, **hints):
    return _select_programme_urls("XXXXX", terms, AdmissionHints(**hints), default_newest=True)


# --- the router -----------------------------------------------------------


@pytest.mark.parametrize(
    "terms, season, used, missing",
    [
        (_AUTUMN, "1", "20252", "20251"),
        (_SPRING_2025, "2", "20251", "20252"),
    ],
)
def test_a_season_the_year_lacks_uses_its_round_and_reports_it(terms, season, used, missing):
    r = _sel(terms, year_prefix="2025", season=season)
    assert r.queue_urls == [f"{_ROOT}/{used}"]
    assert (r.season_missing_term, r.season_used_term) == (missing, used)
    assert r.defaulted_term is None and not r.clarification_sv


@pytest.mark.parametrize(
    "terms, hints",
    [
        (_AUTUMN, {"year_prefix": "2025", "season": "2"}),
        (_AUTUMN, {"year_prefix": "2025"}),
        (_BOTH, {"year_prefix": "2025", "season": "1"}),
    ],
)
def test_a_season_the_year_has_is_not_reported_missing(terms, hints):
    assert _sel(terms, **hints).season_missing_term is None


def test_a_typed_five_digit_term_the_programme_lacks_still_asks():
    r = _sel(_AUTUMN, exact_term="20251")
    assert not r.queue_urls and r.admission_not_found


@pytest.mark.parametrize(
    "terms, hints, alternative",
    [
        (_BOTH, {"year_prefix": "2025"}, "20251"),  # a year with two rounds
        (_AUTUMN, {}, None),  # one round a year: the note keeps "HT<year-1>"
    ],
)
def test_the_assumed_round_reports_the_other_round_of_its_year(terms, hints, alternative):
    r = _sel(terms, **hints)
    assert r.defaulted_term and r.defaulted_alternative == alternative
    if alternative:
        assert alternative[:4] == r.defaulted_term[:4] != alternative


def test_a_matching_season_of_the_years_only_round_is_stated():
    """So memory stores "20251", not "2025": the live check of a programme
    switch found the season lost here, before any switch."""
    assert _sel(_SPRING_2025, year_prefix="2025", season="1").stated_term == "20251"
    assert _sel(_SPRING_2025, year_prefix="2025").stated_term is None


def test_a_season_prior_picks_the_spring_round():
    r = _sel(_BOTH, year_prefix="2025", season="1")
    assert r.queue_urls == [f"{_ROOT}/20251"] and r.stated_term == "20251"


# --- memory ---------------------------------------------------------------


@pytest.fixture
def memory():
    m = ConversationMemory(get_config())
    m.set_program_code("u", "t", "TBASD")
    m.set_admission_hints("u", "t", exact_term="20251", replace=True)
    return m


def test_a_programme_change_keeps_the_season(memory):
    memory.apply_picker("u", "t", "TBASA", None)
    assert memory.get_admission_hints("u", "t") == (None, "2025")
    assert memory.get_admission_season("u", "t") == "1"
    memory.apply_picker("u", "t", "KPUFU", None)  # and the next one
    assert memory.get_admission_season("u", "t") == "1"


@pytest.mark.parametrize(
    "change",
    [
        lambda m: m.apply_picker("u", "t", None, "2023"),
        lambda m: m.apply_picker("u", "t", None, ""),
        lambda m: m.set_admission_hints("u", "t", year_prefix="2025", replace=True),
        lambda m: m.set_admission_hints("u", "t", exact_term="20252", replace=True),
    ],
    ids=["picked year", "emptied year", "routed year", "routed term"],
)
def test_any_other_round_clears_the_season(memory, change):
    memory.apply_picker("u", "t", "TBASA", None)
    change(memory)
    assert memory.get_admission_season("u", "t") is None


def test_showing_the_held_year_keeps_the_season(memory):
    """The client moves the year picker to the held year; that changes nothing."""
    memory.apply_picker("u", "t", "TBASA", None)
    memory.apply_picker("u", "t", None, "2025")
    assert memory.get_admission_season("u", "t") == "1"
