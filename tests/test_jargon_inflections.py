"""Inflected Swedish forms hit their dictionary entry (#178)."""

from __future__ import annotations

import json

import pytest

from student_bot.jargon import Jargon


def _entry(term, expansion, lang="sv"):
    return {"term": term, "expansion": expansion, "lang": lang}


@pytest.fixture
def jargon(tmp_path):
    path = tmp_path / "dictionary.json"
    entries = {
        "kex": _entry("KEX", "kandidatexamensarbete"),
        "kex-jobb": _entry("KEX-jobb", "kandidatexamensarbete"),
        "kexjobb": _entry("KEXjobb", "kandidatexamensarbete"),
        "tenta": _entry("tenta", "tentamen"),
        "omtenta": _entry("omtenta", "omtentamen"),
        "pa": _entry("PA", "programansvarig"),
        "hp": _entry("hp", "högskolepoäng", lang="any"),
        "lab": _entry("lab", "laboration", lang="en"),
    }
    path.write_text(json.dumps({"version": 1, "entries": entries}), encoding="utf-8")
    return Jargon(path)


def keys(jargon, text, lang="sv"):
    return [e.key for e in jargon.find(text, lang=lang)]


@pytest.mark.parametrize("word", ["kex", "kexet", "KEXET", "kexets", "kexen", "Kexens", "kexarna"])
def test_kex_in_every_form(jargon, word):
    assert keys(jargon, f"Hur långt ska {word} vara?") == ["kex"]


@pytest.mark.parametrize(
    "word,key",
    [
        ("tentan", "tenta"),
        ("tentor", "tenta"),
        ("tentorna", "tenta"),
        ("tentornas", "tenta"),
        ("omtentor", "omtenta"),
        ("omtentan", "omtenta"),
    ],
)
def test_first_declension_plural_drops_the_a(jargon, word, key):
    assert keys(jargon, f"När är {word}?") == [key]


def test_compounds_hit_only_as_their_own_entry(jargon):
    assert keys(jargon, "Mitt kexjobbet") == ["kexjobb"]
    assert keys(jargon, "Mitt kex-jobbet") == ["kex-jobb"]
    # Not derived from "kex": a prefix match would over-match.
    assert keys(jargon, "kexrapport") == []


def test_a_word_that_is_an_entry_keeps_its_own_entry(jargon):
    # "omtenta" is not read as an inflection of anything else, and the
    # longest form wins over a shorter one at the same position.
    assert keys(jargon, "omtenta") == ["omtenta"]
    assert keys(jargon, "omtentorna och tentorna") == ["omtenta", "tenta"]


def test_short_and_non_swedish_keys_stay_exact(jargon):
    assert keys(jargon, "pan och pat") == []  # "pa" is too short to inflect
    assert keys(jargon, "hpn") == []  # lang "any": no Swedish endings
    assert keys(jargon, "labs", lang="en") == []  # English entry
    assert keys(jargon, "Kexet", lang="en") == []  # Swedish entry, English question


def test_the_expansion_follows_the_inflected_word(jargon):
    expanded, hits = jargon.expand_query("Hur långt ska kexet vara?", lang="sv")
    assert expanded == "Hur långt ska kexet (kandidatexamensarbete) vara?"
    assert [e.term for e in hits] == ["KEX"]
    assert jargon.transparency_note(hits, "sv") == '_Tolkar "KEX" som "kandidatexamensarbete"._'


def test_each_entry_is_expanded_once_whatever_its_forms(jargon):
    expanded, _ = jargon.expand_query("kex eller kexet", lang="sv")
    assert expanded == "kex (kandidatexamensarbete) eller kexet"
