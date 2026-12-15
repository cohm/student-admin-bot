"""Programme-code resolution and query expansion (pipeline).

Codes are opaque to retrieval: the PA pages for ABE, CBH and SCI list
programmes by name only, so "Vem är PA för CFATE?" has nothing to match until
the code is expanded to "Civilingenjörsutbildning i farkostteknik".

`_resolve_program_codes` is exercised against a stubbed alias table rather
than the real one, which is scraped at runtime and would make these tests
depend on kth.se.
"""

from __future__ import annotations

import pytest

from student_bot.bot import pipeline as pl

# alias -> code, shaped like the real data/program_aliases.json
_ALIASES = {
    "ctfys": "CTFYS",
    "civilingenjörsutbildning i teknisk fysik": "CTFYS",
    "degree programme in engineering physics": "CTFYS",
    "cfate": "CFATE",
    "civilingenjörsutbildning i farkostteknik": "CFATE",
    "copen": "COPEN",
    "civilingenjörsutbildning öppen ingång": "COPEN",
    "media": "MEDIA",
    "civilingenjörsutbildning i medieteknik": "MEDIA",
    "times": "TIMES",
    "degree programme in mechanical engineering and economics": "TIMES",
}


@pytest.fixture
def cfg(monkeypatch):
    """A stand-in config plus a stubbed alias table.

    `_resolve_program_codes` imports `_get_program_aliases` lazily from
    web_retrieval, so the stub is installed on that module.
    """
    from student_bot.bot import web_retrieval

    monkeypatch.setattr(web_retrieval, "_get_program_aliases", lambda _cfg: _ALIASES)
    return object()


class TestResolveProgramCodes:
    def test_uppercase_code_resolves_to_official_name(self, cfg):
        assert pl._resolve_program_codes(cfg, "Vem är PA för CFATE?") == {
            "CFATE": "civilingenjörsutbildning i farkostteknik"
        }

    def test_lowercase_code_resolves_identically(self, cfg):
        # Regression: the original regex was [A-Z]{5}, so half the real
        # traffic ("ctfys") was silently skipped.
        assert pl._resolve_program_codes(cfg, "vem är pa för cfate?") == {
            "CFATE": "civilingenjörsutbildning i farkostteknik"
        }

    def test_picks_the_longest_alias_as_the_official_name(self, cfg):
        # CTFYS has three aliases; the longest is the official Swedish name.
        got = pl._resolve_program_codes(cfg, "CTFYS")
        assert got == {"CTFYS": "civilingenjörsutbildning i teknisk fysik"}

    def test_two_codes_in_one_query(self, cfg):
        got = pl._resolve_program_codes(cfg, "skillnaden på ctfys och cfate?")
        assert set(got) == {"CTFYS", "CFATE"}

    def test_ordinary_five_letter_words_are_not_codes(self, cfg):
        assert pl._resolve_program_codes(cfg, "Vilka kurser finns under andra året?") == {}

    def test_no_codes_returns_empty(self, cfg):
        assert pl._resolve_program_codes(cfg, "Hur överklagar jag ett betyg?") == {}


class TestAmbiguousCodes:
    """MEDIA and TIMES are also words people write, so they need the
    verbatim uppercase form. COPEN is deliberately not guarded — it only
    appeared in web2 (Webster's 1934) as an archaic colour term."""

    def test_lowercase_times_in_prose_is_not_a_code(self, cfg):
        assert pl._resolve_program_codes(cfg, "How many times can I retake an exam?") == {}

    def test_uppercase_times_is_a_code(self, cfg):
        assert pl._resolve_program_codes(cfg, "Vem är PA för TIMES?") == {
            "TIMES": "degree programme in mechanical engineering and economics"
        }

    def test_lowercase_media_in_prose_is_not_a_code(self, cfg):
        assert pl._resolve_program_codes(cfg, "Var hittar jag media om KTH?") == {}

    def test_copen_resolves_in_either_case(self, cfg):
        expected = {"COPEN": "civilingenjörsutbildning öppen ingång"}
        assert pl._resolve_program_codes(cfg, "Ok, men COPEN-programmet då") == expected
        assert pl._resolve_program_codes(cfg, "Ok, men copen-programmet då") == expected


class TestExpandProgramCodes:
    def test_appends_name_and_keeps_the_code(self):
        # The code must survive verbatim: the dynamic-web router keys off it.
        out = pl._expand_program_codes("Vem är PA för CFATE?", {"CFATE": "farkostteknik"})
        assert out == "Vem är PA för CFATE (Farkostteknik)?"

    def test_preserves_the_surface_form_of_a_lowercase_code(self):
        out = pl._expand_program_codes("pa för cfate?", {"CFATE": "farkostteknik"})
        assert out == "pa för cfate (Farkostteknik)?"

    def test_expands_each_code_once_even_if_repeated(self):
        out = pl._expand_program_codes("CTFYS, ja CTFYS", {"CTFYS": "teknisk fysik"})
        assert out.count("Teknisk fysik") == 1

    def test_expands_both_codes_in_a_two_code_query(self):
        out = pl._expand_program_codes(
            "ctfys och cfate", {"CTFYS": "teknisk fysik", "CFATE": "farkostteknik"}
        )
        assert "Teknisk fysik" in out and "Farkostteknik" in out

    def test_empty_mapping_leaves_text_untouched(self):
        assert pl._expand_program_codes("Hur överklagar jag ett betyg?", {}) == (
            "Hur överklagar jag ett betyg?"
        )


class TestExpandProgramYears:
    """The token "CTFYS3" means year 3 of the CTFYS plan (#176). Spelled out, it takes the
    existing "årskurs N" path; nothing about admission rounds is inferred."""

    def test_code_with_year_is_spelled_out(self, cfg):
        out = pl._expand_program_years(cfg, "Vilka kurser läser man i CTFYS3?")
        assert out == "Vilka kurser läser man i CTFYS årskurs 3?"

    def test_lowercase_keeps_the_surface_form(self, cfg):
        assert pl._expand_program_years(cfg, "kurser i ctfys3") == "kurser i ctfys årskurs 3"

    def test_ambiguous_code_needs_uppercase(self, cfg):
        assert pl._expand_program_years(cfg, "media3") == "media3"
        assert pl._expand_program_years(cfg, "MEDIA3") == "MEDIA årskurs 3"

    @pytest.mark.parametrize(
        "text",
        [
            "Hur klarar jag SF1625?",  # course codes: two letters, not five
            "DD2352 och SF1626",
            "CTFYS35",  # two digits
            "CTFYS3a",  # not a whole token
            "CTFYS0",
            "CTFYS6",
            "ABCDE3",  # five letters, but not a programme code
            "Vilka kurser läser man i CTFYS årskurs 3?",  # idempotent
        ],
    )
    def test_leaves_everything_else_alone(self, cfg, text):
        assert pl._expand_program_years(cfg, text) == text

    def test_failing_alias_table_leaves_text_untouched(self, monkeypatch):
        from student_bot.bot import web_retrieval

        def boom(_cfg):
            raise RuntimeError("no alias table")

        monkeypatch.setattr(web_retrieval, "_get_program_aliases", boom)
        assert pl._expand_program_years(object(), "CTFYS3") == "CTFYS3"

    def test_retrieval_query_sees_both_programme_and_year(self, cfg):
        from student_bot.bot.web_retrieval import _parse_programme_year_level

        expanded, _hits, code_to_name = pl.build_retrieval_query(
            cfg, "Vilka kurser läser man i CTFYS3?", "sv"
        )
        assert code_to_name == {"CTFYS": "civilingenjörsutbildning i teknisk fysik"}
        assert "Civilingenjörsutbildning i teknisk fysik" in expanded
        assert "årskurs 3" in expanded
        assert _parse_programme_year_level(expanded) == 3
