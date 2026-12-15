"""Reasons and comments after a 👎 (#177): storage, opt-out, stats, endpoint."""

from __future__ import annotations

import base64
import sqlite3

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from scripts import stats
from student_bot.config import get_config
from student_bot.logging_db import FEEDBACK_REASONS, LogDB
from student_bot.web.app import create_app
from student_bot.web.auth import hash_password

TURN = dict(
    channel_id="c", root_id="r", lang="sv",
    retrieved_chunk_ids=[], rerank_top1=0.0, rerank_meanK=0.0, distinct_sources=0,
    gate_pass=True, gate_reason="pass", answer="Svar.", latency_ms=1,
)  # fmt: skip


@pytest.fixture
def cfg(tmp_path):
    c = get_config().model_copy(deep=True)
    c.paths.logs_db = tmp_path / "logs.sqlite"
    c.user_id_hash_salt = "salt"
    return c


@pytest.fixture
def db(cfg):
    return LogDB(cfg)


def thumbs_down(db: LogDB, *, asker="u1", giver="u1", post="p1", channel_type="W") -> int:
    """A logged turn by `asker` and a 👎 on it by `giver`; returns the feedback id."""
    qa_id = db.record_qa(
        user_id=asker, channel_type=channel_type, bot_post_id=post, question="Fråga?", **TURN
    )
    assert qa_id is not None
    return db.record_feedback(bot_post_id=post, user_id=giver, sentiment="negative", emoji="-1")


def stored(cfg, feedback_id: int) -> tuple:
    with sqlite3.connect(cfg.paths.logs_db) as conn:
        return conn.execute(
            "SELECT reason, comment FROM feedback WHERE id = ?", (feedback_id,)
        ).fetchone()


def test_an_old_feedback_table_gains_the_columns(cfg):
    with sqlite3.connect(cfg.paths.logs_db) as conn:
        conn.execute(
            "CREATE TABLE feedback (id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER NOT NULL, "
            "qa_id INTEGER, bot_post_id TEXT NOT NULL, user_id_hash TEXT NOT NULL, "
            "sentiment TEXT NOT NULL, emoji TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT INTO feedback(ts, qa_id, bot_post_id, user_id_hash, sentiment, emoji) "
            "VALUES (1, NULL, 'x', 'h', 'negative', '-1')"
        )
    LogDB(cfg)
    with sqlite3.connect(cfg.paths.logs_db) as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(feedback)")}
        old = conn.execute("SELECT reason, comment FROM feedback").fetchone()
    assert {"reason", "comment"} <= cols
    assert old == (None, None)


def test_reason_and_comment_are_stored(db, cfg):
    fid = thumbs_down(db)
    assert db.set_feedback_reason(
        feedback_id=fid, user_id="u1", reason="outdated", comment="  Gammal regel.  "
    )
    assert stored(cfg, fid) == ("outdated", "Gammal regel.")


def test_an_empty_comment_is_stored_as_null(db, cfg):
    fid = thumbs_down(db)
    assert db.set_feedback_reason(feedback_id=fid, user_id="u1", reason="wrong", comment="   ")
    assert stored(cfg, fid) == ("wrong", None)


def test_an_opted_out_asker_keeps_the_reason_but_not_the_comment(db, cfg):
    fid = thumbs_down(db)
    db.set_opt_out("u1", True)  # turned off after the answer was logged
    assert db.set_feedback_reason(feedback_id=fid, user_id="u1", reason="wrong", comment="Text")
    assert stored(cfg, fid) == ("wrong", None)


def test_only_the_giver_can_set_a_reason_and_only_on_a_thumbs_down(db, cfg):
    fid = thumbs_down(db)
    assert not db.set_feedback_reason(feedback_id=fid, user_id="someone", reason="wrong")
    up = db.record_feedback(bot_post_id="p1", user_id="u1", sentiment="positive", emoji="+1")
    assert not db.set_feedback_reason(feedback_id=up, user_id="u1", reason="wrong")
    assert stored(cfg, fid) == (None, None)
    with pytest.raises(ValueError):
        db.set_feedback_reason(feedback_id=fid, user_id="u1", reason="rude")


def test_reason_counts_per_reason_and_channel(db):
    for post, reason in (("w1", "wrong"), ("w2", "wrong"), ("w3", "outdated")):
        fid = thumbs_down(db, post=post)
        db.set_feedback_reason(feedback_id=fid, user_id="u1", reason=reason)
    thumbs_down(db, post="m1", channel_type="D")  # Mattermost: never a reason

    assert db.feedback_reason_counts() == [
        {"reason": "wrong", "n": 2},
        {"reason": None, "n": 1},
        {"reason": "outdated", "n": 1},
    ]
    assert db.feedback_reason_counts(channel="mm") == [{"reason": None, "n": 1}]
    assert {r["reason"] for r in db.feedback_reason_counts(channel="web")} == {
        "wrong",
        "outdated",
    }


def test_cli_prints_reasons_and_comments_only_on_request(db, cfg, monkeypatch):
    monkeypatch.setattr(stats, "get_config", lambda: cfg)
    fid = thumbs_down(db)
    db.set_feedback_reason(feedback_id=fid, user_id="u1", reason="incomplete", comment="[red]x")

    out = CliRunner().invoke(stats.main, [], catch_exceptions=False).output
    assert "👎 by reason" in out and "incomplete" in out
    assert "[red]x" not in out

    out = CliRunner().invoke(stats.main, ["--comments"], catch_exceptions=False).output
    assert "[red]x" in out  # printed as text, not read as rich markup


# --- web ---


@pytest.fixture
def web_cfg(cfg, tmp_path, monkeypatch):
    monkeypatch.setenv("WEB_ACCESS_TOKEN", "tok")
    cfg.web.auth_enabled = True
    cfg.web.users_file = str(tmp_path / "web_users")
    pw = hash_password("pw")
    (tmp_path / "web_users").write_text(f"alice:{pw}:admin\nbob:{pw}\n")
    return cfg


def _client(cfg, user: str) -> TestClient:
    client = TestClient(create_app(cfg))
    client.get("/api/health?access=tok")
    client.headers["Authorization"] = "Basic " + base64.b64encode(f"{user}:pw".encode()).decode()
    return client


def test_web_thumbs_down_then_reason(web_cfg):
    db = LogDB(web_cfg)
    qa_id = db.record_qa(
        user_id="basic:bob", channel_type="W", bot_post_id=None, question="Fråga?", **TURN
    )
    bob = _client(web_cfg, "bob")
    resp = bob.post("/api/feedback", json={"qa_id": qa_id, "sentiment": "negative"})
    fid = resp.json()["feedback_id"]

    reason = "/api/feedback/reason"
    assert bob.post(reason, json={"feedback_id": fid, "reason": "rude"}).status_code == 400
    too_long = {"feedback_id": fid, "reason": "other", "comment": "x" * 1001}
    assert bob.post(reason, json=too_long).status_code == 400
    alice = _client(web_cfg, "alice")
    assert alice.post(reason, json={"feedback_id": fid, "reason": "wrong"}).status_code == 404

    ok = {"feedback_id": fid, "reason": "misunderstood", "comment": "Jag menade CTFYS."}
    assert bob.post(reason, json=ok).status_code == 200
    assert stored(web_cfg, fid) == ("misunderstood", "Jag menade CTFYS.")

    page = bob.get("/stats").text
    assert 'data-i18n="feedback.reason.misunderstood"' in page
    assert "Jag menade CTFYS." not in page  # comments stay off the web


def test_reason_list_matches_the_frontend():
    from pathlib import Path

    js = (Path(__file__).parents[1] / "src/student_bot/web/static/app.js").read_text()
    i18n = (Path(__file__).parents[1] / "src/student_bot/web/static/i18n.js").read_text()
    listed = ", ".join(f'"{r}"' for r in FEEDBACK_REASONS)
    assert f"const FEEDBACK_REASONS = [{listed}];" in js
    for r in FEEDBACK_REASONS:
        assert i18n.count(f'"feedback.reason.{r}"') == 2  # sv and en
