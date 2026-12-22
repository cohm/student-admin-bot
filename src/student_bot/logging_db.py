"""SQLite-backed Q&A and feedback log.

User IDs are stored as salted SHA-256 hashes. The salt lives in the .env file
and never enters the database, so a leaked DB cannot be reverse-mapped to
Mattermost user IDs without it.

Two privacy primitives the bot relies on:
- `disclosed`     — has this user been shown the GDPR notice?
- `logging_opt_out` — has this user asked us to stop logging their content?

When a user has opted out, qa_log writes are skipped and only an anonymous
counter row is recorded so analytics can still see *that* a question
happened (without its content).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import sqlite3
import statistics
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from typing import Any

from student_bot.config import Config


SCHEMA = """
CREATE TABLE IF NOT EXISTS qa_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts INTEGER NOT NULL,
    user_id_hash TEXT NOT NULL,
    channel_type TEXT NOT NULL,
    channel_id TEXT,
    bot_post_id TEXT,
    root_id TEXT,
    question TEXT NOT NULL,
    lang TEXT NOT NULL,
    retrieved_chunk_ids TEXT NOT NULL,
    rerank_top1 REAL NOT NULL,
    rerank_meanK REAL NOT NULL,
    distinct_sources INTEGER NOT NULL,
    gate_pass INTEGER NOT NULL,
    gate_reason TEXT NOT NULL,
    answer TEXT NOT NULL,
    latency_ms INTEGER NOT NULL,
    topic TEXT,
    topic_confidence REAL
);
CREATE INDEX IF NOT EXISTS idx_qa_log_user ON qa_log(user_id_hash);
CREATE INDEX IF NOT EXISTS idx_qa_log_botpost ON qa_log(bot_post_id);
CREATE INDEX IF NOT EXISTS idx_qa_log_ts ON qa_log(ts);
CREATE INDEX IF NOT EXISTS idx_qa_log_topic ON qa_log(topic);

CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts INTEGER NOT NULL,
    qa_id INTEGER,
    bot_post_id TEXT NOT NULL,
    user_id_hash TEXT NOT NULL,
    sentiment TEXT NOT NULL,
    emoji TEXT NOT NULL,
    FOREIGN KEY (qa_id) REFERENCES qa_log(id)
);
CREATE INDEX IF NOT EXISTS idx_feedback_botpost ON feedback(bot_post_id);
CREATE INDEX IF NOT EXISTS idx_feedback_qa ON feedback(qa_id);

CREATE TABLE IF NOT EXISTS disclosed (
    user_id_hash TEXT PRIMARY KEY,
    ts INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS logging_opt_out (
    user_id_hash TEXT PRIMARY KEY,
    ts INTEGER NOT NULL
);

-- Counter for opted-out users so analytics still see traffic volume even
-- when content is not stored.
CREATE TABLE IF NOT EXISTS anon_counter (
    bucket_ts INTEGER NOT NULL,   -- floor(ts / 3600) * 3600
    lang TEXT NOT NULL,
    gate_pass INTEGER NOT NULL,
    n INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (bucket_ts, lang, gate_pass)
);

-- Heavyweight per-turn diagnostic payload (retrieval candidates with
-- snippets, gate detail, full LLM message list, per-stage timings).
-- Written only when the user opted into the "Learn more about how this
-- chatbot works" toggle. Capped per user_id_hash by oldest-first eviction
-- on insert; see record_qa_debug.
CREATE TABLE IF NOT EXISTS qa_debug (
    qa_id INTEGER PRIMARY KEY,
    user_id_hash TEXT NOT NULL,
    ts INTEGER NOT NULL,
    size_bytes INTEGER NOT NULL,
    payload BLOB NOT NULL,
    FOREIGN KEY (qa_id) REFERENCES qa_log(id)
);
CREATE INDEX IF NOT EXISTS idx_qa_debug_user_ts ON qa_debug(user_id_hash, ts);
"""


# Migrations applied on startup. Idempotent — uses PRAGMA table_info checks.
MIGRATIONS: list[tuple[str, str]] = [
    ("qa_log.topic", "ALTER TABLE qa_log ADD COLUMN topic TEXT"),
    ("qa_log.topic_confidence", "ALTER TABLE qa_log ADD COLUMN topic_confidence REAL"),
    # Original `question` stays the user's typed text (for analytics).
    # `question_expanded` captures the post-jargon-expansion query that was
    # actually fed to retrieval. Useful for debugging "why did this query miss?"
    ("qa_log.question_expanded", "ALTER TABLE qa_log ADD COLUMN question_expanded TEXT"),
    # Comma-separated list of jargon term keys hit by this query.
    ("qa_log.jargon_hits", "ALTER TABLE qa_log ADD COLUMN jargon_hits TEXT"),
    # Coarse token estimates (chars/4) captured at answer time. Historical
    # rows may stay NULL until backfilled by scripts/backfill_tokens.py.
    ("qa_log.prompt_tokens", "ALTER TABLE qa_log ADD COLUMN prompt_tokens INTEGER"),
    ("qa_log.gen_tokens", "ALTER TABLE qa_log ADD COLUMN gen_tokens INTEGER"),
    # Per-request streaming metrics: time-to-first-token and tokens/sec during
    # generation. Pipeline already computes these; previously dropped at write.
    ("qa_log.ttft_ms", "ALTER TABLE qa_log ADD COLUMN ttft_ms INTEGER"),
    ("qa_log.gen_tps", "ALTER TABLE qa_log ADD COLUMN gen_tps REAL"),
    # Ollama model that produced this answer. Stored as the configured model
    # tag so future histograms can split by model.
    ("qa_log.llm_model", "ALTER TABLE qa_log ADD COLUMN llm_model TEXT"),
    # Per-stage wall-clock breakdown (issue #19). `chroma_ms` is the dense
    # retrieval call; `rerank_ms` is the cross-encoder pass; `llm_ms` covers
    # prompt submit to stream end; `classify_ms` is the post-stream async
    # topic classifier. All nullable — old rows stay NULL, new rows fill
    # in. Used by the admin /stats histograms.
    ("qa_log.chroma_ms", "ALTER TABLE qa_log ADD COLUMN chroma_ms INTEGER"),
    ("qa_log.rerank_ms", "ALTER TABLE qa_log ADD COLUMN rerank_ms INTEGER"),
    ("qa_log.llm_ms", "ALTER TABLE qa_log ADD COLUMN llm_ms INTEGER"),
    ("qa_log.classify_ms", "ALTER TABLE qa_log ADD COLUMN classify_ms INTEGER"),
    # Per-request host RSS at end of turn, in mebibytes. Cheap psutil call;
    # the time series across this column is the OOM-watch feed for #19.
    ("qa_log.rss_mb", "ALTER TABLE qa_log ADD COLUMN rss_mb INTEGER"),
    # System One topic classifier in ghost mode (bot/topic_shadow.py): the
    # label it chose, its per-topic probabilities as JSON, the call's
    # wall-clock, the model name, and a short reason when the call failed.
    # NULL when the feature is off, when the turn was not logged, or when
    # the call never finished (restart mid-call, store failure). The
    # confidence is the endpoint's own 0-1 score (an entropy measure per the
    # System One contract), not the 1.0/0.5/0.0 parse heuristic in
    # `topic_confidence`; a failed chat-model call is stored as topic "other"
    # with confidence 0.0, so compare the two labels only where
    # topic_confidence > 0.
    ("qa_log.shadow_topic", "ALTER TABLE qa_log ADD COLUMN shadow_topic TEXT"),
    (
        "qa_log.shadow_topic_confidence",
        "ALTER TABLE qa_log ADD COLUMN shadow_topic_confidence REAL",
    ),
    ("qa_log.shadow_topic_probs", "ALTER TABLE qa_log ADD COLUMN shadow_topic_probs TEXT"),
    ("qa_log.shadow_topic_ms", "ALTER TABLE qa_log ADD COLUMN shadow_topic_ms INTEGER"),
    ("qa_log.shadow_topic_model", "ALTER TABLE qa_log ADD COLUMN shadow_topic_model TEXT"),
    ("qa_log.shadow_topic_error", "ALTER TABLE qa_log ADD COLUMN shadow_topic_error TEXT"),
    # The admission round a programme's study plan was picked by (#165): the
    # term or year used (or the one assumed), where it came from — "stated"
    # (typed in this message), "picker" (the web year picker), "memory" (typed
    # earlier in the thread), "assumed" (the newest round, since #161) — and 1
    # on a reply that only states a round, to an answer that assumed one. NULL
    # when no study plan was picked, and on rows from before the migration.
    ("qa_log.admission_term", "ALTER TABLE qa_log ADD COLUMN admission_term TEXT"),
    ("qa_log.admission_term_source", "ALTER TABLE qa_log ADD COLUMN admission_term_source TEXT"),
    ("qa_log.assumed_round_reply", "ALTER TABLE qa_log ADD COLUMN assumed_round_reply INTEGER"),
    # 1 when the answer rests on that round's study plan, 0 when it cites
    # only the corpus or nothing was answered: the plan was fetched but not
    # used. NULL with no round. The round and source are logged either way.
    (
        "qa_log.admission_term_in_answer",
        "ALTER TABLE qa_log ADD COLUMN admission_term_in_answer INTEGER",
    ),
    # Why a 👎 was given (#177): one of FEEDBACK_REASONS, plus an optional
    # free-text comment. Web only; Mattermost has reactions and nothing else.
    # The comment is stored verbatim, like qa_log.question, and is dropped
    # (the reason kept) when the asker has opted out of logging.
    ("feedback.reason", "ALTER TABLE feedback ADD COLUMN reason TEXT"),
    ("feedback.comment", "ALTER TABLE feedback ADD COLUMN comment TEXT"),
]

# The reasons a student can pick after a 👎, in the order the web UI shows
# them. Labels live in i18n.js under `feedback.reason.<code>`.
FEEDBACK_REASONS: tuple[str, ...] = ("wrong", "incomplete", "misunderstood", "outdated", "other")

# Longest comment the web endpoint accepts.
FEEDBACK_COMMENT_MAX = 1000


def _column_exists(conn, table: str, column: str) -> bool:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return any(r[1] == column for r in rows)


class LogDB:
    def __init__(self, cfg: Config):
        self.path: Path = cfg.absolute(cfg.paths.logs_db)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.salt = (cfg.user_id_hash_salt or "").encode("utf-8")
        if not self.salt:
            self.salt = b"unsalted-cli-only"
        self.debug_cap_bytes: int = int(cfg.web.debug_max_bytes_per_user)
        self._lock = Lock()
        with self._connect() as conn:
            conn.executescript(SCHEMA)
            for spec, sql in MIGRATIONS:
                table, column = spec.split(".")
                if not _column_exists(conn, table, column):
                    conn.execute(sql)
            # One-shot backfill: pre-existing rows have no llm_model. Issue
            # #58 notes only one LLM had ever been in production at the time
            # of backfill, so filling NULL rows with the currently-active
            # model is the best estimate available. This is a no-op once
            # every row has a value.
            try:
                current_model = cfg.active_model().identifier
            except Exception:
                current_model = ""
            if current_model:
                conn.execute(
                    "UPDATE qa_log SET llm_model = ? WHERE llm_model IS NULL",
                    (current_model,),
                )
            conn.commit()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.path))
        try:
            yield conn
        finally:
            conn.close()

    def hash_user(self, user_id: str) -> str:
        h = hashlib.sha256()
        h.update(self.salt)
        h.update(b"\0")
        h.update(user_id.encode("utf-8"))
        return h.hexdigest()

    # --- disclosure ---

    def has_disclosed(self, user_id: str) -> bool:
        uid = self.hash_user(user_id)
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT 1 FROM disclosed WHERE user_id_hash = ?", (uid,)).fetchone()
        return row is not None

    def mark_disclosed(self, user_id: str) -> None:
        uid = self.hash_user(user_id)
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO disclosed(user_id_hash, ts) VALUES (?, ?)",
                (uid, int(time.time())),
            )
            conn.commit()

    # --- opt-out ---

    def is_opted_out(self, user_id: str) -> bool:
        uid = self.hash_user(user_id)
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM logging_opt_out WHERE user_id_hash = ?", (uid,)
            ).fetchone()
        return row is not None

    def set_opt_out(self, user_id: str, opted_out: bool) -> None:
        uid = self.hash_user(user_id)
        with self._lock, self._connect() as conn:
            if opted_out:
                conn.execute(
                    "INSERT OR REPLACE INTO logging_opt_out(user_id_hash, ts) VALUES (?, ?)",
                    (uid, int(time.time())),
                )
            else:
                conn.execute("DELETE FROM logging_opt_out WHERE user_id_hash = ?", (uid,))
            conn.commit()

    def record_anon(self, lang: str, gate_pass: bool) -> None:
        bucket = (int(time.time()) // 3600) * 3600
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO anon_counter(bucket_ts, lang, gate_pass, n)
                VALUES (?, ?, ?, 1)
                ON CONFLICT(bucket_ts, lang, gate_pass)
                DO UPDATE SET n = n + 1
                """,
                (bucket, lang, 1 if gate_pass else 0),
            )
            conn.commit()

    # --- qa_log ---

    def record_qa(
        self,
        *,
        user_id: str,
        channel_type: str,
        channel_id: str | None,
        bot_post_id: str | None,
        root_id: str | None,
        question: str,
        lang: str,
        retrieved_chunk_ids: list[str],
        rerank_top1: float,
        rerank_meanK: float,
        distinct_sources: int,
        gate_pass: bool,
        gate_reason: str,
        answer: str,
        latency_ms: int,
        question_expanded: str | None = None,
        jargon_hits: list[str] | None = None,
        prompt_tokens: int | None = None,
        gen_tokens: int | None = None,
        ttft_ms: int | None = None,
        gen_tps: float | None = None,
        llm_model: str | None = None,
        chroma_ms: int | None = None,
        rerank_ms: int | None = None,
        llm_ms: int | None = None,
        classify_ms: int | None = None,
        rss_mb: int | None = None,
        admission_term: str | None = None,
        admission_term_source: str | None = None,
        assumed_round_reply: bool = False,
        admission_term_in_answer: bool | None = None,
    ) -> int | None:
        """Record a Q&A row, or skip (returning None) when the user opted out.

        For opted-out users we still bump the anonymous hourly counter so the
        operator can see request volume without content."""
        if self.is_opted_out(user_id):
            self.record_anon(lang, gate_pass)
            return None

        uid = self.hash_user(user_id)
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO qa_log(
                    ts, user_id_hash, channel_type, channel_id, bot_post_id, root_id,
                    question, lang, retrieved_chunk_ids,
                    rerank_top1, rerank_meanK, distinct_sources,
                    gate_pass, gate_reason, answer, latency_ms,
                    question_expanded, jargon_hits,
                    prompt_tokens, gen_tokens,
                    ttft_ms, gen_tps, llm_model,
                    chroma_ms, rerank_ms, llm_ms, classify_ms, rss_mb,
                    admission_term, admission_term_source, assumed_round_reply,
                    admission_term_in_answer
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                          ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(time.time()),
                    uid,
                    channel_type,
                    channel_id,
                    bot_post_id,
                    root_id,
                    question,
                    lang,
                    json.dumps(retrieved_chunk_ids),
                    rerank_top1,
                    rerank_meanK,
                    distinct_sources,
                    1 if gate_pass else 0,
                    gate_reason,
                    answer,
                    latency_ms,
                    question_expanded,
                    ",".join(jargon_hits or []) if jargon_hits else None,
                    prompt_tokens,
                    gen_tokens,
                    ttft_ms,
                    gen_tps,
                    llm_model,
                    chroma_ms,
                    rerank_ms,
                    llm_ms,
                    classify_ms,
                    rss_mb,
                    admission_term,
                    admission_term_source,
                    1 if assumed_round_reply else 0,
                    None if admission_term_in_answer is None else int(admission_term_in_answer),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def update_topic(
        self,
        qa_id: int,
        topic: str,
        confidence: float,
        *,
        classify_ms: int | None = None,
    ) -> None:
        """Backfill the topic classification (runs async after the answer).

        `classify_ms` is the wall-clock cost of the classifier call; persisting
        it alongside `topic` keeps the per-stage timing complete in qa_log.
        """
        with self._lock, self._connect() as conn:
            if classify_ms is None:
                conn.execute(
                    "UPDATE qa_log SET topic = ?, topic_confidence = ? WHERE id = ?",
                    (topic, confidence, qa_id),
                )
            else:
                conn.execute(
                    "UPDATE qa_log SET topic = ?, topic_confidence = ?, "
                    "classify_ms = ? WHERE id = ?",
                    (topic, confidence, classify_ms, qa_id),
                )
            conn.commit()

    def update_shadow_topic(
        self,
        qa_id: int,
        *,
        topic: str | None,
        confidence: float | None,
        probs: str | None,
        ms: int,
        model: str | None,
        error: str | None,
    ) -> None:
        """Store the System One ghost-mode verdict (runs async after the answer)."""
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE qa_log SET shadow_topic = ?, shadow_topic_confidence = ?, "
                "shadow_topic_probs = ?, shadow_topic_ms = ?, shadow_topic_model = ?, "
                "shadow_topic_error = ? WHERE id = ?",
                (topic, confidence, probs, ms, model, error, qa_id),
            )
            conn.commit()

    def lookup_qa_by_bot_post(self, bot_post_id: str) -> int | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT id FROM qa_log WHERE bot_post_id = ? LIMIT 1", (bot_post_id,)
            ).fetchone()
        return int(row[0]) if row else None

    # --- qa_debug (heavy diagnostic payload, opt-in per turn) ---

    def record_qa_debug(self, *, qa_id: int, user_id: str, payload: dict[str, Any]) -> bool:
        """Persist a gzipped JSON debug payload for one turn.

        Returns True if written, False if skipped (e.g., single payload
        larger than the configured per-user cap). Eviction is oldest-first
        within the same user_id_hash, performed inside the insert transaction
        so the cap is never exceeded between concurrent writes for one user.

        Caller is responsible for not invoking this for opted-out users
        (record_qa would have returned None — no qa_id to attach to).
        """
        uid = self.hash_user(user_id)
        blob = gzip.compress(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
        size = len(blob)
        cap = self.debug_cap_bytes
        # Single payload exceeds the entire cap — nothing we can do.
        if size > cap:
            return False
        ts = int(time.time())
        with self._lock, self._connect() as conn:
            current = conn.execute(
                "SELECT COALESCE(SUM(size_bytes), 0) FROM qa_debug WHERE user_id_hash = ?",
                (uid,),
            ).fetchone()[0]
            # Evict oldest rows until the new row fits under the cap.
            while current + size > cap:
                row = conn.execute(
                    """
                    SELECT qa_id, size_bytes FROM qa_debug
                    WHERE user_id_hash = ?
                    ORDER BY ts ASC, qa_id ASC
                    LIMIT 1
                    """,
                    (uid,),
                ).fetchone()
                if row is None:
                    break  # defensive; loop condition guaranteed we'd not get here
                conn.execute("DELETE FROM qa_debug WHERE qa_id = ?", (row[0],))
                current -= int(row[1])
            conn.execute(
                """
                INSERT OR REPLACE INTO qa_debug(qa_id, user_id_hash, ts, size_bytes, payload)
                VALUES (?, ?, ?, ?, ?)
                """,
                (qa_id, uid, ts, size, blob),
            )
            conn.commit()
        return True

    def get_qa_debug(self, qa_id: int) -> dict[str, Any] | None:
        """Return {"user_id_hash", "ts", "payload"} for a qa_id, or None.

        The web layer checks ownership against the requesting user's hash
        (or admin flag) before serving the payload.
        """
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT user_id_hash, ts, payload FROM qa_debug WHERE qa_id = ?",
                (qa_id,),
            ).fetchone()
        if row is None:
            return None
        try:
            decoded = json.loads(gzip.decompress(row[2]).decode("utf-8"))
        except (OSError, json.JSONDecodeError):
            # Corrupt row — surface as missing rather than 500.
            return None
        return {"user_id_hash": row[0], "ts": int(row[1]), "payload": decoded}

    def get_qa_turn(self, qa_id: int) -> dict[str, Any] | None:
        """Return {"user_id_hash", "ts", "question", "answer"} for a qa_id, or None.

        The text of one turn, for the admin deep-link from /stats. Unlike
        qa_debug, qa_log has a row for every logged turn, not only those asked
        with "Learn more" on. The web layer applies the same owner-or-admin
        check as for the debug payload.
        """
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT user_id_hash, ts, question, answer FROM qa_log WHERE id = ?",
                (qa_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "user_id_hash": row[0],
            "ts": int(row[1]),
            "question": row[2] or "",
            "answer": row[3] or "",
        }

    # --- feedback ---

    def record_feedback(
        self,
        *,
        bot_post_id: str,
        user_id: str,
        sentiment: str,
        emoji: str,
    ) -> int:
        """Insert one feedback row and return its id (the web UI attaches a
        reason to it afterwards, see set_feedback_reason)."""
        qa_id = self.lookup_qa_by_bot_post(bot_post_id)
        uid = self.hash_user(user_id)
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO feedback(ts, qa_id, bot_post_id, user_id_hash, sentiment, emoji)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (int(time.time()), qa_id, bot_post_id, uid, sentiment, emoji),
            )
            conn.commit()
            return int(cur.lastrowid)

    def set_feedback_reason(
        self,
        *,
        feedback_id: int,
        user_id: str,
        reason: str,
        comment: str | None = None,
    ) -> bool:
        """Attach a reason (and optional comment) to a 👎 row.

        Only a negative row given by the same user is updated; returns False
        otherwise. The comment is dropped, and the reason kept, when the
        person who asked the question has opted out of logging — checked now,
        not when the answer was logged, so turning logging off after the
        answer still keeps the text out. An empty comment is stored as NULL.
        """
        if reason not in FEEDBACK_REASONS:
            raise ValueError(f"unknown feedback reason: {reason!r}")
        uid = self.hash_user(user_id)
        text = (comment or "").strip() or None
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT f.qa_id, q.user_id_hash
                FROM feedback f LEFT JOIN qa_log q ON q.id = f.qa_id
                WHERE f.id = ? AND f.user_id_hash = ? AND f.sentiment = 'negative'
                """,
                (feedback_id, uid),
            ).fetchone()
            if row is None:
                return False
            asker = row[1]
            if text is not None and (
                asker is None
                or conn.execute(
                    "SELECT 1 FROM logging_opt_out WHERE user_id_hash = ?", (asker,)
                ).fetchone()
            ):
                text = None
            conn.execute(
                "UPDATE feedback SET reason = ?, comment = ? WHERE id = ?",
                (reason, text, feedback_id),
            )
            conn.commit()
        return True

    # --- analytics helpers ---

    @staticmethod
    def _channel_clause(channel: str | None) -> tuple[str, tuple]:
        """Return (sql_fragment, params) for filtering qa_log by channel.

        channel: None or 'all' → no filter; 'web' → channel_type = 'W';
        'mm' → channel_type != 'W' (Mattermost rows use D/O/P/G/...).
        Fragment is empty or starts with ' AND '.
        """
        if channel in (None, "all"):
            return "", ()
        if channel == "web":
            return " AND q.channel_type = ?", ("W",)
        if channel == "mm":
            return " AND q.channel_type != ?", ("W",)
        raise ValueError(f"unknown channel filter: {channel!r}")

    def stats_by_topic(self, since_ts: int = 0, channel: str | None = None) -> list[dict]:
        ch_sql, ch_params = self._channel_clause(channel)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT
                    COALESCE(q.topic, 'unclassified') AS topic,
                    COUNT(*) AS n,
                    SUM(CASE WHEN q.gate_pass = 1 THEN 1 ELSE 0 END) AS answered,
                    AVG(q.latency_ms) AS avg_latency_ms,
                    SUM(CASE WHEN f.sentiment = 'positive' THEN 1 ELSE 0 END) AS thumbs_up,
                    SUM(CASE WHEN f.sentiment = 'negative' THEN 1 ELSE 0 END) AS thumbs_down,
                    COUNT(DISTINCT f.id) AS feedback_count
                FROM qa_log q
                LEFT JOIN feedback f ON f.qa_id = q.id
                WHERE q.ts >= ?{ch_sql}
                GROUP BY topic
                ORDER BY n DESC
                """,
                (since_ts, *ch_params),
            ).fetchall()
        return [
            {
                "topic": r[0],
                "n": r[1],
                "answered": r[2],
                "avg_latency_ms": int(r[3] or 0),
                "thumbs_up": r[4] or 0,
                "thumbs_down": r[5] or 0,
                "feedback_count": r[6] or 0,
            }
            for r in rows
        ]

    def feedback_reason_counts(self, since_ts: int = 0, channel: str | None = None) -> list[dict]:
        """👎 rows per reason, most frequent first. `reason` is None for a 👎
        given without a reason (all of them before #177, and Mattermost)."""
        ch_sql, ch_params = self._channel_clause(channel)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT f.reason, COUNT(*) AS n
                FROM feedback f JOIN qa_log q ON q.id = f.qa_id
                WHERE f.sentiment = 'negative' AND q.ts >= ?{ch_sql}
                GROUP BY f.reason
                ORDER BY n DESC, f.reason
                """,
                (since_ts, *ch_params),
            ).fetchall()
        return [{"reason": r[0], "n": int(r[1])} for r in rows]

    def recent_feedback_comments(self, since_ts: int = 0, limit: int = 50) -> list[dict]:
        """Latest 👎 comments with their question, newest first. For the
        operator's CLI only: comments are free text and are not shown on the
        web /stats page."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT f.qa_id, f.ts, f.reason, f.comment, q.question
                FROM feedback f LEFT JOIN qa_log q ON q.id = f.qa_id
                WHERE f.comment IS NOT NULL AND f.ts >= ?
                ORDER BY f.ts DESC, f.id DESC
                LIMIT ?
                """,
                (since_ts, int(limit)),
            ).fetchall()
        return [
            {
                "qa_id": r[0],
                "ts": int(r[1]),
                "reason": r[2],
                "comment": r[3],
                "question": r[4] or "",
            }
            for r in rows
        ]

    # Every source the admission_term_source column can hold, in report order.
    ADMISSION_SOURCES: tuple[str, ...] = ("stated", "picker", "memory", "assumed")

    def admission_source_stats(self, since_ts: int = 0, channel: str | None = None) -> dict:
        """Where the admission round of routed turns came from (#165).

        `by_source` counts the turns whose answer rests on the round's study
        plan, per source, all four present (zero when none). `unused` counts
        the turns that fetched a plan the answer did not use (it cites only the
        corpus, or nothing was answered), whatever the source. `replies` counts
        replies that only state a round, to an answer that assumed one: a
        student correcting the assumption, or confirming it. `assumed` is the
        denominator for that rate. Rows from before the migration have no
        source and are not counted.
        """
        ch_sql, ch_params = self._channel_clause(channel)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT q.admission_term_source, COALESCE(q.admission_term_in_answer, 0), COUNT(*)
                FROM qa_log q
                WHERE q.ts >= ? AND q.admission_term_source IS NOT NULL{ch_sql}
                GROUP BY q.admission_term_source, COALESCE(q.admission_term_in_answer, 0)
                """,
                (since_ts, *ch_params),
            ).fetchall()
            replies = conn.execute(
                f"SELECT COUNT(*) FROM qa_log q "
                f"WHERE q.ts >= ? AND q.assumed_round_reply = 1{ch_sql}",
                (since_ts, *ch_params),
            ).fetchone()[0]
        counts = {src: 0 for src in self.ADMISSION_SOURCES}
        unused = 0
        for src, in_answer, n in rows:
            if in_answer:
                counts[src] = counts.get(src, 0) + int(n)
            else:
                unused += int(n)
        return {
            "by_source": counts,
            "total": sum(counts.values()),
            "unused": unused,
            "assumed": counts["assumed"],
            "replies": int(replies or 0),
        }

    # Agreement is reported per band of the System One confidence, to see
    # whether a low score predicts a disagreement. [low, high).
    SHADOW_CONF_BANDS: tuple[tuple[str, float, float], ...] = (
        ("≥ 0.9", 0.9, float("inf")),
        ("0.7–0.9", 0.7, 0.9),
        ("0.5–0.7", 0.5, 0.7),
        ("< 0.5", float("-inf"), 0.5),
    )

    def shadow_topic_stats(self, since_ts: int = 0, channel: str | None = None) -> dict | None:
        """The System One ghost mode against the chat model's topic, or None
        when no row in range has a shadow result or reason.

        Agreement counts only rows whose chat-model call succeeded
        (`topic_confidence > 0`; a failed call is stored as "other" / 0.0).
        Latency compares rows logged before the first shadow row in range
        with rows from it on: the shadow call runs after a turn's answer, so
        any GPU contention shows up in later turns, not in its own row.
        """
        ch_sql, ch_params = self._channel_clause(channel)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT q.id, q.ts, q.topic, q.topic_confidence, q.shadow_topic,
                       q.shadow_topic_confidence, q.shadow_topic_ms,
                       q.shadow_topic_error, q.ttft_ms, q.llm_ms
                FROM qa_log q WHERE q.ts >= ?{ch_sql} ORDER BY q.id
                """,
                (since_ts, *ch_params),
            ).fetchall()
        tried = [r for r in rows if r[4] is not None or r[7] is not None]
        if not tried:
            return None
        first_id, first_ts = tried[0][0], tried[0][1]
        after = [r for r in rows if r[0] >= first_id]
        before = [r for r in rows if r[0] < first_id]
        classified = [r for r in tried if r[4] is not None]
        comparable = [r for r in classified if (r[3] or 0) > 0]

        errors: dict[str, int] = {}
        for r in tried:
            if r[7] is not None:
                errors[r[7]] = errors.get(r[7], 0) + 1

        def band(label: str, members: list) -> dict:
            return {"band": label, "n": len(members), "agree": sum(r[2] == r[4] for r in members)}

        bands = [
            band(label, [r for r in comparable if r[5] is not None and low <= r[5] < high])
            for label, low, high in self.SHADOW_CONF_BANDS
        ]
        if no_conf := [r for r in comparable if r[5] is None]:
            bands.append(band("none", no_conf))

        pairs: dict[tuple[str, str], int] = {}
        for r in comparable:
            if r[2] != r[4]:
                pairs[(r[2], r[4])] = pairs.get((r[2], r[4]), 0) + 1
        disagreements = [
            {"topic": t, "shadow_topic": s, "n": n}
            for (t, s), n in sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0]))
        ]

        def median(values: list) -> int | None:
            vals = sorted(v for v in values if v is not None)
            return int(statistics.median(vals)) if vals else None

        def count(values: list) -> int:
            return sum(v is not None for v in values)

        latency = {}
        for col, idx in (("ttft_ms", 8), ("llm_ms", 9)):
            b = [r[idx] for r in before]
            a = [r[idx] for r in after]
            latency[col] = {
                "before_median": median(b),
                "before_n": count(b),
                "after_median": median(a),
                "after_n": count(a),
            }

        ms = sorted(r[6] for r in classified if r[6] is not None)
        return {
            "first_id": first_id,
            "first_ts": first_ts,
            "attempted": len(tried),
            "classified": len(classified),
            # From the first shadow row on, rows with neither a result nor a
            # reason: a call that never finished, or the feature switched off.
            "unwritten": len(after) - len(tried),
            "errors": dict(sorted(errors.items(), key=lambda kv: (-kv[1], kv[0]))),
            "ms_median": median(ms),
            "ms_p95": ms[min(len(ms) - 1, int(0.95 * len(ms)))] if ms else None,
            "ms_max": ms[-1] if ms else None,
            "comparable": len(comparable),
            "agree": sum(r[2] == r[4] for r in comparable),
            "bands": bands,
            "disagreements": disagreements,
            "latency": latency,
        }

    def overall_counts(self, since_ts: int = 0, channel: str | None = None) -> dict:
        ch_sql, ch_params = self._channel_clause(channel)
        # `q.` alias is required by _channel_clause but the inner query has no
        # join, so we alias the table.
        with self._lock, self._connect() as conn:
            r = conn.execute(
                f"""
                SELECT
                    COUNT(*),
                    SUM(CASE WHEN gate_pass = 1 THEN 1 ELSE 0 END),
                    AVG(latency_ms)
                FROM qa_log q WHERE q.ts >= ?{ch_sql}
                """,
                (since_ts, *ch_params),
            ).fetchone()
            # anon_counter has no channel column — only show its total when
            # the user is viewing unfiltered stats.
            if channel in (None, "all"):
                anon = conn.execute(
                    "SELECT COALESCE(SUM(n), 0) FROM anon_counter WHERE bucket_ts >= ?",
                    (since_ts,),
                ).fetchone()[0]
            else:
                anon = 0
        return {
            "logged": int(r[0] or 0),
            "answered": int(r[1] or 0),
            "avg_latency_ms": int(r[2] or 0),
            "anon": int(anon),
        }

    def series_buckets(
        self,
        since_ts: int,
        bucket_seconds: int,
        channel: str | None = None,
    ) -> list[dict]:
        """Group qa_log into fixed-width time buckets for the stats page chart.

        Returns one dict per bucket present in the window, sorted ascending by
        timestamp. Buckets with zero rows are omitted; the front-end fills gaps.
        Token columns coalesce NULL → 0 so old (pre-migration) rows count as
        zero-token rather than breaking the SUM. `channel` filters to web-only
        or Mattermost-only rows.
        """
        if bucket_seconds <= 0:
            raise ValueError("bucket_seconds must be positive")
        ch_sql, ch_params = self._channel_clause(channel)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT
                    (q.ts / ?) * ?                                AS bucket_ts,
                    COUNT(*)                                      AS n,
                    SUM(CASE WHEN q.gate_pass = 1 THEN 1 ELSE 0 END) AS n_answered,
                    -- Non-answered turns are split into three semantically
                    -- distinct categories so the requests chart can tell
                    -- "bot didn't have the info" apart from "user hit a
                    -- limit" and "bot asked back for clarification".
                    SUM(CASE WHEN q.gate_pass = 0
                              AND q.gate_reason = 'programme_clarification'
                             THEN 1 ELSE 0 END) AS n_clarification,
                    SUM(CASE WHEN q.gate_pass = 0
                              AND q.gate_reason IN ('input_too_long', 'rate_limited')
                             THEN 1 ELSE 0 END) AS n_guardrail,
                    SUM(CASE WHEN q.gate_pass = 0
                              AND q.gate_reason NOT IN (
                                  'programme_clarification',
                                  'input_too_long',
                                  'rate_limited'
                              )
                             THEN 1 ELSE 0 END) AS n_off_topic,
                    SUM(COALESCE(q.prompt_tokens, 0))             AS prompt_tokens,
                    SUM(COALESCE(q.gen_tokens, 0))                AS gen_tokens,
                    SUM(CASE WHEN f.sentiment = 'positive' THEN 1 ELSE 0 END) AS thumbs_up,
                    SUM(CASE WHEN f.sentiment = 'negative' THEN 1 ELSE 0 END) AS thumbs_down,
                    -- One Mattermost post can receive reactions from multiple
                    -- users, so a single answered qa can have many feedback
                    -- rows. The pos/total and neg/total views need a [0,1]
                    -- numerator, so we also report DISTINCT qa rows reacted
                    -- to with the given sentiment. (`thumbs_up` / `thumbs_down`
                    -- stay raw so the pos/(pos+neg) ratio still reflects
                    -- reaction weight, not just answer count.)
                    COUNT(DISTINCT CASE WHEN f.sentiment = 'positive' THEN q.id END) AS qa_with_positive,
                    COUNT(DISTINCT CASE WHEN f.sentiment = 'negative' THEN q.id END) AS qa_with_negative
                FROM qa_log q
                LEFT JOIN feedback f ON f.qa_id = q.id
                WHERE q.ts >= ?{ch_sql}
                GROUP BY bucket_ts
                ORDER BY bucket_ts ASC
                """,
                (bucket_seconds, bucket_seconds, since_ts, *ch_params),
            ).fetchall()
        return [
            {
                "bucket_ts": int(r[0]),
                "n": int(r[1] or 0),
                "n_answered": int(r[2] or 0),
                "n_clarification": int(r[3] or 0),
                "n_guardrail": int(r[4] or 0),
                "n_off_topic": int(r[5] or 0),
                "prompt_tokens": int(r[6] or 0),
                "gen_tokens": int(r[7] or 0),
                "thumbs_up": int(r[8] or 0),
                "thumbs_down": int(r[9] or 0),
                "qa_with_positive": int(r[10] or 0),
                "qa_with_negative": int(r[11] or 0),
            }
            for r in rows
        ]

    def series_rows(
        self,
        since_ts: int,
        channel: str | None = None,
    ) -> list[dict]:
        """Per-row metrics for the stats-page histograms.

        Only returns gate_pass=1 rows because refused turns have no
        prompt/gen token counts and no streaming metrics — including them
        would just inject a NULL/zero spike at the histogram's left edge.
        Caller (JS) bins these client-side over 50 fixed-width bins.

        Includes the per-stage timings and process RSS added for #19; these
        stay NULL on pre-migration rows and the front-end skips nulls when
        binning, so older data degrades gracefully.
        """
        ch_sql, ch_params = self._channel_clause(channel)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT
                    q.ts,
                    q.prompt_tokens,
                    q.gen_tokens,
                    q.ttft_ms,
                    q.gen_tps,
                    q.llm_model,
                    q.chroma_ms,
                    q.rerank_ms,
                    q.llm_ms,
                    q.rss_mb
                FROM qa_log q
                WHERE q.ts >= ? AND q.gate_pass = 1{ch_sql}
                ORDER BY q.ts ASC
                """,
                (since_ts, *ch_params),
            ).fetchall()
        return [
            {
                "ts": int(r[0]),
                "prompt_tokens": int(r[1]) if r[1] is not None else None,
                "gen_tokens": int(r[2]) if r[2] is not None else None,
                "ttft_ms": int(r[3]) if r[3] is not None else None,
                "gen_tps": float(r[4]) if r[4] is not None else None,
                "llm_model": r[5],
                "chroma_ms": int(r[6]) if r[6] is not None else None,
                "rerank_ms": int(r[7]) if r[7] is not None else None,
                "llm_ms": int(r[8]) if r[8] is not None else None,
                "rss_mb": int(r[9]) if r[9] is not None else None,
            }
            for r in rows
        ]

    def recent_turns_for_user(
        self,
        user_id_hashes: list[str],
        limit: int = 20,
    ) -> list[dict]:
        """Most recent qa_log rows across one user's user_id_hashes.

        Powers the admin /stats inspector widget: pick a user → see their
        last N turns → click one → open the debug panel for that qa_id.
        Returns a thin row shape; the heavy debug payload is fetched
        separately via /api/debug/{qa_id}.
        """
        if not user_id_hashes:
            return []
        placeholders = ",".join("?" * len(user_id_hashes))
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT id, ts, question, lang, gate_pass, gate_reason
                FROM qa_log
                WHERE user_id_hash IN ({placeholders})
                ORDER BY ts DESC, id DESC
                LIMIT ?
                """,
                (*user_id_hashes, int(limit)),
            ).fetchall()
        return [
            {
                "qa_id": int(r[0]),
                "ts": int(r[1]),
                "question": r[2] or "",
                "lang": r[3] or "",
                "gate_pass": bool(r[4]),
                "gate_reason": r[5] or "",
            }
            for r in rows
        ]

    def activity_for_users(self, user_id_hashes: list[str], since_ts: int = 0) -> dict[str, dict]:
        """Return {hash: {n_qa, last_ts}} for hashes with any qa_log rows.

        Hashes with no activity in the window are omitted. Used by the stats
        page to show which registered web users have actually used the bot.
        """
        if not user_id_hashes:
            return {}
        placeholders = ",".join("?" * len(user_id_hashes))
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT user_id_hash, COUNT(*), MAX(ts)
                FROM qa_log
                WHERE ts >= ? AND user_id_hash IN ({placeholders})
                GROUP BY user_id_hash
                """,
                (since_ts, *user_id_hashes),
            ).fetchall()
        return {r[0]: {"n_qa": int(r[1] or 0), "last_ts": int(r[2] or 0)} for r in rows}


__all__ = ["FEEDBACK_COMMENT_MAX", "FEEDBACK_REASONS", "LogDB"]
