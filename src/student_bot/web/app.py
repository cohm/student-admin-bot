"""FastAPI web app: chat UI, corpus file server, stats page.

By default binds to 127.0.0.1 (localhost-only). To expose externally:
    WEB_BIND_HOST=0.0.0.0 WEB_AUTH_ENABLED=true \\
    WEB_ACCESS_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')" \\
    student-bot-web

When auth is enabled, two factors are required:
1. The visit URL must include `?access=<WEB_ACCESS_TOKEN>` (capability URL).
2. Each request must carry HTTP Basic Auth credentials from `data/web_users`.
   Add a user with `student-bot-mkuser <username>`.
"""

from __future__ import annotations

import asyncio
import html
import json
import logging
import os
import re
import secrets
import subprocess
import threading
import time
from pathlib import Path

import click
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, field_validator
from rich.logging import RichHandler
from starlette.middleware.sessions import SessionMiddleware

from student_bot.bot.citations import (
    build_doc_url,
    confidence_badge,
    format_source_display_label,
)
from student_bot.bot.memory import ConversationMemory
from student_bot.bot.pipeline import answer, remember_turn, turn_priors
from student_bot.bot.topic_shadow import refusal, submit_shadow_topic
from student_bot.bot.topics import classify, load_topics, text_to_classify
from student_bot.bot.web_retrieval import (
    is_multi_program_clarification_assistant_message,
    is_programme_clarification_assistant_message,
)
from student_bot.config import Config, get_config
from student_bot.jargon import Jargon, _nfc_lower, _read_json, _write_json
from student_bot.logging_db import FEEDBACK_COMMENT_MAX, FEEDBACK_REASONS, LogDB
from student_bot.version import get_version
from student_bot.web.auth import list_usernames, require_access
from student_bot.web.md_render import render_file
from student_bot.web.sso_routes import sso_router

log = logging.getLogger("student_bot.web")


def _mask_secret(value: str, *, keep: int = 6) -> str:
    """Return a log-safe rendering of a token-like secret.

    Shows the first `keep` characters followed by an ellipsis when the value
    is long enough to be a real secret. Operators can recognise *which*
    token is configured (matching `.env`) without leaking enough to hijack
    a session. Empty / short values are surfaced as `<unset>` /
    `<short>` so an accidental log line still shows that something's wrong
    without revealing the actual value.
    """
    if not value:
        return "<unset>"
    if len(value) <= keep:
        return "<short>"
    return f"{value[:keep]}…"


class _RedactAccessTokenAccessLog(logging.Filter):
    """Mask `?access=<token>` in uvicorn access-log records.

    When a user follows the capability URL `?access=<WEB_ACCESS_TOKEN>`,
    uvicorn writes the full request line — including the token — to its
    access log. Mask it so logs and log shipments can't be used to hijack a
    session. Applied unconditionally; there's no operator benefit to seeing
    the full token in the access log.

    The redaction happens *inside* `record.args` rather than by collapsing
    msg+args into a pre-formatted string. uvicorn's `AccessFormatter`
    unpacks exactly five values from `record.args`:

        (client_addr, method, full_path, http_version, status_code)

    so clearing args raises `ValueError: not enough values to unpack` at
    format time and the record is dropped — losing the access-log line for
    precisely the requests that claim a session. Rewriting `full_path` in
    place keeps the token out of the output *and* the line in the log.
    """

    _ACCESS_QS_RE = re.compile(r"(access=)[^&\s\"'\\]+")
    # Shape of uvicorn's access-log record args, and the index of the
    # element that carries the query string.
    _UVICORN_ARGC = 5
    _FULL_PATH_IDX = 2

    def _sub(self, value: str) -> str:
        return self._ACCESS_QS_RE.sub(r"\1<redacted>", value)

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if isinstance(args, tuple) and len(args) == self._UVICORN_ARGC:
            full_path = args[self._FULL_PATH_IDX]
            if isinstance(full_path, str):
                redacted = self._sub(full_path)
                if redacted != full_path:
                    record.args = (
                        *args[: self._FULL_PATH_IDX],
                        redacted,
                        *args[self._FULL_PATH_IDX + 1 :],
                    )
            return True

        # Not uvicorn's access-record shape — a custom handler, or a record
        # that arrived pre-formatted. Collapse msg+args so a later format
        # pass can't reapply the original arguments and re-leak the token.
        msg = record.getMessage()
        redacted = self._sub(msg)
        if redacted != msg:
            record.msg = redacted
            record.args = ()
        return True


WEB_PKG_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEB_PKG_DIR / "static"
# The codes the programme picker offers.
_PICKER_PROGRAMMES = frozenset(
    code
    for category in json.loads((STATIC_DIR / "programs.json").read_text(encoding="utf-8"))
    for code, *_names in category["programs"]
)


def _perf_panel_enabled(cfg: Config) -> bool:
    # Backward-compatible guard: older config schema instances may not carry
    # this attribute yet in mixed-image/dev-mount setups.
    return bool(getattr(cfg.web, "performance_panel_enabled", False))


def _normalize_base_path(base_path: str) -> str:
    bp = (base_path or "").strip()
    if not bp:
        return ""
    if not bp.startswith("/"):
        bp = "/" + bp
    return bp.rstrip("/")


def _join_base(base_path: str, path: str) -> str:
    if not path:
        return base_path or ""
    if path.startswith("http://") or path.startswith("https://"):
        return path
    p = path if path.startswith("/") else "/" + path
    if not base_path:
        return p
    return f"{base_path}{p}"


def _source_http_url(
    rel_source: str,
    page_start: int | None,
    doc_base_url: str,
    *,
    source_url: str = "",
    md_render_base_url: str = "",
) -> str:
    """URL for the web UI / SSE `sources` list. Never drop obvious http(s) links.

    Curated local markdown files are routed through `md_render_base_url` so
    they open as styled HTML pages with attribution, rather than raw text via
    the static mount. Web-imported markdown (under `web_import/`) keeps its
    upstream `source_url` preference.
    """
    rs = (rel_source or "").strip()
    if (
        md_render_base_url
        and rs
        and rs.lower().endswith(".md")
        and not rs.startswith("web_import/")
        and not rs.startswith("https://")
        and not rs.startswith("http://")
        and not (source_url or "").startswith(("http://", "https://"))
    ):
        from urllib.parse import quote as _quote

        return f"{md_render_base_url.rstrip('/')}/{_quote(rs, safe='/')}"
    u = build_doc_url(rel_source, page_start, doc_base_url, source_url=source_url)
    if u:
        return u
    for raw in (source_url or "", rel_source or ""):
        s = (raw or "").strip()
        if s.startswith("https://") or s.startswith("http://"):
            return s
    return ""


# --- request schemas ---


class SessionRequest(BaseModel):
    name: str = ""
    session_id: str = ""
    opt_out: bool = False


class ChatRequest(BaseModel):
    question: str
    name: str = "Anonym"
    session_id: str = "default"
    opt_out: bool = False
    # When true, the server assembles a diagnostic payload for this turn
    # (retrieval candidates with snippets, gate detail, full LLM messages,
    # per-stage timings) and persists it to qa_debug for /api/debug/{qa_id}
    # to surface in the "Learn more" side panel.
    learn_more: bool = False
    # The programme / admission-year picker above the question. What it shows
    # replaces what memory holds, as if the student had written it. None
    # leaves memory alone; "" is the student emptying the picker.
    program_code: str | None = None
    admission_year: str | None = None
    # This message is a year the student picked in the dropdown in answer to
    # the bot (`answerPending` in app.js), not one they typed. Only for what
    # qa_log records as the round's source (#165).
    year_picker_reply: bool = False

    @field_validator("program_code")
    @classmethod
    def _offered_programme(cls, code: str | None) -> str | None:
        # A code the list does not have counts as no pick, so a browser that
        # still holds an older list keeps working.
        return code if not code or code in _PICKER_PROGRAMMES else None

    @field_validator("admission_year")
    @classmethod
    def _offered_year(cls, year: str | None) -> str | None:
        # The picker offers this year and the seven before it; one more on
        # each side for a browser clock that differs from the server's.
        now = time.localtime().tm_year
        if year and not (re.fullmatch(r"[0-9]{4}", year) and now - 8 <= int(year) <= now + 1):
            raise ValueError("not an admission year the picker offers")
        return year


class FeedbackRequest(BaseModel):
    qa_id: int
    sentiment: str  # "positive" | "negative"


class FeedbackReasonRequest(BaseModel):
    feedback_id: int
    reason: str  # one of FEEDBACK_REASONS
    comment: str = ""


class ResetRequest(BaseModel):
    session_id: str


class JargonSuggestRequest(BaseModel):
    term: str
    expansion: str
    definition: str = ""
    lang: str = "sv"


# --- app factory ---


def create_app(cfg: Config | None = None) -> FastAPI:
    cfg = cfg or get_config()
    app = FastAPI(title="student-bot")
    memory = ConversationMemory(cfg)
    db = LogDB(cfg)
    base_path = _normalize_base_path(getattr(cfg.web, "base_path", ""))

    if cfg.web.doc_base_url:
        cfg.web.doc_base_url = _join_base(base_path, cfg.web.doc_base_url)
    if cfg.web.md_render_base_url:
        cfg.web.md_render_base_url = _join_base(base_path, cfg.web.md_render_base_url)

    session_secret = os.environ.get("WEB_SESSION_SECRET") or secrets.token_hex(16)
    app.add_middleware(
        SessionMiddleware,
        secret_key=session_secret,
        same_site="lax",
        https_only=False,
        max_age=cfg.web.session_idle_minutes * 60,
    )
    if base_path:
        app.include_router(sso_router, prefix=base_path)
    else:
        app.include_router(sso_router)

    docs_dir = cfg.absolute(cfg.paths.docs_dir).resolve()
    if docs_dir.exists() and cfg.web.doc_base_url:
        app.mount(
            cfg.web.doc_base_url,
            StaticFiles(directory=str(docs_dir), follow_symlink=True),
            name="docs",
        )
    app.mount(
        _join_base(base_path, "/static"), StaticFiles(directory=str(STATIC_DIR)), name="static"
    )
    # The reveal.js "how the bot works" deck, deployed alongside the bot.
    # Lives in `docs/slides/` (not under the corpus mount), linked from /about.
    # `html=True` so `/slides/` serves `index.html`.
    slides_dir = cfg.absolute(Path("docs/slides")).resolve()
    if (slides_dir / "index.html").exists():
        app.mount(
            _join_base(base_path, "/slides"),
            StaticFiles(directory=str(slides_dir), html=True),
            name="slides",
        )

    # --- pages ---

    @app.get(_join_base(base_path, "/"), response_class=HTMLResponse)
    def index(request: Request):
        from student_bot.web.sso_config import SSOConfig

        sso_cfg = SSOConfig.from_env()
        if sso_cfg.enabled and not request.session.get("kth_user"):
            login_url = _join_base(base_path, "/auth/kth/login")
            return RedirectResponse(login_url, status_code=307)

        require_access(request, cfg)
        if name := request.query_params.get("name"):
            request.session["name"] = name
        return FileResponse(STATIC_DIR / "index.html")

    @app.get(_join_base(base_path, "/about"), response_class=HTMLResponse)
    def about(request: Request):
        require_access(request, cfg)
        return _about_page(cfg, base_path)

    @app.get(_join_base(base_path, "/stats"), response_class=HTMLResponse)
    def stats(request: Request, ch: str = "all"):
        ctx = require_access(request, cfg)
        return _stats_page(
            cfg,
            db,
            base_path,
            channel=_normalize_channel(ch),
            is_admin=ctx.is_admin,
        )

    @app.get(_join_base(base_path, "/stats/series"))
    def stats_series(request: Request, range: str = "72h", ch: str = "all"):
        require_access(request, cfg)
        return _stats_series_response(db, range, channel=_normalize_channel(ch))

    @app.get(_join_base(base_path, "/stats/shadow"))
    def stats_shadow(request: Request, range: str = "72h", ch: str = "all"):
        """Admin-only: the System One ghost mode against the chat model's
        topic (`LogDB.shadow_topic_stats`) for the /stats admin section."""
        ctx = require_access(request, cfg)
        if not ctx.is_admin:
            raise HTTPException(403, "admin only")
        return _stats_shadow_response(cfg, db, range, channel=_normalize_channel(ch))

    @app.get(_join_base(base_path, "/glossary"), response_class=HTMLResponse)
    def glossary(request: Request):
        require_access(request, cfg)
        return _glossary_page(cfg, base_path)

    if cfg.web.md_render_base_url:

        @app.get(
            cfg.web.md_render_base_url.rstrip("/") + "/{rel_source:path}",
            response_class=HTMLResponse,
        )
        def render_doc(request: Request, rel_source: str):
            require_access(request, cfg)
            return _md_doc_page(cfg, docs_dir, rel_source, base_path)

    @app.post(_join_base(base_path, "/api/jargon/suggest"))
    def jargon_suggest(request: Request, payload: JargonSuggestRequest):
        ctx = require_access(request, cfg)
        term = payload.term.strip()
        expansion = payload.expansion.strip()
        if not term or not expansion:
            raise HTTPException(400, "term and expansion are required")
        if len(term) > 64 or len(expansion) > 200 or len(payload.definition) > 500:
            raise HTTPException(400, "field too long")
        path = cfg.absolute(Path(cfg.jargon.proposals_file))
        data = _read_json(path) if path.exists() else {"version": 1, "entries": {}}
        entries = data.setdefault("entries", {})
        entries[_nfc_lower(term)] = {
            "term": term,
            "expansion": expansion,
            "lang": payload.lang or "sv",
            "definition": payload.definition.strip(),
            "added_by": "web",
            "added_ts": __import__("time").strftime("%Y-%m-%d"),
            "suggested_by_hash": db.hash_user(ctx.user or "anonymous-web"),
            "suggested_ts": int(__import__("time").time()),
            "status": "pending",
        }
        _write_json(path, data)
        return {"ok": True}

    # --- API ---

    @app.get(_join_base(base_path, "/api/health"))
    def health(request: Request):
        # `cloud_provider_name` is empty for the default local Ollama path;
        # frontend uses it to show/hide the "don't share sensitive info"
        # notice during onboarding and as a persistent banner above chat.
        ctx = require_access(request, cfg)
        try:
            resolved = cfg.active_model()
            cloud_name = (
                resolved.display_name or resolved.provider_key
                if resolved.discloses_external
                else ""
            )
        except RuntimeError:
            # Misconfigured registry shouldn't crash /api/health — frontend
            # falls back to no-cloud-notice when the field is empty.
            cloud_name = ""
        return {
            "status": "ok",
            "auth_enabled": cfg.web.auth_enabled,
            "performance_panel_enabled": _perf_panel_enabled(cfg),
            "branding_logo_html": _branding_logo_html(cfg, _join_base(base_path, "/static")),
            "cloud_provider_name": cloud_name,
            # Drives the visibility of admin-only UI (per-stage histograms,
            # the inspect-other-user widget on /stats).
            "is_admin": ctx.is_admin,
            # Per-user "Learn more about how this chatbot works" defaults to
            # off; the frontend reads this so we can flip the default
            # server-side without shipping a new build later.
            "learn_more_default": False,
        }

    @app.get(_join_base(base_path, "/api/system-load"))
    def system_load(request: Request):
        require_access(request, cfg)
        if not _perf_panel_enabled(cfg):
            return {"performance_panel_enabled": False}
        return {
            "performance_panel_enabled": True,
            "server_load": _server_load_snapshot(),
        }

    @app.post(_join_base(base_path, "/api/session"))
    def session_set(request: Request, payload: SessionRequest):
        require_access(request, cfg)
        if payload.name:
            request.session["name"] = payload.name
        request.session["opt_out"] = payload.opt_out
        web_user_id = _web_user_id(payload, request.session.get("user"))
        db.set_opt_out(web_user_id, payload.opt_out)
        if not db.has_disclosed(web_user_id):
            db.mark_disclosed(web_user_id)
        return {"ok": True}

    @app.post(_join_base(base_path, "/api/reset"))
    def reset(request: Request, payload: ResetRequest):
        require_access(request, cfg)
        web_user_id = _web_user_id_from_request(request, payload.session_id)
        memory.clear(web_user_id, "default")
        return {"ok": True}

    @app.post(_join_base(base_path, "/api/chat"))
    def chat(request: Request, payload: ChatRequest):
        ctx = require_access(request, cfg)
        web_user_id = _web_user_id(payload, ctx.user)
        if payload.opt_out:
            db.set_opt_out(web_user_id, True)
        elif db.is_opted_out(web_user_id):
            db.set_opt_out(web_user_id, False)

        return StreamingResponse(
            _stream_answer(cfg, db, memory, payload, web_user_id),
            media_type="text/event-stream",
            headers={"X-Accel-Buffering": "no"},
        )

    @app.post(_join_base(base_path, "/api/feedback"))
    def feedback(request: Request, payload: FeedbackRequest):
        ctx = require_access(request, cfg)
        if payload.sentiment not in ("positive", "negative"):
            raise HTTPException(400, "bad sentiment")
        # Use a synthetic post id derived from qa_id so the feedback table
        # links correctly.
        bot_post_id = f"web:{payload.qa_id}"
        # Ensure the qa row exists and gets its bot_post_id stamped.
        with db._connect() as conn:
            row = conn.execute(
                "SELECT bot_post_id FROM qa_log WHERE id = ?", (payload.qa_id,)
            ).fetchone()
            if row is None:
                raise HTTPException(404, "qa not found")
            if not row[0]:
                conn.execute(
                    "UPDATE qa_log SET bot_post_id = ? WHERE id = ?", (bot_post_id, payload.qa_id)
                )
                conn.commit()
            else:
                bot_post_id = row[0]
        feedback_id = db.record_feedback(
            bot_post_id=bot_post_id,
            user_id=ctx.user or "web",
            sentiment=payload.sentiment,
            emoji=("+1" if payload.sentiment == "positive" else "-1"),
        )
        return {"ok": True, "feedback_id": feedback_id}

    @app.post(_join_base(base_path, "/api/feedback/reason"))
    def feedback_reason(request: Request, payload: FeedbackReasonRequest):
        """Why a 👎 was given (#177). Updates the row /api/feedback returned;
        the same user id is used, so only its giver can change it."""
        ctx = require_access(request, cfg)
        if payload.reason not in FEEDBACK_REASONS:
            raise HTTPException(400, "bad reason")
        if len(payload.comment) > FEEDBACK_COMMENT_MAX:
            raise HTTPException(400, "comment too long")
        if not db.set_feedback_reason(
            feedback_id=payload.feedback_id,
            user_id=ctx.user or "web",
            reason=payload.reason,
            comment=payload.comment,
        ):
            raise HTTPException(404, "feedback not found")
        return {"ok": True}

    @app.get(_join_base(base_path, "/api/admin/recent"))
    def admin_recent(request: Request, user: str, limit: int = 20):
        """Admin-only: list recent qa_log rows for a registered user.

        `user` is a `data/web_users` username. We derive its
        `user_id_hash`es the same way the bot does at write time, so only
        rows for that user surface here. Non-admin callers get
        403; unknown user → empty list (not 404, so the inspector UI can
        render "no activity yet" without special-casing).
        """
        ctx = require_access(request, cfg)
        if not ctx.is_admin:
            raise HTTPException(403, "admin only")
        if not user or len(user) > 64:
            raise HTTPException(400, "bad user")
        rows = db.recent_turns_for_user(_account_hashes(db, user), limit=min(max(1, limit), 50))
        return {"user": user, "rows": rows}

    @app.get(_join_base(base_path, "/api/debug/{qa_id}"))
    def debug_payload(
        request: Request,
        qa_id: int,
        session_id: str = "default",
        name: str = "",
    ):
        """Return one turn: its question, answer and diagnostic payload.

        A non-admin caller may only fetch their own turns: we re-derive the
        requesting user's `user_id_hash` from session/auth context using the
        same scheme record_qa_debug used at write time, and 403 on mismatch.
        Admins (4th `:admin` field on their web_users line) may fetch any
        qa_id whose row exists.

        `payload` is null when the turn has a qa_log row but no qa_debug row,
        which is most turns: diagnostics are only stored when "Learn more" was
        on. The question and answer are still returned, because the admin
        deep-link from /stats is for reading what a student was told. 404 only
        when neither row exists.

        `session_id` and `name` query params let an anonymous frontend reuse
        the same identifier it sent to /api/chat (where `payload.name`
        composes web_user_id). For authenticated users they're ignored —
        the HTTP Basic username is authoritative.
        """
        ctx = require_access(request, cfg)
        if ctx.user and ctx.user != "anonymous":
            if ctx.user.startswith("kth:") or ctx.user.startswith("basic:"):
                requester_web_uid = ctx.user
            else:
                requester_web_uid = f"basic:{ctx.user}"
        else:
            # Mirror _web_user_id: explicit query param wins, then session
            # cookie, then the same "Anonym" default ChatRequest uses.
            effective_name = (name or request.session.get("name") or "Anonym").strip()
            requester_web_uid = f"web:{effective_name}:{session_id or 'default'}"
        requester_hash = db.hash_user(requester_web_uid)

        debug_row = db.get_qa_debug(qa_id)
        turn = db.get_qa_turn(qa_id)
        owner = debug_row or turn
        if owner is None:
            raise HTTPException(404, "no such turn")
        if owner["user_id_hash"] != requester_hash and not ctx.is_admin:
            raise HTTPException(403, "not your data")
        return JSONResponse(
            {
                "qa_id": qa_id,
                "ts": owner["ts"],
                "payload": debug_row["payload"] if debug_row else None,
                "question": turn["question"] if turn else None,
                "answer": turn["answer"] if turn else None,
            }
        )

    return app


def _web_user_id(payload, http_user: str | None) -> str:
    """Stable identifier for a web visitor: prefer SSO or Basic Auth username,
    else fall back to (name|session_id) so anonymous visitors still get a stable key
    for memory and opt-out."""
    if http_user and http_user != "anonymous":
        if http_user.startswith("kth:") or http_user.startswith("basic:"):
            return http_user
        return f"basic:{http_user}"
    sid = payload.session_id or "default"
    name = payload.name or "Anonym"
    return f"web:{name}:{sid}"


def _account_hashes(db: LogDB, username: str) -> list[str]:
    """Every user_id_hash a `data/web_users` account can have logged under:
    `basic:<username>` via HTTP Basic, `kth:<username>` via KTH SSO."""
    return [db.hash_user(f"basic:{username}"), db.hash_user(f"kth:{username}")]


def _web_user_id_from_request(request: Request, session_id: str) -> str:
    kth_user = request.session.get("kth_user")
    if isinstance(kth_user, dict):
        kth_name = kth_user.get("username") or kth_user.get("kthid") or "sso_user"
        return f"kth:{kth_name}"
    user = request.session.get("user") or "anonymous"
    name = request.session.get("name") or "Anonym"
    if user != "anonymous":
        if user.startswith("kth:") or user.startswith("basic:"):
            return user
        return f"basic:{user}"
    return f"web:{name}:{session_id or 'default'}"


def _pending_kind(result) -> str:
    """The picker that answers a clarification: "programme" or "year", else "".
    The year picker also answers an answer that assumed the admission round."""
    if result.defaulted_admission_term:
        return "year"
    if result.gate.reason != "programme_clarification":
        return ""
    if is_multi_program_clarification_assistant_message(result.answer):
        return "programme"
    if is_programme_clarification_assistant_message(result.answer):
        return "year"
    return ""


def _stream_answer(
    cfg: Config, db: LogDB, memory: ConversationMemory, payload: ChatRequest, web_user_id: str
):
    """Generator producing SSE blocks. Streams answer tokens and a final
    `meta` event with confidence, qa_id, and gate info."""
    # What the picker shows goes into memory; maybe_fetch_dynamic_web still lets a
    # hint in the question text win, and remember_turn keeps that one.
    memory.apply_picker(web_user_id, "default", payload.program_code, payload.admission_year)
    priors = turn_priors(memory, web_user_id, "default")
    session_expired = memory.take_expired_flag(web_user_id, "default")

    queue: asyncio.Queue = asyncio.Queue()
    sentinel = object()

    def on_token(delta: str):
        queue.put_nowait(("token", delta))

    def on_jargon_prefix(delta: str):
        queue.put_nowait(("jargon", delta))

    def on_thinking(starting: bool):
        queue.put_nowait(("thinking", "start" if starting else "end"))

    def run_in_thread():
        try:
            result = answer(
                payload.question,
                cfg=cfg,
                on_token=on_token,
                on_jargon_prefix=on_jargon_prefix,
                on_thinking=on_thinking,
                rate_limit_key=web_user_id,
                channel="web",
                learn_more=bool(payload.learn_more),
                year_picker_reply=bool(payload.year_picker_reply),
                **priors,
            )
            result.session_expired = session_expired
        except Exception as e:
            queue.put_nowait(("token", f"\n[error: {e}]"))
            queue.put_nowait((sentinel, None))
            return
        queue.put_nowait((sentinel, result))

    threading.Thread(target=run_in_thread, daemon=True).start()

    async def gen():
        result = None
        while True:
            kind, value = await queue.get()
            if kind is sentinel:
                result = value
                break
            if kind == "thinking":
                yield _sse("thinking", value)
            elif kind == "jargon":
                yield _sse("jargon", value)
            else:
                yield _sse("token", value)

        if result is None:
            return

        # Persist to memory and DB after the stream finishes. The truncated
        # flag is sticky once the buffer evicts a turn and is read after the
        # append, so a turn that itself triggers eviction surfaces the signal.
        remember_turn(memory, web_user_id, "default", payload.question, result)
        history_truncated = result.history_truncated

        chunk_ids = [c.chunk_id for c in result.retrieval.reranked]
        qa_id = db.record_qa(
            user_id=web_user_id,
            channel_type="W",  # 'W' = web
            channel_id=payload.session_id,
            bot_post_id=None,
            root_id=None,
            question=payload.question,
            lang=result.lang,
            retrieved_chunk_ids=chunk_ids,
            rerank_top1=result.gate.top1,
            rerank_meanK=result.gate.meanK,
            distinct_sources=result.gate.distinct_sources,
            gate_pass=result.gate.passed,
            gate_reason=result.gate.reason,
            answer=result.answer,
            latency_ms=result.latency_ms,
            question_expanded=result.expanded_question or None,
            jargon_hits=[e.key for e in result.jargon_hits] or None,
            prompt_tokens=result.context_tokens_est,
            gen_tokens=result.gen_tokens_est,
            ttft_ms=result.ttft_ms,
            gen_tps=result.gen_tps,
            llm_model=cfg.active_model().identifier,
            chroma_ms=result.chroma_ms,
            rerank_ms=result.rerank_ms,
            llm_ms=result.llm_ms,
            rss_mb=result.rss_mb,
            admission_term=result.admission_term_used,
            admission_term_source=result.admission_term_source,
            assumed_round_reply=result.assumed_round_reply,
            admission_term_in_answer=result.admission_term_in_answer,
        )

        # Persist the heavy diagnostic payload (assembled by the pipeline when
        # learn_more=True). Per-user 1 MiB cap with oldest-first eviction is
        # enforced inside record_qa_debug. Skipped for opted-out users
        # (qa_id is None) since there's no qa_log row to attach to.
        debug_written = False
        if qa_id is not None and result.debug_payload is not None:
            try:
                debug_written = db.record_qa_debug(
                    qa_id=qa_id,
                    user_id=web_user_id,
                    payload=result.debug_payload,
                )
            except Exception:
                log.exception("record_qa_debug failed")

        # Both classifiers get the joined question when this turn answered a
        # clarification; see `text_to_classify`.
        topic_text = text_to_classify(payload.question, result.merged_question)
        if qa_id is not None and cfg.topics.enabled:
            try:
                classify_t0 = time.monotonic()
                topic, conf = classify(cfg, topic_text, result.lang)
                classify_ms = int((time.monotonic() - classify_t0) * 1000)
                db.update_topic(qa_id, topic, conf, classify_ms=classify_ms)
            except Exception:
                log.exception("topic classify failed")

        # Ghost-mode System One classifier: background thread, logs only.
        # Placed after this turn's topic call; it can still overlap another
        # user's generation on the Spark. `topic_shadow.max_pending` bounds it.
        submit_shadow_topic(cfg, db, qa_id, topic_text, result.lang, refused=refusal(result))

        # Structured source metadata for the web client. This avoids relying
        # on markdown tail parsing for citation mapping/rendering.
        sources: list[dict] = []
        seen: set[tuple] = set()
        for c in result.cited_chunks:
            key = (c.doc_title, c.section_path or None, c.page_start)
            if key in seen:
                continue
            seen.add(key)
            label = format_source_display_label(cfg, c)
            url = _source_http_url(
                c.rel_source,
                c.page_start,
                cfg.web.doc_base_url,
                source_url=c.source_url,
                md_render_base_url=cfg.web.md_render_base_url,
            )
            sources.append({"n": len(sources) + 1, "label": label, "url": url})

        # Include broader retrieval candidates so the web client can still
        # resolve inline raw citations like "[docslug · section]" when they
        # coexist with server-numbered "[N]" markers in the same answer.
        source_candidates: list[dict] = []
        seen_candidates: set[tuple] = set()
        for c in result.retrieval.reranked:
            key = (c.doc_title, c.section_path or None, c.page_start)
            if key in seen_candidates:
                continue
            seen_candidates.add(key)
            label = format_source_display_label(cfg, c)
            url = _source_http_url(
                c.rel_source,
                c.page_start,
                cfg.web.doc_base_url,
                source_url=c.source_url,
                md_render_base_url=cfg.web.md_render_base_url,
            )
            source_candidates.append(
                {
                    # Non-numeric id on purpose: keeps these out of the
                    # authoritative [N] map (which comes from `sources` above)
                    # while still allowing lookup by label text.
                    "n": f"cand:{len(source_candidates) + 1}",
                    "label": label,
                    "url": url,
                }
            )

        meta = {
            "qa_id": qa_id,
            "lang": result.lang,
            "gate": result.gate.reason,
            "answered": result.answered,
            "numbered_body": result.numbered_body,
            "confidence": confidence_badge(result.lang, result.gate.top1),
            "confidence_level": _conf_class(result.gate.top1),
            "latency_ms": result.latency_ms,
            "source_urls": result.source_urls,
            "sources": sources,
            "source_candidates": source_candidates,
            "stale_cache_days": result.stale_cache_days,
            # Which picker answers this clarification, or an answer for an
            # assumed admission round: "programme", "year" or "" (typed only).
            # The client sends the picked value as the student's reply.
            "pending_kind": _pending_kind(result),
            # What this turn settled on, so the pickers can follow the text.
            "program_code": result.program_code or "",
            "admission_year": (result.admission_term or result.admission_year_prefix or "")[:4],
            "performance_panel_enabled": _perf_panel_enabled(cfg),
            # UX-honesty signals for the client: notify the user when the
            # LLM no longer sees the start of the conversation (ring-buffer
            # eviction) or when their previous session expired via TTL.
            "history_truncated": history_truncated,
            "session_expired": result.session_expired,
        }
        if _perf_panel_enabled(cfg):
            meta.update(
                {
                    "context_tokens_est": result.context_tokens_est,
                    "context_tokens_limit": result.context_tokens_limit,
                    "gen_tokens_est": result.gen_tokens_est,
                    "ttft_ms": result.ttft_ms,
                    "gen_tps": result.gen_tps,
                    "server_load": _server_load_snapshot(),
                    # Where each part of the latency actually went. This
                    # machine does retrieval and reranking; generation happens
                    # on the LLM gateway, which is why one set of CPU numbers
                    # explains so little on its own.
                    "chroma_ms": result.chroma_ms,
                    "rerank_ms": result.rerank_ms,
                    "llm_ms": result.llm_ms,
                    "llm_model": _active_model_label(cfg),
                }
            )
        # Inline the debug payload only when learn_more was on AND it was
        # successfully persisted. The frontend uses the inline copy to
        # render the panel for the just-answered turn without a follow-up
        # /api/debug/{qa_id} round-trip. For older turns the panel falls
        # back to that endpoint.
        if debug_written and result.debug_payload is not None:
            meta["debug"] = result.debug_payload
        yield _sse("meta", json.dumps(meta))

    return gen()


def _sse(event: str, data: str) -> bytes:
    out = []
    out.append(f"event: {event}")
    for line in data.split("\n"):
        out.append(f"data: {line}")
    out.append("")
    out.append("")
    return ("\n".join(out)).encode("utf-8")


def _conf_class(top1: float) -> str:
    if top1 >= 3.0:
        return "high"
    if top1 >= 0.5:
        return "medium"
    return "low"


def _gpu_load_snapshot() -> dict[str, float] | None:
    # Optional: best-effort NVIDIA telemetry when available.
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=1.0,
            text=True,
        ).strip()
        if not out:
            return None
        first = out.splitlines()[0]
        util_s, mem_used_s, mem_total_s = [p.strip() for p in first.split(",")[:3]]
        mem_used = float(mem_used_s)
        mem_total = float(mem_total_s)
        mem_pct = (mem_used / mem_total * 100.0) if mem_total > 0 else 0.0
        return {"util_pct": float(util_s), "mem_pct": mem_pct}
    except Exception:
        return None


def _active_model_label(cfg: Config) -> str:
    """Model id plus the provider hosting it, e.g. "gemma4-26b-a4b · litellm".

    Deliberately not the base URL: that is an internal tailnet address and has
    no business in a page served to students. A misconfigured registry must not
    break the panel, so this degrades to "" rather than raising.
    """
    try:
        resolved = cfg.active_model()
    except RuntimeError:
        return ""
    name = resolved.display_name or resolved.provider_key
    return f"{resolved.model_id} · {name}" if name else resolved.model_id


def _server_load_snapshot() -> dict:
    """CPU and RAM for the machine serving this request.

    There used to be a second set of numbers here, read from a JSON file
    written by a collector running on the Docker *host* — from when the app,
    the container and the model all shared one Mac mini. On the VM nothing
    writes that file, so the "Host" column was permanently "–", and it measured
    the wrong box regardless: generation runs on the LLM gateway now, and this
    machine only does retrieval and reranking. See issue #74.
    """
    now = int(time.time() * 1000)
    cpu_pct: float | None = None
    mem_pct: float | None = None

    try:
        load1 = os.getloadavg()[0]
        cpu_count = max(1, os.cpu_count() or 1)
        cpu_pct = max(0.0, min(100.0, (load1 / cpu_count) * 100.0))
    except Exception:
        cpu_pct = None

    # Linux container path.
    try:
        meminfo = {}
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                k, _, v = line.partition(":")
                meminfo[k.strip()] = v.strip()
        total = float(meminfo.get("MemTotal", "0 kB").split()[0] or 0.0)
        avail = float(meminfo.get("MemAvailable", "0 kB").split()[0] or 0.0)
        if total > 0:
            mem_pct = max(0.0, min(100.0, ((total - avail) / total) * 100.0))
    except Exception:
        mem_pct = None

    return {
        "ts_ms": now,
        "cpu_pct": cpu_pct,
        "mem_pct": mem_pct,
        "gpu": _gpu_load_snapshot(),
    }


# --- about + stats pages (server-rendered) ---


def _model_is_local(cfg: Config) -> bool:
    """Does generation happen on our own hardware?

    Reuses `discloses_external`, the same flag that drives the cloud privacy
    banner, so the notice and the banner can never contradict each other: the
    notice claims "runs on KTH's own hardware" exactly when the banner is
    staying quiet. A registry that does not resolve is treated as NOT local —
    claiming local wrongly is the worse error of the two.
    """
    try:
        return not cfg.active_model().discloses_external
    except RuntimeError:
        return False


def _notice_html(cfg: Config) -> str:
    """Shared experimental-service notice.

    Same markup the chat page uses, so notice.js dismissal state is shared
    across every page on this origin. Text is filled in by i18n.js from the
    reader's language choice.

    The middle sentence — that the model is open and runs here — is emitted
    only when that is true. With a cloud model configured it disappears, and
    the separate cloud banner covers that case instead.
    """
    local = '<span data-i18n="notice.model.local"></span>' if _model_is_local(cfg) else ""
    return f"""\
<div class="notice" role="note">
  <div class="notice-body">
    <p><strong data-i18n="notice.title"></strong><span data-i18n="notice.body"></span>\
{local}<span data-i18n="notice.feedback"></span></p>
  </div>
  <button class="notice-close" type="button" data-i18n-aria="notice.close.aria">×</button>
</div>
"""


# Shared header: centered brand cluster (KTH logo + title, and optionally a
# deployment's own logo) with the language switch on the right.
# {tagline_html} is replaced per page; {home} is the chat-home URL the brand
# title links back to; {branding_html} is empty unless web.branding_logo is set.
def _branding_logo_html(cfg: Config, static_prefix: str) -> str:
    """The optional second header logo, or "" when none is configured.

    Absolute URLs pass through; anything else is treated as a filename in the
    web static directory.

    Escaped with `html.escape`, not the module's `_h()`: `_h` handles & < > for
    element text and deliberately leaves quotes alone, which is exactly wrong
    for an attribute value — a quote in the value would close the attribute
    early. These come from config.yaml rather than a user, so this is about the
    header rendering correctly on every page, not about an attack.
    """
    src = (cfg.web.branding_logo or "").strip()
    if not src:
        return ""
    if not re.match(r"^https?://", src):
        src = f"{static_prefix}/{src.lstrip('/')}"
    alt = (cfg.web.branding_logo_alt or "").strip()
    return (
        f'<img src="{html.escape(src, quote=True)}" '
        f'alt="{html.escape(alt, quote=True)}" class="logo logo-branding">'
    )


_HEADER_HTML = """\
<header>
  <div class="brand">
    <img src="{static_prefix}/KTH_logo_RGB_bla.svg" alt="KTH" class="logo logo-kth">
    <a class="brand-link" href="{home}"><h1 data-i18n="brand.name"></h1></a>{branding_html}
  </div>
  <div class="lang-switch" role="group" aria-label="Language">
    <button type="button" data-lang="sv">SV</button>
    <button type="button" data-lang="en">EN</button>
  </div>{tagline_html}
</header>
"""

# Loaded into <head> on every server-rendered page, before notice.js, so
# data-i18n attributes are translated before any other scripts run.
_NOTICE_SCRIPT = (
    '<script src="{static_prefix}/i18n.js?v=48"></script>'
    '<script src="{static_prefix}/notice.js?v=33" defer></script>'
)

# The KTH seal, generated from the logo already in static/ (see
# scripts/make_favicon.sh). SVG first for a crisp icon at any DPI, with a PNG
# for anything that ignores it. Kept next to _NOTICE_SCRIPT and interpolated
# into the same four <head> blocks, so a page cannot pick up one and miss the
# other.
_FAVICON_LINKS = (
    '<link rel="icon" href="{static_prefix}/favicon.svg?v=1" type="image/svg+xml">'
    '<link rel="icon" href="{static_prefix}/favicon-32.png?v=1" sizes="32x32" type="image/png">'
    '<link rel="apple-touch-icon" href="{static_prefix}/apple-touch-icon.png?v=1">'
)


def _about_page(cfg: Config, base_path: str = "") -> HTMLResponse:
    link = cfg.fallback.counselor_link
    static_prefix = _join_base(base_path, "/static")
    home = _join_base(base_path, "/") or "/"
    slides = _join_base(base_path, "/slides/")
    # Counselor link is config-driven, not language-bound, so we render it
    # server-side and append it after the translatable tip text.
    cl_html = f' (<a href="{link}">{link}</a>)' if link else ""
    version = get_version()
    # Inline on the same row as the repo link, muted gray, so the version
    # doesn't draw attention unless someone looks for it. Empty when
    # `get_version()` can't determine anything (no STUDENT_BOT_VERSION env
    # var, no `.git/` — typical inside Docker builds without the build arg).
    version_html = (
        f' <span class="version"> · '
        f'<a href="{version.link}" target="_blank" rel="noopener">{version.display}</a>'
        f"</span>"
        if version.display
        else ""
    )
    body = f"""
<!doctype html><html lang="sv"><head><meta charset="utf-8"><title>student-bot</title>
<link rel="stylesheet" href="{static_prefix}/style.css?v=47">{_FAVICON_LINKS.format(static_prefix=static_prefix)}{_NOTICE_SCRIPT.format(static_prefix=static_prefix)}</head>
<body>{_HEADER_HTML.format(tagline_html="", static_prefix=static_prefix, home=home, branding_html=_branding_logo_html(cfg, static_prefix))}<main>{_notice_html(cfg)}<div class="card">
<h2 data-i18n="about.h2.what"></h2>
<p data-i18n="about.what.body"></p>

<h2 data-i18n="about.h2.tips"></h2>
<ol>
<li data-i18n="about.tip1"></li>
<li data-i18n="about.tip2"></li>
<li><span data-i18n="about.tip3"></span>{cl_html}</li>
<li data-i18n="about.tip4"></li>
<li data-i18n="about.tip5"></li>
</ol>
<h2 data-i18n="about.h2.slides"></h2>
<p><a href="{slides}" target="_blank" rel="noopener" data-i18n="about.slides.link"></a> <span class="version" data-i18n="about.slides.note"></span></p>
<div class="github-link">
  <a href="https://github.com/cohm/student-admin-bot" target="_blank" rel="noopener">
    <svg class="github-mark" viewBox="0 0 16 16" aria-hidden="true">
      <path d="M8 0C3.58 0 0 3.67 0 8.2c0 3.62 2.29 6.69 5.47 7.77.4.08.55-.18.55-.4 0-.2-.01-.86-.01-1.56-2.01.38-2.53-.5-2.69-.95-.09-.23-.48-.95-.82-1.14-.28-.16-.68-.56-.01-.57.63-.01 1.08.59 1.23.83.72 1.25 1.87.9 2.33.68.07-.54.28-.9.51-1.11-1.78-.21-3.64-.91-3.64-4.05 0-.9.31-1.64.82-2.22-.08-.21-.36-1.05.08-2.18 0 0 .67-.22 2.2.85A7.37 7.37 0 0 1 8 4.68c.68 0 1.36.1 2 .29 1.53-1.07 2.2-.85 2.2-.85.44 1.13.16 1.97.08 2.18.51.58.82 1.31.82 2.22 0 3.15-1.87 3.84-3.65 4.05.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .22.15.49.55.4A8.23 8.23 0 0 0 16 8.2C16 3.67 12.42 0 8 0z"/>
    </svg>
    github.com/cohm/student-admin-bot
  </a>{version_html}
</div>
<p><a href="{home}" data-i18n="about.back"></a></p>
</div></main></body></html>
"""
    return HTMLResponse(body)


def _glossary_page(cfg: Config, base_path: str = "") -> HTMLResponse:
    j = Jargon.from_config(cfg)
    static_prefix = _join_base(base_path, "/static")
    home = _join_base(base_path, "/") or "/"
    jargon_api = _join_base(base_path, "/api/jargon/suggest")
    rows = (
        "".join(
            f"<tr><td><code>{_h(e.term)}</code></td><td>{_h(e.expansion)}</td>"
            f"<td>{_h(e.definition) or '–'}</td><td>{_h(e.lang)}</td></tr>"
            for e in j.all_entries()
        )
        or '<tr><td colspan="4" data-i18n="glossary.empty"></td></tr>'
    )
    body = f"""
<!doctype html><html lang="sv"><head><meta charset="utf-8"><title>student-bot</title>
<link rel="stylesheet" href="{static_prefix}/style.css?v=47">{_FAVICON_LINKS.format(static_prefix=static_prefix)}{_NOTICE_SCRIPT.format(static_prefix=static_prefix)}</head>
<body>{_HEADER_HTML.format(tagline_html='<p class="tagline" data-i18n="glossary.tagline"></p>', static_prefix=static_prefix, home=home, branding_html=_branding_logo_html(cfg, static_prefix))}
<main>{_notice_html(cfg)}<div class="card">
<table border="1" cellpadding="6" cellspacing="0" style="width:100%; border-collapse: collapse;">
<thead><tr><th data-i18n="glossary.th.term"></th><th data-i18n="glossary.th.meaning"></th><th data-i18n="glossary.th.def"></th><th data-i18n="glossary.th.lang"></th></tr></thead>
<tbody>{rows}</tbody></table>

<h2 style="margin-top: 24px" data-i18n="glossary.suggest.h2"></h2>
<form id="jargon-form" onsubmit="return submitJargon(event);">
  <label><span data-i18n="glossary.suggest.term"></span> <input name="term" required maxlength="64" placeholder="t.ex. KS"></label>
  <label><span data-i18n="glossary.suggest.expansion"></span> <input name="expansion" required maxlength="200" placeholder="kontrollskrivning"></label>
  <label><span data-i18n="glossary.suggest.definition"></span> <input name="definition" maxlength="500"></label>
  <label><span data-i18n="glossary.suggest.lang"></span>
    <select name="lang"><option value="sv">sv</option><option value="en">en</option><option value="any">any</option></select>
  </label>
  <button type="submit" data-i18n="glossary.suggest.submit"></button>
  <span id="jargon-status" class="status"></span>
</form>
<p style="margin-top: 16px"><a href="{home}" data-i18n="glossary.back"></a></p>
</div></main>
<script>
async function submitJargon(e) {{
  e.preventDefault();
  const f = e.target;
  const status = document.getElementById('jargon-status');
  status.textContent = window.t ? window.t('glossary.status.sending') : 'skickar…';
  const r = await fetch('{jargon_api}', {{
    method: 'POST',
    headers: {{ 'Content-Type': 'application/json' }},
    body: JSON.stringify({{
      term: f.term.value,
      expansion: f.expansion.value,
      definition: f.definition.value,
      lang: f.lang.value,
    }}),
  }});
  if (r.ok) {{ status.textContent = window.t ? window.t('glossary.status.ok') : 'tack – förslaget köades för granskning'; f.reset(); }}
  else {{ status.textContent = (window.t ? window.t('glossary.status.error') : 'fel') + ': ' + r.status; }}
  return false;
}}
</script>
</body></html>
"""
    return HTMLResponse(body)


def _h(s: str) -> str:
    return (s or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _md_doc_page(cfg: Config, docs_dir: Path, rel_source: str, base_path: str = "") -> HTMLResponse:
    """Render a curated `.md` file as a styled HTML page with attribution.

    Refuses anything outside `docs_dir`, anything under `web_import/`, and any
    non-`.md` path. The route should not see those because `_source_http_url`
    only emits render URLs for curated md, but we double-check here.
    """
    rs = (rel_source or "").strip().strip("/")
    if not rs.lower().endswith(".md") or rs.startswith("web_import/"):
        raise HTTPException(status_code=404, detail="Not a renderable document")

    abs_path = (docs_dir / rs).resolve()
    try:
        abs_path.relative_to(docs_dir)
    except ValueError as e:
        raise HTTPException(status_code=403, detail="Path outside corpus") from e
    if not abs_path.is_file():
        raise HTTPException(status_code=404, detail="Document not found")

    doc = render_file(abs_path)
    static_prefix = _join_base(base_path, "/static")
    home = _join_base(base_path, "/") or "/"
    raw_link = _join_base(base_path, cfg.web.doc_base_url.rstrip("/") + "/" + rs)

    def _join_authors(joiner: str) -> str:
        parts: list[str] = []
        for a in doc.authors:
            label = _h(a.name)
            if a.role:
                label += f" ({_h(a.role)})"
            parts.append(label)
        if not parts:
            return ""
        if len(parts) == 1:
            return parts[0]
        return joiner.join([", ".join(parts[:-1]), parts[-1]])

    sv_authors = _join_authors(" och ")
    en_authors = _join_authors(" and ")
    upd = _h(doc.updated)
    attribution_html = ""
    if sv_authors or upd:
        sv_bits: list[str] = []
        en_bits: list[str] = []
        if sv_authors:
            sv_bits.append(f"Sammanställt av <strong>{sv_authors}</strong>")
            en_bits.append(f"Compiled by <strong>{en_authors}</strong>")
        if upd:
            sv_bits.append(f"senast uppdaterad {upd}")
            en_bits.append(f"last updated {upd}")
        sv_text = ", ".join(sv_bits) + "."
        en_text = ", ".join(en_bits) + "."
        attribution_html = (
            '<footer class="md-attribution">'
            f'<span class="lang-sv">{sv_text}</span>'
            f'<span class="lang-en">{en_text}</span>'
            "</footer>"
        )

    body = f"""
<!doctype html><html lang="sv"><head><meta charset="utf-8"><title>{_h(doc.title)}</title>
<link rel="stylesheet" href="{static_prefix}/style.css?v=47">{_FAVICON_LINKS.format(static_prefix=static_prefix)}{_NOTICE_SCRIPT.format(static_prefix=static_prefix)}</head>
<body>{_HEADER_HTML.format(tagline_html="", static_prefix=static_prefix, home=home, branding_html=_branding_logo_html(cfg, static_prefix))}
<main><div class="card md-doc">
<nav class="md-nav">
  <a href="{home}"><span class="lang-sv">← Tillbaka till chatten</span><span class="lang-en">← Back to the chat</span></a>
  · <a href="{raw_link}"><span class="lang-sv">Rå källfil</span><span class="lang-en">Raw source file</span></a>
</nav>
<article class="md-body">
{doc.body_html}
</article>
{attribution_html}
</div></main></body></html>
"""
    return HTMLResponse(body)


_STATS_RANGES: dict[str, tuple[int, int]] = {
    # range key -> (bucket_seconds, span_seconds)
    "24h": (900, 86400),
    "72h": (3600, 72 * 3600),
    "14d": (6 * 3600, 14 * 86400),
    "90d": (86400, 90 * 86400),
}
_STATS_RANGE_KEYS = ("24h", "72h", "14d", "90d")

_STATS_CHANNELS = ("all", "web", "mm")


def _normalize_channel(value: str | None) -> str:
    if value not in _STATS_CHANNELS:
        return "all"
    return value


def _densify_buckets(
    buckets: list[dict], since_ts: int, now_ts: int, bucket_seconds: int
) -> list[dict]:
    """Fill bucket gaps with zero-rows so the chart x-axis is a real timeline.

    SQL only emits buckets that have rows; for plotting we want every
    bucket_seconds slot from the first window-aligned bucket up to (and
    including) the bucket containing `now_ts`. Bucket alignment matches the
    SQL: `(ts // bucket_seconds) * bucket_seconds`.
    """
    start = (since_ts // bucket_seconds) * bucket_seconds
    end = (now_ts // bucket_seconds) * bucket_seconds
    by_ts = {b["bucket_ts"]: b for b in buckets}
    out: list[dict] = []
    t = start
    while t <= end:
        if t in by_ts:
            out.append(by_ts[t])
        else:
            out.append(
                {
                    "bucket_ts": t,
                    "n": 0,
                    "n_answered": 0,
                    "n_clarification": 0,
                    "n_guardrail": 0,
                    "n_off_topic": 0,
                    "prompt_tokens": 0,
                    "gen_tokens": 0,
                    "thumbs_up": 0,
                    "thumbs_down": 0,
                    "qa_with_positive": 0,
                    "qa_with_negative": 0,
                }
            )
        t += bucket_seconds
    return out


def _stats_series_response(db: LogDB, range_key: str, channel: str = "all") -> JSONResponse:
    spec = _STATS_RANGES.get(range_key)
    if spec is None:
        raise HTTPException(400, f"unknown range '{range_key}'")
    bucket_seconds, span_seconds = spec
    now = int(time.time())
    since = now - span_seconds
    raw = db.series_buckets(since, bucket_seconds, channel=channel)
    rows = db.series_rows(since, channel=channel)
    return JSONResponse(
        {
            "range": range_key,
            "channel": channel,
            "bucket_seconds": bucket_seconds,
            "since_ts": since,
            "now_ts": now,
            "buckets": _densify_buckets(raw, since, now, bucket_seconds),
            "rows": rows,
        }
    )


def _stats_shadow_response(
    cfg: Config, db: LogDB, range_key: str, channel: str = "all"
) -> JSONResponse:
    spec = _STATS_RANGES.get(range_key)
    if spec is None:
        raise HTTPException(400, f"unknown range '{range_key}'")
    since = int(time.time()) - spec[1]
    try:
        labels = {t.id: {"sv": t.sv, "en": t.en} for t in load_topics(cfg)}
    except Exception:
        labels = {}
    return JSONResponse(
        {
            "range": range_key,
            "channel": channel,
            "stats": db.shadow_topic_stats(since, channel=channel),
            "labels": labels,
        }
    )


def _format_relative_ts(now: int, ts: int) -> str:
    """Compact relative time (e.g. '3h', '2d') for the user-activity table."""
    if ts <= 0:
        return "–"
    delta = max(0, now - ts)
    if delta < 60:
        return "<1m"
    if delta < 3600:
        return f"{delta // 60}m"
    if delta < 86400:
        return f"{delta // 3600}h"
    if delta < 30 * 86400:
        return f"{delta // 86400}d"
    return f"{delta // (30 * 86400)}mo"


def _stats_page(
    cfg: Config,
    db: LogDB,
    base_path: str = "",
    *,
    channel: str = "all",
    is_admin: bool = False,
) -> HTMLResponse:
    overall = db.overall_counts(channel=channel)
    # Where the admission round of programme answers came from (#165): since
    # #161 an unstated round is assumed rather than asked about, so these
    # turns no longer show up as "Clarification asked" in the chart.
    rounds = db.admission_source_stats(channel=channel)
    rounds_html = (
        '<p class="stats-summary" data-i18n="stats.rounds" '
        + " ".join(f'data-{src}="{n}"' for src, n in rounds["by_source"].items())
        + f' data-replies="{rounds["replies"]}" data-unused="{rounds["unused"]}"></p>'
        if rounds["total"] or rounds["unused"]
        else ""
    )
    by_topic = db.stats_by_topic(channel=channel)
    static_prefix = _join_base(base_path, "/static")
    home = _join_base(base_path, "/") or "/"
    stats_path = _join_base(base_path, "/stats") or "/stats"

    # Registered web users → cross-reference qa_log via the same hash the bot
    # already uses. No new schema; activity is derived per request. Admin-only:
    # it names who uses the bot and how much, which other students shouldn't
    # see. The section is web-specific by definition, so it's also hidden when
    # filtering to Mattermost-only.
    show_users = is_admin and channel != "mm"
    registered = list_usernames(cfg) if show_users else []
    hash_to_user = {h: u for u in registered for h in _account_hashes(db, u)}
    activity = db.activity_for_users(list(hash_to_user.keys())) if hash_to_user else {}
    now_ts = int(time.time())
    per_user: dict[str, dict] = {}
    for h, a in activity.items():
        row = per_user.setdefault(hash_to_user[h], {"n_qa": 0, "last_ts": 0})
        row["n_qa"] += a["n_qa"]
        row["last_ts"] = max(row["last_ts"], a["last_ts"])
    user_rows_data = [{"username": u, **a} for u, a in per_user.items()]
    user_rows_data.sort(key=lambda r: (-r["n_qa"], r["username"]))
    # Admin-only inspector column: an "Inspect" button per user that fetches
    # their recent turns via /api/admin/recent and lists qa_ids that deep-link
    # into the chat page's debug panel. The whole table is admin-only now; the
    # is_admin checks below stay so Inspect remains admin-only if it reopens.
    inspect_th = '<th class="text" data-i18n="stats.users.th.inspect"></th>' if is_admin else ""
    inspect_td = (
        '<td class="text"><button type="button" class="stats-inspect-btn ghost" '
        'data-user="{u}" data-i18n="stats.users.inspect"></button></td>'
    )
    inspect_colspan = 4 if is_admin else 3
    if user_rows_data:
        user_rows = "".join(
            "<tr>"
            '<td class="text">{u}</td>'
            '<td class="num">{n}</td>'
            '<td class="num">{when}</td>{ins}</tr>'.format(
                u=_h(r["username"]),
                n=r["n_qa"],
                when=_format_relative_ts(now_ts, r["last_ts"]),
                ins=inspect_td.format(u=_h(r["username"])) if is_admin else "",
            )
            for r in user_rows_data
        )
    else:
        user_rows = (
            f'<tr><td colspan="{inspect_colspan}" class="text" data-i18n="stats.empty"></td></tr>'
        )
    n_active = len(user_rows_data)
    n_total = len(registered)

    if by_topic:
        topic_rows = "".join(
            f'<tr><td class="text">{_h(r["topic"])}</td>'
            f'<td class="num">{r["n"]}</td>'
            f'<td class="num">{r["answered"]}</td>'
            f'<td class="num">{r["avg_latency_ms"]}</td>'
            f'<td class="num">{r["thumbs_up"]}</td>'
            f'<td class="num">{r["thumbs_down"]}</td></tr>'
            for r in by_topic
        )
    else:
        topic_rows = '<tr><td colspan="6" class="text" data-i18n="stats.empty"></td></tr>'

    # Why answers got a 👎 (#177). Counts only: the free-text comments are
    # for the operator's CLI (`student-bot-stats --comments`), not this page.
    reason_counts = db.feedback_reason_counts(channel=channel)
    if reason_counts:
        reason_rows = "".join(
            '<tr><td class="text" data-i18n="{key}"></td><td class="num">{n}</td></tr>'.format(
                key=(
                    f"feedback.reason.{r['reason']}"
                    if r["reason"] in FEEDBACK_REASONS
                    else "stats.reasons.none"
                ),
                n=r["n"],
            )
            for r in reason_counts
        )
    else:
        reason_rows = '<tr><td colspan="2" class="text" data-i18n="stats.empty"></td></tr>'

    def _ch_link(value: str) -> str:
        href = stats_path if value == "all" else f"{stats_path}?ch={value}"
        active = " active" if channel == value else ""
        return (
            f'<a class="stats-channel-btn{active}" href="{href}" '
            f'data-i18n="stats.channel.{value}"></a>'
        )

    channel_switch_html = (
        '<div class="stats-channel" role="group" '
        'aria-label="Channel filter">'
        + _ch_link("all")
        + _ch_link("web")
        + _ch_link("mm")
        + "</div>"
    )

    inspector_out = (
        '<div id="stats-inspector-out" class="stats-inspector hidden" aria-live="polite"></div>'
        if is_admin
        else ""
    )
    if show_users:
        users_section = f"""
<section class="stats-users">
  <h2 data-i18n="stats.users.title"></h2>
  <p class="stats-users-summary" data-i18n="stats.users.summary"
     data-active="{n_active}" data-total="{n_total}"></p>
  <table class="stats-table stats-users-table">
    <thead><tr>
      <th class="text" data-i18n="stats.users.th.username"></th>
      <th class="num" data-i18n="stats.users.th.n"></th>
      <th class="num" data-i18n="stats.users.th.last"></th>
      {inspect_th}
    </tr></thead>
    <tbody>{user_rows}</tbody>
  </table>
  {inspector_out}
</section>
"""
    else:
        users_section = ""

    # Admin-only diagnostic block: per-stage histograms (chroma/rerank/llm)
    # and an RSS-over-time trend. Mirrors the existing token/ttft/tps
    # histogram pattern from stats.js so it slots in without a new render
    # framework. The section is server-rendered as empty markup when the
    # caller is not admin; stats.js never instantiates Chart objects for
    # canvases that don't exist.
    admin_charts_section = (
        """
<section class="stats-admin stats-charts">
  <h2 data-i18n="stats.admin.title"></h2>
  <p class="stats-admin-intro" data-i18n="stats.admin.intro"></p>
  <div class="stats-chart-head">
    <h3 data-i18n="stats.chart.chroma_hist"></h3>
    <label class="stats-logx">
      <input type="checkbox" data-logx-for="chroma_hist">
      <span data-i18n="stats.chart.logx"></span>
    </label>
    <label class="stats-logy">
      <input type="checkbox" data-logy-for="chroma_hist">
      <span data-i18n="stats.chart.logy"></span>
    </label>
  </div>
  <canvas id="chart-chroma-hist" height="200"></canvas>
  <div class="stats-chart-head">
    <h3 data-i18n="stats.chart.rerank_hist"></h3>
    <label class="stats-logx">
      <input type="checkbox" data-logx-for="rerank_hist">
      <span data-i18n="stats.chart.logx"></span>
    </label>
    <label class="stats-logy">
      <input type="checkbox" data-logy-for="rerank_hist">
      <span data-i18n="stats.chart.logy"></span>
    </label>
  </div>
  <canvas id="chart-rerank-hist" height="200"></canvas>
  <div class="stats-chart-head">
    <h3 data-i18n="stats.chart.llm_hist"></h3>
    <label class="stats-logx">
      <input type="checkbox" data-logx-for="llm_hist">
      <span data-i18n="stats.chart.logx"></span>
    </label>
    <label class="stats-logy">
      <input type="checkbox" data-logy-for="llm_hist">
      <span data-i18n="stats.chart.logy"></span>
    </label>
  </div>
  <canvas id="chart-llm-hist" height="200"></canvas>
  <div class="stats-chart-head">
    <h3 data-i18n="stats.chart.rss_trend"></h3>
  </div>
  <canvas id="chart-rss-trend" height="200"></canvas>
</section>
<section class="stats-admin stats-shadow" id="stats-shadow">
  <h2 data-i18n="stats.shadow.title"></h2>
  <p class="stats-admin-intro" data-i18n="stats.shadow.intro"></p>
  <p class="stats-shadow-summary" id="stats-shadow-summary" aria-live="polite"></p>
  <div class="stats-shadow-body hidden" id="stats-shadow-body">
    <div class="stats-chart-head">
      <h3 data-i18n="stats.shadow.bands"></h3>
      <button type="button" class="stats-export" data-export-chart="shadow_bands"
              data-i18n="stats.export.png" data-i18n-title="stats.export.png.title"></button>
    </div>
    <canvas id="chart-shadow-bands" height="160"></canvas>
    <table class="stats-table stats-shadow-bands-table">
      <thead><tr>
        <th class="text" data-i18n="stats.shadow.th.band"></th>
        <th class="num" data-i18n="stats.shadow.th.n"></th>
        <th class="num" data-i18n="stats.shadow.th.agree"></th>
        <th class="num" data-i18n="stats.shadow.th.disagree"></th>
      </tr></thead>
      <tbody id="stats-shadow-bands-rows"></tbody>
    </table>
    <h3 data-i18n="stats.shadow.pairs"></h3>
    <table class="stats-table stats-shadow-pairs-table">
      <thead><tr>
        <th class="text" data-i18n="stats.shadow.th.chat"></th>
        <th class="text" data-i18n="stats.shadow.th.shadow"></th>
        <th class="num" data-i18n="stats.shadow.th.n"></th>
      </tr></thead>
      <tbody id="stats-shadow-pairs-rows"></tbody>
    </table>
    <h3 data-i18n="stats.shadow.latency"></h3>
    <table class="stats-table stats-shadow-latency-table">
      <thead><tr>
        <th class="text"></th>
        <th class="num" data-i18n="stats.shadow.th.before"></th>
        <th class="num" data-i18n="stats.shadow.th.since"></th>
      </tr></thead>
      <tbody id="stats-shadow-latency-rows"></tbody>
    </table>
    <p class="stats-admin-intro" data-i18n="stats.shadow.latency_note"></p>
  </div>
</section>
"""
        if is_admin
        else ""
    )

    body = f"""
<!doctype html><html lang="sv"><head><meta charset="utf-8"><title>student-bot</title>
<link rel="stylesheet" href="{static_prefix}/style.css?v=47">{_FAVICON_LINKS.format(static_prefix=static_prefix)}{_NOTICE_SCRIPT.format(static_prefix=static_prefix)}</head>
<body>{_HEADER_HTML.format(tagline_html="", static_prefix=static_prefix, home=home, branding_html=_branding_logo_html(cfg, static_prefix))}<main>{_notice_html(cfg)}<div class="card stats-card" data-channel="{channel}" data-is-admin="{1 if is_admin else 0}">
<h1 data-i18n="stats.title"></h1>
{channel_switch_html}
<p class="stats-summary" data-i18n="stats.summary"
   data-logged="{overall["logged"]}"
   data-answered="{overall["answered"]}"
   data-latency="{overall["avg_latency_ms"]}"
   data-anon="{overall["anon"]}"></p>
{rounds_html}

<section class="stats-charts">
  <div class="stats-controls">
    <div class="stats-ranges" role="group">
      <button type="button" data-range="24h" data-i18n="stats.range.24h"></button>
      <button type="button" data-range="72h" data-i18n="stats.range.72h"></button>
      <button type="button" data-range="14d" data-i18n="stats.range.14d"></button>
      <button type="button" data-range="90d" data-i18n="stats.range.90d"></button>
    </div>
    <label class="stats-split">
      <input type="checkbox" id="stats-split-model">
      <span data-i18n="stats.split_by_model"></span>
    </label>
  </div>
  <div class="stats-chart-head">
    <h3 data-i18n="stats.chart.requests"></h3>
    <label class="stats-logy">
      <input type="checkbox" data-logy-for="requests">
      <span data-i18n="stats.chart.logy"></span>
    </label>
    <button type="button" class="stats-export" data-export-chart="requests"
            data-i18n="stats.export.png" data-i18n-title="stats.export.png.title"></button>
  </div>
  <canvas id="chart-requests" height="220"></canvas>
  <div class="stats-chart-head">
    <h3 data-i18n="stats.chart.tokens"></h3>
    <label class="stats-logy">
      <input type="checkbox" data-logy-for="tokens">
      <span data-i18n="stats.chart.logy"></span>
    </label>
    <button type="button" class="stats-export" data-export-chart="tokens"
            data-i18n="stats.export.png" data-i18n-title="stats.export.png.title"></button>
  </div>
  <canvas id="chart-tokens" height="220"></canvas>
  <div class="stats-chart-head">
    <h3 data-i18n="stats.chart.tokens_hist"></h3>
    <label class="stats-logx">
      <input type="checkbox" data-logx-for="tokens_hist">
      <span data-i18n="stats.chart.logx"></span>
    </label>
    <label class="stats-logy">
      <input type="checkbox" data-logy-for="tokens_hist">
      <span data-i18n="stats.chart.logy"></span>
    </label>
    <button type="button" class="stats-export" data-export-chart="tokens_hist"
            data-i18n="stats.export.png" data-i18n-title="stats.export.png.title"></button>
  </div>
  <canvas id="chart-tokens-hist" height="220"></canvas>
  <div class="stats-chart-head">
    <h3 data-i18n="stats.chart.ttft_hist"></h3>
    <label class="stats-logx">
      <input type="checkbox" data-logx-for="ttft_hist">
      <span data-i18n="stats.chart.logx"></span>
    </label>
    <label class="stats-logy">
      <input type="checkbox" data-logy-for="ttft_hist">
      <span data-i18n="stats.chart.logy"></span>
    </label>
    <button type="button" class="stats-export" data-export-chart="ttft_hist"
            data-i18n="stats.export.png" data-i18n-title="stats.export.png.title"></button>
  </div>
  <canvas id="chart-ttft-hist" height="220"></canvas>
  <div class="stats-chart-head">
    <h3 data-i18n="stats.chart.tps_hist"></h3>
    <label class="stats-logx">
      <input type="checkbox" data-logx-for="tps_hist">
      <span data-i18n="stats.chart.logx"></span>
    </label>
    <label class="stats-logy">
      <input type="checkbox" data-logy-for="tps_hist">
      <span data-i18n="stats.chart.logy"></span>
    </label>
    <button type="button" class="stats-export" data-export-chart="tps_hist"
            data-i18n="stats.export.png" data-i18n-title="stats.export.png.title"></button>
  </div>
  <canvas id="chart-tps-hist" height="220"></canvas>
  <div class="stats-chart-head">
    <h3 data-i18n="stats.chart.feedback"></h3>
    <button type="button" class="stats-export" data-export-chart="feedback"
            data-i18n="stats.export.png" data-i18n-title="stats.export.png.title"></button>
  </div>
  <canvas id="chart-feedback" height="160"></canvas>
</section>
{admin_charts_section}
{users_section}
<section class="stats-topics">
  <h2 data-i18n="stats.topics.title"></h2>
  <table class="stats-table stats-topics-table">
    <thead><tr>
      <th class="text" data-i18n="stats.th.topic"></th>
      <th class="num" data-i18n="stats.th.n"></th>
      <th class="num" data-i18n="stats.th.answered"></th>
      <th class="num" data-i18n="stats.th.avgms"></th>
      <th class="num">👍</th>
      <th class="num">👎</th>
    </tr></thead>
    <tbody>{topic_rows}</tbody>
  </table>
</section>
<section class="stats-reasons">
  <h2 data-i18n="stats.reasons.title"></h2>
  <table class="stats-table stats-reasons-table">
    <thead><tr>
      <th class="text" data-i18n="stats.th.reason"></th>
      <th class="num">👎</th>
    </tr></thead>
    <tbody>{reason_rows}</tbody>
  </table>
</section>

<p><a href="{home}" data-i18n="stats.back"></a></p>
</div></main>
<script src="{static_prefix}/vendor/chart.umd.min.js?v=36"></script>
<script src="{static_prefix}/stats.js?v=38" defer></script>
</body></html>
"""
    return HTMLResponse(body)


# --- CLI ---


@click.command()
@click.option("--host", default=None, help="Override bind host (default from config).")
@click.option("--port", type=int, default=None, help="Override port.")
@click.option("--reload", is_flag=True, help="Enable autoreload (dev).")
def main(host: str | None, port: int | None, reload: bool):
    logging.basicConfig(
        level=logging.INFO, format="%(message)s", datefmt="[%X]", handlers=[RichHandler()]
    )
    for noisy in ("httpx", "httpcore", "huggingface_hub", "sentence_transformers", "transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # Uvicorn access logs get noisy when the performance panel is enabled:
    # the browser polls /api/system-load at 1 Hz. Suppress just that endpoint
    # unless explicitly disabled by env.
    if os.environ.get("WEB_SUPPRESS_SYSTEM_LOAD_ACCESS_LOG", "1") != "0":

        class _SuppressSystemLoadAccessLog(logging.Filter):
            def filter(self, record: logging.LogRecord) -> bool:
                msg = record.getMessage()
                return "GET /api/system-load " not in msg

        logging.getLogger("uvicorn.access").addFilter(_SuppressSystemLoadAccessLog())

    # Mask `?access=<WEB_ACCESS_TOKEN>` in the access log (see the filter's
    # docstring for why this rewrites args rather than the message).
    logging.getLogger("uvicorn.access").addFilter(_RedactAccessTokenAccessLog())

    cfg = get_config()
    bind_host = host or cfg.web.bind_host
    bind_port = port or cfg.web.port

    if cfg.web.auth_enabled and not os.environ.get("WEB_ACCESS_TOKEN"):
        log.error("WEB_AUTH_ENABLED=true but WEB_ACCESS_TOKEN is not set; aborting.")
        raise SystemExit(2)

    if cfg.web.auth_enabled:
        users_path = cfg.absolute(Path(cfg.web.users_file))
        if not users_path.exists():
            log.error(
                "auth enabled but users file %s does not exist; "
                "create one with `student-bot-mkuser <name>`.",
                users_path,
            )
            raise SystemExit(2)
        token = os.environ.get("WEB_ACCESS_TOKEN", "")
        log.info(
            "auth enabled. login URL: http://%s:%s/?access=%s",
            bind_host,
            bind_port,
            _mask_secret(token),
        )
    else:
        log.info("auth disabled. binding to http://%s:%s", bind_host, bind_port)
        if bind_host != "127.0.0.1":
            log.warning(
                "WEB_BIND_HOST is %s but auth is disabled — anyone reaching "
                "this host can chat. Set WEB_AUTH_ENABLED=true.",
                bind_host,
            )

    from student_bot.web.sso_config import SSOConfig

    sso_cfg = SSOConfig.from_env()
    sso_users = (
        cfg.absolute(Path(cfg.web.sso_users_file))
        if cfg.web.sso_users_file
        else "nowhere (web.sso_users_file is empty)"
    )
    if sso_cfg.enabled and not cfg.web.users_file:
        log.info(
            "KTH SSO enabled. no account list is checked: web.users_file is empty, "
            "so any KTH account that passes SSO is let in"
        )
    elif sso_cfg.enabled and sso_cfg.require_whitelist:
        log.info(
            "KTH SSO enabled. whitelist required: accounts must be listed in %s or %s",
            cfg.absolute(Path(cfg.web.users_file)),
            sso_users,
        )
    elif sso_cfg.enabled:
        log.info(
            "KTH SSO enabled. whitelist off (KTH_OIDC_REQUIRE_WHITELIST is off): "
            "any KTH account that passes SSO is let in; accounts not in %s are recorded in %s",
            cfg.absolute(Path(cfg.web.users_file)),
            sso_users,
        )

    uvicorn.run(
        "student_bot.web.app:create_app",
        host=bind_host,
        port=bind_port,
        factory=True,
        reload=reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()


__all__ = ["create_app", "main"]
