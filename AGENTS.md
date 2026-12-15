# AGENTS.md

This file provides guidance to AI coding agents when working with code in this repository.

`README.md` is unusually thorough — read it for architecture diagrams, design rationale, threshold tuning, and Docker setup. This file is the short orientation: commands, load-bearing facts, and gotchas that aren't obvious from the code.

## Common commands

Entry-point names come from `pyproject.toml` `[project.scripts]`; the `student-bot-*` prefix is non-obvious.

- `uv sync` — install. `uv sync --extra docling` adds the table-heavy PDF fallback parser; `--extra dev` adds ruff/pytest.
- `uv run student-bot-cli "<question>"` / `uv run student-bot-cli --interactive` — REPL test the pipeline.
- `uv run student-bot-web` — FastAPI web UI (binds 127.0.0.1 by default).
- `uv run student-bot` — Mattermost websocket bot.
- `uv run python -m scripts.reindex` — rebuild Chroma index from `docs/corpus/`. Incremental by content hash. Deletes only the chunks of files gone from disk (and stale chunk ids of files it re-read): a file that fails to parse, parses empty or is left out by `--limit` keeps its old chunks, counted in the last line `parse_failed=F kept_unparsed=K`, which `maintain.sh` reports as a warning. Exits 1 without writing when the corpus is empty or nothing parses.
- `uv run student-bot-sweep [--only GROUP] [--show]` — runs questions through the **full** pipeline, LLM included, and checks the generated answers (citation rendering, refusal wording, glossary use). Needs a working LLM — check with `student-bot-doctor --generate`. Not deterministic: re-run a red row before believing it. Add a case whenever a real answer comes out wrong.
- `uv run python -m eval.run_eval` (`--show-failures`, `--json-out FILE`) — recall@5 + gate accuracy. Does **not** call the LLM. `--json-out` writes the same numbers machine-readably, which is what `scripts/eval_compare.py` diffs between two runs.
- `uv run student-bot-stats [--since 7d]` — per-topic counts, latency, 👍/👎 ratios, and a System One ghost-mode section (agreement, confidence bands, latency before/since) once shadow rows exist. On prod there is no `uv`: `docker compose run --rm web student-bot-stats --since 7d`.
- `uv run student-bot-mkuser <name>` — create a web auth user (scrypt).
- `uv run student-bot-backup [--only chroma] [--keep N] [--verify FILE] [--restore FILE]` — snapshot `data/` (Chroma + SQLite, online-backup API, sha256 MANIFEST) into `data/backups/`. `--restore` verifies an archive and swaps its `chroma/` in as `data/chroma`; stop the services first and `up -d` after (the weekly report prints the three commands; on prod it runs in the container because `data/chroma` is root-owned). **`--only chroma` is the shareable subset**; a full archive contains `qa_log` student text. `--keep N` prunes older archives per component-set — used by the nightly cron on prod (see `docs/DEPLOY.md`).
- `scripts/maintain.sh` — **weekly unattended corpus refresh** (run on the VM, Sunday 04:00): eval → snapshot → scrape → reindex → eval → restart → report. Exits 3 if recall@5 fell, 2 on warnings, 0 green. `-n` dry-runs; `--no-notify` prints instead of sending. See `docs/DEPLOY.md`.
- `uv run student-bot-notify [--to '@user'] [--severity ok|warn|critical]` — send a report to every channel configured under `notify:` in `config.yaml` (Mattermost as the bot; ntfy push — `NTFY_SERVER`/`NTFY_TOPIC` in `.env`, self-hosted on the docker-private VM). Severity drives ntfy priority. `-n` resolves targets without sending.
- `scripts/deploy.sh` — **production deploy** (run on the VM, not locally): ff-only pull → `docker compose build` → snapshot `data/` → restart → health check. `--status` is read-only; `-n` dry-runs; `--rollback <sha>` redeploys an earlier commit. Refuses a dirty checkout, and refuses a **chromadb major** change without `--allow-chroma-migration` (that migrates `data/chroma` in place, irreversibly). `--help` explains each guard.
- `uv run student-bot-jargon list|proposals|accept|reject|add|remove` — manage `dictionary.json`.
- `scripts/make_favicon.sh` — regenerate `static/favicon.{svg,-32.png}` + `apple-touch-icon.png` from `KTH_logo_RGB_bla.svg`. Outputs are **committed** (the Docker build has no rasteriser); needs `rsvg-convert`. Bump the `?v=` in `_FAVICON_LINKS` and `static/index.html` after changing the artwork — favicons cache hard.
- `uv run python -m scripts.check_lock_downgrades --base <base uv.lock>` — fails if `uv.lock` moves any dependency backwards. Runs in CI on every PR; override a deliberate pin-back with `allow-downgrade: <name>` in the PR description.
- `uv run ruff check .` / `uv run ruff format .` — line-length 100, target py311.
- `uv run student-bot-doctor [--generate]` — what this machine can actually exercise: corpus index, retrieval+rerank, dynamic web fetch, LLM gateway. `--generate` makes a real model call rather than probing the port. **Run it before trusting a change to the prompt, citation or dynamic-web paths** — a 401 from the gateway proves only that something is listening.
- `uv run pytest -q` — the unit suite under `tests/` (~100 tests). Fast (~3 s); does **not** call the LLM or need Chroma/Ollama.
- Docker: `docker compose build` (Python 3.12, dependencies from `uv.lock` via `uv sync --frozen`); `docker compose run --rm web python -m scripts.reindex`; `docker compose up -d web mattermost`. The corpus is mounted **read-only** in `web`/`mattermost`, so the scraper cannot run there — use `docker compose run --rm scrape` (a `tools`-profile service that mounts it read-write). Chroma **INTEGER/BLOB** metadata errors usually mean `./data/chroma` was built with another chromadb/Python — delete that directory on the host and reindex.

There **is** a pytest suite under `tests/` (`pytest` is in `[dev]`): url-ingest, dynamic-web allowlist, eligibility fallback, retrieval language bonus, log redaction, memory, and a lint check. It's unit-level (fixtures, no live models). **Separately**, the `eval/` harness (`eval/run_eval.py`) is the de-facto regression check for the retrieval+gate stack — recall@5 + gate accuracy, does not call the LLM — run it after any change to embeddings, reranker, gate logic, or the corpus.

## Architecture

Thin custom RAG layer (~3000 lines, deliberately no LangChain/LlamaIndex). Three frontends share one pipeline.

- **Frontends** → `src/student_bot/bot/mattermost_client.py`, `src/student_bot/web/app.py`, `src/student_bot/bot/pipeline.py:main` (CLI).
- **Pipeline (the convergence point)** → `src/student_bot/bot/pipeline.py`: lang-detect → guardrails → jargon-expand → retrieve → gate → generate (or refuse) → log → post-hoc topic-classify.
- **Retrieval** → `bot/retrieval.py` (Chroma top-N + cross-encoder rerank → top-K), `bot/gate.py` (off-topic / low-confidence gate).
- **Generation** → `bot/llm.py` (streaming Ollama), `bot/prompts.py` (bilingual sv/en system prompts), `bot/citations.py` (sources, badge, literacy footers), `bot/memory.py` (per-thread short-term buffer).
- **Ingest (offline)** → `ingest/parse.py` (pymupdf4llm w/ page chunks; docling fallback), `ingest/chunk.py`, `ingest/embed.py` (bge-m3 → Chroma).
- **Storage** → Chroma at `data/chroma/`, SQLite log at `data/logs.sqlite` (schema in `logging_db.py`).
- **Config** → `config.yaml` (non-secrets) + `.env` (secrets), merged via Pydantic in `src/student_bot/config.py`. `PROJECT_ROOT` is discovered by walking up to `pyproject.toml`; Docker overrides this with `STUDENT_BOT_ROOT=/app`.

The README's ASCII diagram and per-file role table are the fastest way in for component-level questions.

## Non-obvious constraints (easy to break)

- **Embeddings + reranker run on CPU on purpose.** Metal stays exclusively with Ollama. Don't switch them to MPS/CUDA without thinking about RAM.
- **bge-m3 does NOT use e5 `query:` / `passage:` prefixes.** `config.yaml` keeps them empty; do not "fix" this.
- **Re-tune `gate.rerank_top1_min` / `rerank_meanK_min` / `offtopic_top1_max` via `eval/run_eval.py` after any change to embedding model, reranker, or corpus.** Cross-encoder logits are unbounded and model-specific. `offtopic_top1_max` decides whether a refusal names the study counselor — it must stay below every in-domain refusal score, or a student with a real question is told nothing and sent nowhere (`tests/test_counselor_referral.py` guards the margin).
- **The gate is intentionally biased toward false-refuse.** When tuning, prefer the in-domain min over the OOD max. Cost of refusing a real question = one counselor email; cost of a confident hallucination = wrong policy.
- **The LLM has no agentic tools — that's the prompt-injection security boundary.** No shell, no MCP, no web fetch, no file write. Don't add any.
- **Logging is opt-out, not opt-in.** User IDs are salted SHA-256 (salt from `USER_ID_HASH_SALT`). Opted-out traffic still bumps `anon_counter` (lang + gate-pass only). One-shot disclosure tracked in `disclosed`. Surfaces: Mattermost `!logging off/on/status` (`!privacy` is an older alias), web onboarding checkbox.
- **Citations link via `web.doc_base_url`** (default `/docs`); PDFs use `#page=N`. Changes to `paths.docs_dir` must keep the web static mount in sync.
- **Reindex is manual** in the sense that nothing in the *app* triggers it: `scripts/reindex.py` is incremental (by `<rel_source>#<idx>` content hash) and never auto-runs. `scripts/maintain.sh` on prod is the one scheduled caller.
- **A reindex is invisible to already-running services until they restart.** Chroma reads a collection's HNSW segment into memory on the first query in a process and never reloads it, so `web`/`mattermost` keep serving the pre-reindex vectors. `count()` still rises (that reads SQLite) and an eval in a fresh container reports the new index as green — so nothing looks wrong. Always `docker compose restart web mattermost` after reindexing; `tests/test_chroma_reload.py` pins the behaviour.
- **`dictionary.json` hot-reloads on mtime change** — no restart needed after edits or `student-bot-jargon accept`. `dictionary_proposals.json` is gitignored (in-flight student suggestions stay private).
- **`topics.yaml` edits affect only new classifications.** Old `qa_log` rows keep their previous label until reclassified.
- **Docker corpus mount:** if host `docs/corpus` is a symlink pointing outside `docs/`, set `CORPUS_HOST_PATH` to the symlink's absolute target — symlinks usually don't resolve inside the container.
- **Web auth is two layers** when `WEB_AUTH_ENABLED=true`: `?access=<WEB_ACCESS_TOKEN>` first-visit token sets a session cookie (Starlette `SessionMiddleware`), then HTTP Basic from `data/web_users` (scrypt). Keep `WEB_SESSION_SECRET` stable across restarts or sessions invalidate.

## Pedagogical surface (don't strip without thinking)

The bot deliberately teaches LLM literacy through five repeating surfaces: confidence badge, rotating literacy footer, refusal-with-reason, first-touch GDPR notice, and the Sources block. The README's "How the bot teaches LLM literacy" table lists the file each lives in. UI cleanups can accidentally remove on-purpose features — read that section first.

## The presentation deck mirrors the product

`docs/slides/index.html` is a self-contained reveal.js talk (+ `kth-reveal.{css,js}`, `KTH_logo_RGB_bla.svg`, `widgets/pipeline.html`) served at `/slides/` and linked from the About page. It ships in the Docker image via `COPY docs/slides`. **It hard-codes facts about the running system** — model names, gate thresholds, the system prompt text, corpus categories, recall/eval numbers, the literacy + debug surfaces, and the dynamic-web allowlist. When you change any of those, update the deck to match, or it will quietly drift out of sync. The deck is static assets only (no reindex, no eval impact); just bump nothing — it has no cache-buster. `tests/test_slides_in_sync.py` pins the values that also live in `config.yaml` (gate thresholds, model names), so those at least cannot drift silently; eval percentages are not pinned and still need a human.

## Where to start by task type

| Task | Start at |
|---|---|
| Retrieval / rerank logic | `src/student_bot/bot/retrieval.py` → re-run `eval/run_eval.py` |
| Gate / refusal behavior | `bot/gate.py`, `bot/prompts.py` |
| UI strings, footers, badges | `bot/citations.py`, `bot/prompts.py`, `web/app.py` (`_about_page`), `bot/mattermost_client.py` (GDPR / `!logging`) |
| New config knob | `src/student_bot/config.py` (Pydantic models) + `config.yaml` |
| Ingest behavior | `src/student_bot/ingest/{parse,chunk,embed}.py` → `scripts/reindex.py` |
| Privacy / logging | `src/student_bot/logging_db.py` |
| Web auth | `src/student_bot/web/auth.py`, `scripts/mkuser.py` |
| Presentation / talk deck | `docs/slides/index.html` (+ `kth-reveal.*`, `widgets/`) — keep in sync with code |
