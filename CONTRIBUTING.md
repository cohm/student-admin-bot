# Contributing to student-admin-bot

Thanks for helping out! Bug reports, feature requests, documentation fixes and
code are all welcome. `README.md` explains the architecture and the design
decisions behind it, and `AGENTS.md` lists the commands and the constraints that
are easy to break — read both before a larger change.

## Development setup

```bash
uv sync --extra dev
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
```

The unit suite under `tests/` is fast and needs no LLM, Chroma index or
network. Depending on what you change, also run:

- `uv run python -m eval.run_eval` after changes to embeddings, the reranker,
  the gate or the corpus (recall@5 and gate accuracy; no LLM needed).
- `uv run student-bot-doctor --generate`, then `uv run student-bot-sweep`,
  after changes to prompts, citations or the dynamic-web path. These call the
  real LLM, so they need a working gateway in `.env`, and their results are not
  deterministic: re-run a red row before believing it.

## Pull requests

- Open a pull request against `main`. Direct pushes to `main` are blocked, and
  history on `main` is never rewritten.
- CI (`.github/workflows/ci.yml`) must pass: ruff lint and format, and the unit
  tests and build on Python 3.11 and 3.12. The branch must be up to date with
  `main` before merging, and every review thread must be resolved.
- CI also fails if `uv.lock` moves a dependency backwards. If the downgrade is
  deliberate, say `allow-downgrade: <name>` in the pull request description.
- The code owners in `.github/CODEOWNERS` are asked to review every pull
  request. Reviews from other contributors are very welcome too.
- Add or update tests for behaviour you change, and update `README.md`,
  `docs/DEPLOY.md` and the slide deck (`docs/slides/`) when what they describe
  changes.
- Logged questions are student text. Don't put real questions from `qa_log`,
  database files or full backups into tests, fixtures, issues or pull requests
  — rephrase them instead.

## Credit

Every contributor is listed in the README's Contributors section, using
[all-contributors](https://allcontributors.org). This covers code, docs,
reviews, bug reports, ideas and testing, not only merged code. After your
first contribution lands, a maintainer comments on the pull request or issue:

```
@all-contributors please add @your-username for code, doc
```

The bot then opens a small pull request updating the list. Feel free to ask if
you think you've been missed, or to suggest additional contribution types
([emoji key](https://allcontributors.org/docs/en/emoji-key)).

## Licence

This project is MIT licensed. By submitting a contribution you agree that it is
licensed under the same terms (see [LICENSE.md](LICENSE.md)).
