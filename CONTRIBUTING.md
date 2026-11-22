# Contributing to cbpipe

Thank you for your interest. Bug reports, questions, documentation fixes and code are all welcome.

## Reporting a bug or asking a question

Open an issue at https://github.com/kazutakahayashiyorosix/cooperation-behavior-pipeline/issues. For a bug, include the cbpipe version (`python -c "import cbpipe; print(cbpipe.__version__)"`), the Python version, the command or code you ran, and the full error. If you can, reproduce it on a small synthetic world (`--members 600 --posts 300`) so that no real data is needed.

## Setting up a development copy

```bash
git clone https://github.com/kazutakahayashiyorosix/cooperation-behavior-pipeline.git
cd cooperation-behavior-pipeline
pip install -e ".[test]"
pytest -q            # about 10 seconds
```

The test suite runs end to end on a small synthetic world, so it needs no data. GitHub Actions runs the same tests on every push and pull request.

## Proposing a change

1. For anything larger than a small fix, open an issue first so we can agree on the approach.
2. Fork the repository and create a branch from `main`.
3. Make the change, add a test for new behavior, and keep `pytest` green.
4. If the change alters numbers reported in the README or `docs/usage.md`, rerun the relevant command and update them.
5. Open a pull request against `main` describing what changed and why.

Changes that keep the default synthetic world bit-identical (same events for the same seed) are much easier to review. If a change must alter the generator, put it behind a configuration option that is off by default, as `generation.w_hidden` does.

## Rules

- **Data:** never add real platform data, personal data, account IDs, e-mail addresses or credentials, including in tests and examples. Use the synthetic generator, invented values (see `tests/test_ingest.py`) or public data only.
- **Anti-leakage:** post-action quantities must never enter the `state__*` columns. New state features must be computable from information before the exposure; `assert_no_leak` and the tests check this.
- **Style:** English comments and docstrings; small, documented functions; no new required dependencies without discussion.
- **License:** contributions are released under the MIT License of this repository.

## Response time

The maintainer aims to reply to issues and pull requests within two weeks.
