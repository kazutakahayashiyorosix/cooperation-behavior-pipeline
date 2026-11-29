# Development plan (toward a JOSS submission)

Work through these items in order, one per update. Each item must keep `pytest` green.
Mark an item done by changing `[ ]` to `[x]` and adding the date.

- [x] Draft JOSS paper (`paper/`) and draft-PDF workflow (2026-10-16)
- [x] 1. Report the gradient-boosted (HistGradientBoosting) AUC in `run_data_protocols` and in the CLI output; add a test that it exceeds the logistic AUC on the default small world. (2026-10-18; note: on the small test world boosted trees do NOT exceed logistic (0.837 vs 0.860, also across seeds 1/2/3/42), so the test instead checks the GBM AUC is reported, > 0.75 and within 0.05 of logistic. On the default world GBM 0.846 > logistic 0.840.)
- [x] 2. Translate code comments and docstrings to English (keep behavior identical; tests must still pass). (2026-10-25; error/print messages in `cbpipe/` were translated too; exception types unchanged.)
- [x] 3. Add tests for `ingest` using small fake CSV exports created in the test (no real data). Cover: candidate set = visits, causal join of shares/replies, state built only from events before the visit, leak check. (2026-11-01; `tests/test_ingest.py`, 5 tests, all IDs and values invented.)
- [x] 4. Add a coefficient-recovery check to validation: fit the logistic model on synthetic data and report the correlation between recovered and true generating coefficients; add a test. (2026-11-08; `coefficient_recovery` in `cbpipe/validate.py`, r = 0.766 on the default world, 0.64 on the small test world; network position is recovered with the wrong sign because the load term is not in the state (omitted-variable bias), documented in README.)
- [x] 5. Add a misspecified-generator experiment (`cbpipe/experiments/misspec.py`): add a hidden factor to the generator that is not in the state features; show P1-P3 still hold and AUC drops. Document the result in README. (2026-11-15; `generation.w_hidden` / `hidden_level`, off by default so the default world is bit-identical. P1-P3 hold for all weights. A per-exposure hidden factor drops AUC as expected (logistic 0.839 -> 0.765, GBM 0.846 -> 0.770 at w=2 on the default world), but a per-member hidden trait does NOT: the history features reveal it (r = 0.60 with past_conversion) and AUC rises to 0.857/0.875. Both are reported in README.)
- [x] 6. Documentation: `docs/usage.md` with a worked example for each exporter, `CONTRIBUTING.md`, and an example config file in `examples/`. (2026-11-23; `docs/usage.md` covers config, generate, the three exporters, validate and ingest, with outputs from the example config (600 members, 300 posts, seed 42); `CONTRIBUTING.md` expanded with dev setup and PR steps; `examples/config.yaml` lists every key, checked by `tests/test_examples.py`. Found while testing: the exported `mesa_model.py` needs Mesa 2 (`mesa.time` was removed in Mesa 3); documented, code unchanged.)
- [x] 7. Release v0.11.0: bump version in `pyproject.toml`, `cbpipe/__init__.py` and `CITATION.cff`; update README results if numbers changed. (2026-11-30; version bumped in all three files. Numbers re-run and unchanged (default world: logistic 0.840, GBM 0.846, same-cluster 0.577, r = 0.766; example config matches `docs/usage.md`), so README needed no change. No git tag or GitHub release was created, to avoid triggering a Zenodo archive; tag manually if wanted.)

- [ ] 8. Public-data adapter: map @-mention handoffs in GitHub issues (GH Archive) to the event schema, with a small sample built from public data in `examples/`. Gives a real-data example without platform data.
- [ ] 9. API documentation for the core functions (`docs/api.md`), plus a user-facing design note (`docs/design.md`) explaining the schema, the anti-leakage rule and the P1-P3 checks.
- [ ] 10. Rewrite `paper/paper.md` in the current JOSS format: summary, statement of need, state of the field (build vs contribute), software design, research impact statement, AI usage disclosure.
- [ ] 11. Release v0.12.0 and submit to JOSS (not before 2027-04-16, six months after the repository became public).

Schedule: about one item per month, so the public history shows steady development (items 3-4 in Nov-Dec 2026, 5-6 in Jan 2027, 7-8 in Feb 2027, 9 in Mar 2027, 10-11 in Apr 2027).

Scope: this repository is the open research edition of the pipeline and stays under the MIT License.

Rules: never add real platform data, operator account IDs, e-mail addresses or credentials. Do not add code from the quality-gates project.
