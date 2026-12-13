# cbpipe: cooperation-behavior pipeline

Open research edition (MIT). Contributions and issues are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md).

`cbpipe` turns records of people helping each other into data that three kinds of downstream system can use directly:

| Consumer | What `cbpipe` exports |
|---|---|
| Reinforcement learning / Physical AI | `(state, action, reward, next_state, done)` transitions and a Gymnasium-compatible offline environment stub |
| Agent-based social simulation | per-cluster action policies, an initial network (GraphML) and a Mesa model stub |
| Behavioral digital twins | a per-individual behavior model with a query and counterfactual API |

All three are produced from one behavior-event schema, filled either by a synthetic generator or by an adapter for real platform logs. Downstream code does not change between the two.

## Why

Most behavior logs record only what people did. To learn when people help, a dataset also needs the much larger set of exposures where nobody acted, it needs behavior that depends on context, and its labels must not be recoverable from the rule used to build the candidate set. `cbpipe` checks these three properties automatically:

- **P1 Non-action majority**: exposures without action are the majority.
- **P2 Context dependence**: urgency, tie strength, timing and load change the probability of acting.
- **P3 Label independence**: a single structural feature (same-cluster membership) does not predict the label well.

It also enforces an anti-leakage rule: post-action quantities (thanks received, outcomes, the action itself) can never appear in the state features. The rule is checked when each event is built and again before every export.

## Install

```bash
pip install -e .            # core
pip install -e ".[rl,abm]"  # optional: gymnasium and mesa for the exported stubs
```

## Quick start

```bash
cbpipe run --members 600 --posts 300 --out demo   # about 10 seconds
cbpipe run                                        # full default world (about 1.7e5 events)
```

`run` generates a synthetic world, exports the three artifacts and writes `validation_report.json`. The command exits with code 1 if any check fails. A commented example configuration is in [`examples/config.yaml`](examples/config.yaml) (`cbpipe run --config examples/config.yaml`), and [`docs/usage.md`](docs/usage.md) walks through each exporter with a worked example. [`docs/api.md`](docs/api.md) documents the Python API, and [`docs/design.md`](docs/design.md) explains the schema, the anti-leakage rule and the P1-P3 checks.

Individual steps:

```bash
cbpipe generate --out demo
cbpipe export   --out demo
cbpipe validate --out demo
cbpipe ingest   --data-dir /path/to/platform_csv_exports --out real
cbpipe ingest-gharchive --gharchive 2024-01-15-*.json.gz --out gh
```

From Python:

```python
from cbpipe import YorosixWorld, events_to_frame, load_config, bdt_export, TwinRegistry

cfg = load_config(world={"n_members": 600, "n_posts": 300}, output={"dir": "demo"})
df = events_to_frame(YorosixWorld(cfg).generate())
bdt_export(df, cfg, "demo")
twin = TwinRegistry("demo/digital_twins.pkl")
aid = next(iter(twin.prof))
print(twin.counterfactual(aid, {"req_urgency": 0.5, "tie_strength": 0.6}))
```

## Reference results (default configuration, seed 42)

| Check | Result |
|---|---|
| Non-action share (P1) | 68.8% |
| Same-cluster-only AUC (P3) | 0.577 |
| Leakage-free logistic model AUC | 0.840 |
| Leakage-free gradient-boosted (HistGradientBoosting) AUC | 0.846 |
| Coefficient recovery (correlation, recovered vs true weights) | 0.766 |
| Counterfactual urgency +0.3 | action rate 31.2% to 37.4% |
| Exporter sanity checks | all pass |

Both models use the same state features and the same request-level held-out split. On small worlds (for example 600 members, 300 posts) the logistic model matches or slightly beats the boosted trees, because the generator is close to logistic and the training set is small.

Coefficient recovery fits an unregularized logistic model on the six generating-equation terms that can be rebuilt from the state (latent cooperativeness, urgency x sensitivity, tie x sensitivity, time match x sensitivity, network position, topic fit) and correlates the fitted coefficients with the generator's true weights. Cooperativeness, urgency and tie are recovered close to their true values. The network-position coefficient comes out negative: the decaying load term is not in the state, and well-connected members are exposed more often and carry more load, so the network-position term absorbs the omitted load effect. The check is reported in `validation_report.json` under `data.coef_recovery` and is skipped for ingested real data, which lacks the generator's latent features.

### Misspecified generator

`cbpipe.experiments.misspec` adds a factor to the generating equation that is never written to the state (`generation.w_hidden`, off by default), so every model fit on the state is misspecified. Two kinds are tried: a fresh value per exposure (an unobserved momentary state such as availability) and a persistent trait per member. Default configuration, seed 42:

| Hidden factor | `w_hidden` | Action rate | P1-P3 | Logistic AUC | Gradient-boosted AUC |
|---|---|---|---|---|---|
| none (baseline) | 0 | 31.2% | pass | 0.839 | 0.846 |
| per exposure | 1 | 32.4% | pass | 0.815 | 0.821 |
| per exposure | 2 | 34.8% | pass | 0.765 | 0.770 |
| per member | 1 | 32.0% | pass | 0.833 | 0.846 |
| per member | 2 | 33.3% | pass | 0.857 | 0.875 |

```bash
python -m cbpipe.experiments.misspec                          # both kinds, weights 0, 1, 2 (about 1 minute)
python -m cbpipe.experiments.misspec --members 600 --posts 300 --level exposure
```

P1-P3 hold in every case. A per-exposure hidden factor lowers AUC for both models, as expected when part of the cause is unobservable. A per-member hidden trait does not: members with a high hidden trait act more often, so the history features reveal it (on the default world its correlation with `past_conversion` is 0.60 at `w_hidden` = 2), and the extra between-member variation even raises AUC. With the history features removed, the logistic AUC falls from 0.826 to 0.773 at `w_hidden` = 2, so the trait is hidden only where the history is short. The data checks therefore detect neither kind of misspecification by themselves; they guarantee the shape of the data, not that the state contains every cause.

These numbers describe the synthetic world, whose generator is built to have these properties. They show that the pipeline preserves the properties end to end; they are not claims about real human behavior.

## Real data

`cbpipe ingest` reads CSV exports of a mutual-aid platform (posts, share links, replies, visits, thanks, request metadata, members) and maps them to the same schema. The real logs available so far are small and dominated by operator test activity, so no model trained on them is claimed to perform well. No real data is included in this repository.

## Public data: GitHub @-mention handoffs

`cbpipe ingest-gharchive` (Python: `gharchive_ingest`) maps the public GitHub event stream published by [GH Archive](https://www.gharchive.org) to the same schema, so the pipeline can be tried on real behavior without platform data. An issue is a request; each @-mention of a user in an issue body or comment is an exposure (handoff). The mentioned user's first comment on that issue within the response window (default 168 hours, `--window-hours`) and before being mentioned there again is the action: `share` if the comment mentions someone else (the request is handed on), `reply` otherwise, and `none` if there is no comment. Mentions that get no answer stay in the candidate set. The state holds only the mentioned user's activity before the mention (earlier comments, hand-ons and mentions), the length of the issue and of the mentioning text, and how often the two users mentioned each other before. A thank-you from the mentioning user after the action is recorded as `outcome_thanks` and never enters the state. Bot accounts and mentions in code, e-mail addresses and `@org/team` mentions are ignored, and logins are replaced by integer IDs.

[`examples/gharchive/build_sample.py`](examples/gharchive/build_sample.py) turns downloaded hourly GH Archive files into a small pseudonymised sample (logins, repository names and comment text removed). The sample itself is not yet in the repository: the automated development environment cannot reach GH Archive, so it has to be built from a manual download. The adapter is tested on an invented archive in `tests/test_gharchive.py`.

## Layout

```
cbpipe/schema.py          behavior-event schema and anti-leakage checks
cbpipe/synth.py           synthetic world generator
cbpipe/ingest.py          real-log adapter
cbpipe/gharchive.py       public-data adapter (GH Archive @-mention handoffs)
cbpipe/export_physical.py RL transitions and Gymnasium stub
cbpipe/export_social.py   agent policies, network and Mesa stub
cbpipe/export_bdt.py      digital twins and query API
cbpipe/validate.py        P1-P3 and exporter checks
cbpipe/experiments/       misspecified-generator experiment
cbpipe/cli.py             command-line interface
docs/usage.md             worked examples for each exporter
docs/api.md               API reference for the core functions
docs/design.md            design note: schema, anti-leakage rule, P1-P3 checks
examples/config.yaml      commented example configuration
examples/gharchive/       builder for a pseudonymised GH Archive sample
notebooks/                the original Colab notebook (v10)
tests/                    end-to-end tests
```

## Citation

Hayashi, K. (2026). A schema-unified pipeline for producing cooperation-behavior data consumable by Physical AI, social simulation, and behavioral digital twins. Preprint. https://doi.org/10.5281/zenodo.20918294

## License

MIT
