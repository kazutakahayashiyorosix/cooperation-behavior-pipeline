# API reference

This page lists the public Python API of `cbpipe` 0.11.0: every name importable from the top-level package, plus the GH Archive helpers and the misspecification experiment. [`usage.md`](usage.md) shows the same functions in a worked example, and [`design.md`](design.md) explains the schema and the checks they implement.

```python
from cbpipe import (
    BehaviorEvent, events_to_frame, state_columns, assert_no_leak, FORBIDDEN_IN_STATE,  # schema
    DEFAULT_CONFIG, load_config,                                                       # configuration
    YorosixWorld,                                                                      # synthetic data
    ingest, gharchive_ingest,                                                          # real / public data
    physical_ai_export, social_sim_export, bdt_export, TwinRegistry,                   # exporters
    run_data_protocols, run_exporter_checks, coefficient_recovery,                     # validation
)
```

The typical flow is: build an events DataFrame (`YorosixWorld(cfg).generate()` + `events_to_frame`, or `ingest`, or `gharchive_ingest`), pass it with a config and an output directory to the three exporters, then validate.

## Schema (`cbpipe.schema`)

### `BehaviorEvent`

Dataclass for one exposure: a person seeing a request at a time, and what they did about it.

| Field | Type | Meaning |
|---|---|---|
| `event_id` | int | unique event ID |
| `timestamp` | str | time of the exposure (T) |
| `actor_id` | int | the exposed person |
| `request_id` | int | the request they were exposed to |
| `state` | dict | features observable at T (see [design.md](design.md#state-features)) |
| `action` | str | `"none"`, `"reply"` or `"share"` |
| `intensity`, `speed`, `effort` | float, default 0.0 | content of the action, in 0..1; must be 0 when `action == "none"` |
| `content_topic` | int, default -1 | topic of the help given; -1 when not acting |
| `outcome_response`, `outcome_thanks` | int, default 0 | downstream outcomes (after the action) |
| `tie_strength`, `netpos` | float, default 0.0 | network context, also kept outside the state for the exporters |
| `cluster_id` | int, default -1 | community of the actor; -1 if unknown |

`BehaviorEvent.validate()` raises `ValueError` if a name in `FORBIDDEN_IN_STATE` is a key of `state`, if `action` is not one of the three actions, or if a `"none"` event has non-zero `intensity` or `effort`. It returns `True` otherwise. All three event sources call it on every event.

### `events_to_frame(events) -> pandas.DataFrame`

Flattens a list of `BehaviorEvent` into one row per event. Columns: `event_id`, `timestamp`, `actor_id`, `request_id`, `action`, `action_id` (0 = none, 1 = reply, 2 = share), `act_intensity`, `act_content_topic`, `act_speed`, `act_effort`, `outcome_response`, `outcome_thanks`, `tie_strength`, `netpos`, `cluster_id`, and one `state__<name>` column per state key. This DataFrame is the input to every exporter and check.

### `state_columns(df) -> list[str]`

The `state__*` columns of `df`, in column order. Exporters use exactly these columns as model inputs, so the state dimension follows whatever the event source put in the state.

### `assert_no_leak(df) -> True`

Raises `ValueError` if any `state__<name>` column has a `<name>` in `FORBIDDEN_IN_STATE`. Called by every exporter and by `run_data_protocols` before they touch the data.

### `FORBIDDEN_IN_STATE`

List of names that must never be state features: `past_thx_received`, `past_thx_given`, `outcome_response`, `outcome_thanks`, `action`, `label_act`.

## Configuration (`cbpipe.config`)

### `DEFAULT_CONFIG`

Nested dict with the sections `world` (size and seed), `generation` (weights of the generating equation, including `w_hidden` / `hidden_level` for the misspecification experiment), `counterfactual`, `output` and `exporters`. Every key is listed with its default in [`examples/config.yaml`](../examples/config.yaml).

### `load_config(path=None, **overrides) -> dict`

Returns a deep copy of `DEFAULT_CONFIG`, recursively updated first from the YAML (`.yml`/`.yaml`) or JSON file at `path`, then from keyword overrides, for example `load_config(world={"n_members": 600}, output={"dir": "demo"})`. Only the given keys change; nested sections are merged, not replaced.

## Event sources

### `YorosixWorld(cfg)`

Synthetic world generator (`cbpipe.synth`). The constructor draws the member population from `cfg["world"]["seed"]`: latent cooperativeness, sensitivities, activity, influence, cluster, bridge membership and home topic.

- `generate(urgency_shift=0.0) -> list[BehaviorEvent]`: posts `n_posts` requests in sequence. For each request, members of the requester's cluster and bridge members are exposed with a probability that grows with their activity; each exposure becomes one event whose state is computed from information before the exposure, and whose action is sampled from the generating equation (see [design.md](design.md#the-synthetic-generator)). `urgency_shift > 0` adds that amount to every request's urgency (clipped to 1) and uses a different random stream, giving the counterfactual world used by `cbpipe generate`.
- Attributes used by the exporters: `cluster_members` (cluster ID to member IDs), `bridges` (member IDs), `netpos` (member ID to network position in 0..1).

### `ingest(data_dir, out_path=None) -> pandas.DataFrame`

Real-log adapter (`cbpipe.ingest`) for CSV exports of a mutual-aid platform. Reads the newest `<table>_export_*.csv` (or `<table>_export.csv`) in `data_dir` for each of `request_visits`, `share_links`, `replies`, `thanks_logs`, `request_metadata` and `posts`; only `request_visits` is required. Every visit with a known visitor is one event. Writes the events to `out_path` as parquet if given, prints a short summary and returns the DataFrame. Raises `ValueError` if there are no visits. The expected columns are documented in [usage.md](usage.md#8-your-own-data) and exercised in `tests/test_ingest.py`.

### `gharchive_ingest(paths, out_path=None, window_hours=168.0, drop_censored=False) -> pandas.DataFrame`

Public-data adapter (`cbpipe.gharchive`) that maps @-mention handoffs in GitHub issues to events. `paths` is one path or a list of GH Archive `.json` / `.json.gz` files. `window_hours` is how long after a mention a comment still counts as the response; `drop_censored=True` drops mentions whose window runs past the last record. Logins are replaced by integer IDs in order of first appearance. Writes parquet to `out_path` if given and returns the DataFrame. Raises `ValueError` if the files contain no issue or issue-comment events. The labelling rules are in the [README](../README.md#public-data-github--mention-handoffs).

Helpers in the same module:

- `read_gharchive(paths) -> pandas.DataFrame`: one row per issue opening or issue comment (`issue`, `kind`, `author`, `time`, `body`, `body_length`), sorted by time; bot accounts are skipped.
- `extract_mentions(text) -> list[str]`: lower-cased logins @-mentioned in `text`, in order, without duplicates, ignoring code spans, e-mail addresses and `@org/team` mentions.

## Exporters

All three take the events DataFrame, the config and an existing output directory, call `assert_no_leak` first, write files into the directory and return a dict describing what they wrote.

### `physical_ai_export(df, cfg, out_dir) -> dict`

Reinforcement-learning export (`cbpipe.export_physical`). Sorts events by actor and time and writes `transitions.parquet` with columns `actor_id`, `s__state__*`, `action_id`, `reward`, `ns__state__*` and `done`. The next state is the same actor's next event; `done = 1` and the next state is all zeros at the end of each actor's trajectory. Rewards come from `cfg["exporters"]["physical_ai"]` (`reward_none`, `reward_reply`, `reward_share`). Also writes `env_stub.py`, an offline Gymnasium environment (`YorosixOfflineEnv`) that replays the transitions and pays the logged reward when the agent's action matches the logged one. Returns `transitions`, `env_stub`, `n_transitions`, `state_dim`, `n_actors`.

### `social_sim_export(df, cfg, out_dir, world=None) -> dict`

Agent-based simulation export (`cbpipe.export_social`). Fits a logistic model of P(share) on the state, globally and for each cluster with at least 50 events and both outcomes, and writes the coefficients to `agent_policies.json` (`feature_order`, `global`, `per_cluster`). Writes `init_network.graphml`: with `world`, a ring inside each cluster plus a ring over the bridge members; without it, a ring inside each `cluster_id` found in the events. Also writes `mesa_model.py` (`YorosixModel`, which needs Mesa 2). Returns `policies`, `network`, `mesa_model`, `n_agents`, `n_cluster_policies`.

### `bdt_export(df, cfg, out_dir) -> dict`

Behavioral-digital-twin export (`cbpipe.export_bdt`). Trains one gradient-boosted classifier for none/reply/share on the state, plus regressors for intensity, effort and speed on the events with an action (only if there are at least 50). Each actor's `state__u_*` columns, taken from their first event, are their twin profile. Writes `digital_twins.pkl` and a standalone `twin_api.py`. Returns `twins`, `api`, `n_twins`, `state_dim`.

### `TwinRegistry(path)`

Loads `digital_twins.pkl`.

- `query(actor_id, context) -> dict`: builds a feature vector from the actor's profile, then from `context` (keys with or without the `state__` prefix), and fills every remaining feature with 0.0. Returns `{"action_dist": {"none": p, "reply": p, "share": p}}` and, if the twin has the regression heads, `"if_acted": {"intensity", "effort", "speed"}`. Values are rounded to three decimals (the exported `twin_api.py` does not round). Because missing features default to 0.0, pass every context feature you care about; an unknown `actor_id` gets an empty profile.
- `counterfactual(actor_id, base_context, urgency_delta=0.3) -> dict`: `{"base": query(...), "counterfactual": query(...)}` with `req_urgency` raised by `urgency_delta` (capped at 1; 0.5 is assumed if the base context has none).
- `prof`: dict of actor ID to profile, useful to list the available twins.

## Validation (`cbpipe.validate`)

### `run_data_protocols(df, cfg=None) -> dict`

Runs the data checks described in [design.md](design.md#the-p1-p3-checks) on a held-out split of 20% of the requests (fixed seed). Returns

```python
{
    "P1_nonaction_majority": {"action_rate": float, "pass": bool},
    "P2_context_effective": {"pass": bool},
    "P3_label_independent": {"same_cluster_auc": float, "pass": bool},
    "full_model_auc": float,   # standardized, class-balanced logistic regression on all state features
    "gbm_auc": float,          # HistGradientBoostingClassifier on the same features and split
    "coef_recovery": {...},    # only if cfg is given and df has the synthetic generator's features
}
```

### `coefficient_recovery(df, cfg) -> dict`

Fits an unregularized logistic model on the six generating-equation terms that can be rebuilt from the state and compares the coefficients with the weights in `cfg["generation"]`. Returns `terms`, `recovered` and `true` (term name to coefficient) and `correlation` (Pearson r). Needs the synthetic state features; `has_recovery_features(df)` tells whether they are present.

### `run_exporter_checks(df, cfg, out_dir) -> dict`

Reads the files written by the three exporters in `out_dir` and returns one sanity check per exporter:

- `physical_ai`: `data_policy_reward`, `random_policy_reward`, `learnable` (data policy earns more than a uniformly random one).
- `social_sim`: `real_share_rate`, `simulated_share_rate`, `abs_diff`, `reproduced` (global policy replays the share rate within 0.05).
- `bdt`: `share_prob_base`, `share_prob_cf`, `lift`, `direction_correct` (raising `req_urgency` by `cfg["counterfactual"]["urgency_delta"]` raises the predicted share probability). If the state has no `req_urgency`, the result is only `{"counterfactual_supported": False}`.

## Misspecification experiment (`cbpipe.experiments.misspec`)

### `run_misspec(cfg=None, weights=(0.0, 1.0, 2.0), level="exposure") -> dict`

Generates one world per hidden-factor weight (`level` is `"exposure"` or `"member"`) and runs `run_data_protocols` on each. Returns `rows` (one dict per weight with `action_rate`, `P1`, `P2`, `P3`, `same_cluster_auc`, `logistic_auc`, `gbm_auc` and the AUC drops relative to the first weight) and `properties_hold`. Command line: `python -m cbpipe.experiments.misspec --help`.

## Command line

`cbpipe {generate,ingest,ingest-gharchive,export,validate,run}` with `--config`, `--out`, `--members`, `--posts`, `--seed`, `--data-dir` (ingest), `--gharchive FILE...` and `--window-hours` (ingest-gharchive). Every command works in the output directory (`--out`, default `cbpipe_output`) and reads or writes `events.parquet` there. `validate` and `run` write `validation_report.json` and exit with code 1 if a check fails. See `cbpipe --help` and [usage.md](usage.md).
