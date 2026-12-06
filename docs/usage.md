# Using cbpipe

This guide walks through one small synthetic world and then uses each of the three exporters. Every command and number below was produced with cbpipe 0.11.0 (unchanged from 0.10.0) on the example configuration (`examples/config.yaml`: 600 members, 300 posts, seed 42). Model outputs can differ slightly with other versions of scikit-learn.

## 1. Install

```bash
pip install -e .            # core
pip install -e ".[rl,abm]"  # optional: gymnasium and mesa, needed only to run the exported stubs
```

The exported Mesa stub uses `mesa.time.RandomActivation`, which was removed in Mesa 3. To run it, install Mesa 2 (`pip install "mesa<3"`). The exporters themselves do not import gymnasium or mesa.

## 2. Configuration

cbpipe starts from the defaults in `cbpipe/config.py`. A YAML or JSON file passed with `--config` is merged into them, so it only needs the keys you want to change. `examples/config.yaml` lists every key with its default value, except that the world is small:

```bash
cbpipe run --config examples/config.yaml
```

Command-line flags override the file:

```bash
cbpipe run --config examples/config.yaml --seed 7 --out demo_seed7
```

From Python the same merge is done by `load_config`, which also accepts keyword overrides:

```python
from cbpipe import load_config
cfg = load_config("examples/config.yaml", output={"dir": "demo"})
```

## 3. Generate events

```bash
cbpipe generate --config examples/config.yaml --out demo
```

```
generated 3228 events; acted 30.9%, non-action 69.1%
counterfactual: act rate 30.9% -> 35.8%
```

This writes `demo/events.parquet`: one row per exposure (a member seeing a request), with the action taken (`none`, `reply` or `share`), the `state__*` columns observable at that moment, and post-action outcome columns. It also writes `counterfactual_summary.json`, the action rate when every request is regenerated with urgency raised by `counterfactual.urgency_delta`.

In Python:

```python
import os
from cbpipe import YorosixWorld, events_to_frame, assert_no_leak

os.makedirs("demo", exist_ok=True)
world = YorosixWorld(cfg)
df = events_to_frame(world.generate())
assert_no_leak(df)          # raises if a post-action quantity is in the state
```

`df` is the input to all three exporters. Data from `cbpipe ingest` has the same columns, so everything below works on it unchanged (except that `social_sim_export` then rebuilds the network from the events, see section 5).

## 4. Reinforcement learning: `physical_ai_export`

```python
from cbpipe import physical_ai_export
r = physical_ai_export(df, cfg, "demo")
# {'transitions': 'demo/transitions.parquet', 'env_stub': 'demo/env_stub.py',
#  'n_transitions': 3228, 'state_dim': 21, 'n_actors': 502}
```

Each actor's events, sorted by time, form one trajectory. `transitions.parquet` has one row per event:

| Column | Meaning |
|---|---|
| `actor_id` | the member |
| `s__state__*` | 21 state features at the exposure |
| `action_id` | 0 = none, 1 = reply, 2 = share |
| `reward` | from `exporters.physical_ai` (share 1.0, reply 0.5, none 0.0) |
| `ns__state__*` | state of the same actor's next exposure (zeros at the end) |
| `done` | 1 on the actor's last exposure |

Load it as an offline Gymnasium environment (requires `gymnasium`):

```python
import sys; sys.path.insert(0, "demo")
from env_stub import YorosixOfflineEnv

env = YorosixOfflineEnv("demo/transitions.parquet")
obs, info = env.reset()                       # obs.shape == (21,)
obs, reward, terminated, truncated, info = env.step(0)
```

The environment replays the logged rows in order and gives the logged reward only when the chosen action equals the logged one. It is meant for behavior cloning and offline RL, not for online exploration. For most offline RL libraries it is simpler to read `transitions.parquet` directly into arrays.

## 5. Agent-based simulation: `social_sim_export`

```python
from cbpipe import social_sim_export
r = social_sim_export(df, cfg, "demo", world=world)
# {'policies': 'demo/agent_policies.json', 'network': 'demo/init_network.graphml',
#  'mesa_model': 'demo/mesa_model.py', 'n_agents': 600, 'n_cluster_policies': 20}
```

- `agent_policies.json`: logistic coefficients for P(share | state), one global set and one per cluster with enough data, plus `feature_order`.
- `init_network.graphml`: a ring inside each cluster plus a ring connecting the bridge members, with a `cluster` attribute on each node. With `world=None` the rings are rebuilt from the events, and only members who appear as actors are included. This happens for ingested data and for the separate `cbpipe export` command, which reads only `events.parquet` (502 agents here, against 600 from `cbpipe run`).
- `mesa_model.py`: a minimal Mesa 2 model that creates one agent per node with its cluster's policy.

scikit-learn may print `ConvergenceWarning` while fitting the policies on unscaled features; the coefficients are still usable and the reproduction check below passes.

Run the model (requires Mesa 2):

```python
import sys; sys.path.insert(0, "demo")
import numpy as np
from mesa_model import YorosixModel

model = YorosixModel("demo/agent_policies.json", "demo/init_network.graphml")
agent = next(iter(model.schedule.agents))
state = np.zeros(len(model.order))            # a state vector in feature_order
agent.act(state)                              # True if the agent shares
```

The stub only wires policies to agents; `step()` does not yet create requests. Write the request process of your simulation in a subclass and call `agent.act(state)` for each exposure.

## 6. Behavioral digital twins: `bdt_export`

```python
from cbpipe import bdt_export, TwinRegistry
r = bdt_export(df, cfg, "demo")
# {'twins': 'demo/digital_twins.pkl', 'api': 'demo/twin_api.py',
#  'n_twins': 502, 'state_dim': 21}

twin = TwinRegistry("demo/digital_twins.pkl")
aid = next(iter(twin.prof))                   # any member who appears as an actor
twin.query(aid, {"req_urgency": 0.5, "tie_strength": 0.6})
# {'action_dist': {'none': ..., 'reply': ..., 'share': ...},
#  'if_acted': {'intensity': ..., 'effort': ..., 'speed': ...}}
twin.counterfactual(aid, {"req_urgency": 0.5, "tie_strength": 0.6}, urgency_delta=0.3)
# {'base': {...}, 'counterfactual': {...}}
```

One gradient-boosted model is shared by all twins; a twin is that model with the member's fixed `u_*` attributes filled in. The context may use names with or without the `state__` prefix. Any state feature not given in the context or the profile is set to 0, so pass a full context (for example a row of `df`) when the numbers matter: a sparse context such as the one above puts the twin far from the training data, and its predictions there are not reliable. `demo/twin_api.py` contains the same `TwinRegistry` class for use without installing cbpipe.

## 7. Validate

```bash
cbpipe validate --config examples/config.yaml --out demo
```

```
P1 non-action majority: True
P2 context dependence:  True
P3 label independence:  True (same-cluster AUC 0.608)
full-model AUC:         0.8609 (logistic)
gradient-boosted AUC:   0.8358
coefficient recovery:   r = 0.843 (recovered vs true generating weights)
exporters: physical_ai learnable=True, social_sim reproduced=True, bdt counterfactual direction=True
```

`validate` reads `demo/events.parquet` and the exported files, writes `validation_report.json` and exits with code 1 if any check fails. `cbpipe run` does generate, export and validate in one step. The checks are described in the README.

## 8. Your own data

`cbpipe ingest --data-dir DIR --out real` reads CSV exports named `<table>_export_<suffix>.csv` (the last one in sort order is used) or `<table>_export.csv`. Only `request_visits_export` is required (columns `request_id`, `visitor_user_id`, `created_at`, optionally `action_taken`, `dwell_time_seconds`, `scrolled_percentage`, `ripple_depth`); `share_links_export`, `replies_export`, `thanks_logs_export`, `request_metadata_export` and `posts_export` are used when present. Every visit with a known visitor becomes a candidate event, and its state is built only from that member's activity before the visit. `tests/test_ingest.py` writes a small set of invented exports and is the best reference for the expected columns. Then run `cbpipe export --out real` and `cbpipe validate --out real`.

## 9. Public GitHub data

Download one or more hourly files from GH Archive (for example `https://data.gharchive.org/2024-01-15-10.json.gz`) and run

```bash
cbpipe ingest-gharchive --gharchive 2024-01-15-1*.json.gz --out gh --window-hours 168
cbpipe export   --out gh
cbpipe validate --out gh
```

or, from Python, `gharchive_ingest(paths, out_path=None, window_hours=168.0, drop_censored=False)`. Each @-mention in an issue body or comment becomes one event for the mentioned user; the README describes the labels. With only a few hours of data, many mentions have not yet had time to be answered; `drop_censored=True` drops mentions whose window runs past the last record. To keep a shareable sample without logins or text, use

```bash
python examples/gharchive/build_sample.py 2024-01-15-1*.json.gz --out examples/gharchive/sample.jsonl.gz --max-issues 200
```

The sample can be passed to `ingest-gharchive` like the original files and gives the same events.
