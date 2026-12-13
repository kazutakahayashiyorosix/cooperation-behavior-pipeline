# Design note

This note explains the ideas behind `cbpipe` for people who want to use it on their own data or extend it: what an event is, which information may enter the state, how leakage is prevented, and what the P1-P3 checks do and do not guarantee. Function signatures are in [`api.md`](api.md); a worked example is in [`usage.md`](usage.md).

## One schema, three consumers

Reinforcement learning, agent-based simulation and behavioral digital twins usually get their data from separate, hand-built pipelines, so the three can disagree about what happened. In `cbpipe` all three are derived from one table of behavior events. Every event source (the synthetic generator, the platform-log adapter, the GH Archive adapter) writes this table, and every exporter reads only this table. Adding a data source means writing one adapter; the exporters and checks do not change.

## The event

An event is an **exposure**: person *u* sees request *r* at time *T*. It is not an action. Whether *u* then does something is the label of the event, and "nothing" is a valid and frequent label. Each event carries four groups of fields, in causal order:

```
state (known at T)  ->  action (none | reply | share, plus intensity, speed, effort, topic)  ->  outcomes (response, thanks)
```

- **State**: what could have been known at *T*: stable traits of the person, their behavior before *T*, properties of the request, and the relation between the person and the requester. Stored as a dict and flattened into `state__*` columns.
- **Action**: `none`, `reply` (helping directly) or `share` (handing the request on to others). An action also has a content: `intensity` (commitment), `speed`, `effort` and `content_topic`. These must be zero (or -1 for the topic) when the action is `none`.
- **Outcomes**: what happened because of the action, such as the requester responding or thanking. They exist for analysis and as targets, never as inputs.
- **Network context** (`tie_strength`, `netpos`, `cluster_id`) is copied outside the state so the simulation exporter can build a network from it.

### Why exposures, not actions

A log of actions alone answers "what did helpers do", not "when do people help". To learn the second, a model needs the cases where someone could have helped and did not. The candidate set is therefore every exposure, and the adapters are written so that non-responding exposures are kept: every platform visit, every GitHub @-mention, every synthetic exposure.

### State features

The state is not a fixed list; exporters use whatever `state__*` columns the source wrote. The three sources write:

| Source | State features |
|---|---|
| Synthetic (`YorosixWorld`) | person traits `u_influence`, `u_latent_coop`, `u_activity`, `u_netpos`, `u_sens_urgency`, `u_sens_tie`, `u_sens_time`, `u_sens_load`; history before *T* `past_shares`, `past_replies`, `past_exposures`, `past_conversion`, `past_act_this_topic`, `topic_recency_h`, `topic_affinity`; request `req_urgency`, `req_text_quality`, `time_match`, `topic_fit`; relation `tie_strength`, `same_cluster` |
| Platform logs (`ingest`) | history `past_shares`, `past_replies`, `past_exposures`, `past_conversion`; request `req_urgency`, `req_text_length`; visit `visit_dwell`, `visit_scroll`, `clicked_reply_button`, `ripple_depth` |
| GH Archive (`gharchive_ingest`) | history `past_shares`, `past_replies`, `past_exposures`, `past_conversion`, `requester_past_posts`; request and handoff `req_text_length`, `handoff_text_length`, `handoff_n_mentions`; relation `tie_strength` (earlier mentions between the two users) |

The synthetic list (`STATE_FEATURE_COLS` in `cbpipe/schema.py`) includes the person's latent traits, which only a simulator knows. They make the synthetic world fully observed except for noise and the load term (see below), which is what makes coefficient recovery possible.

## The anti-leakage rule

> A state feature may only contain information available before the exposure time *T*. Anything that happens because of the action (the action itself, responses, thanks) is never a state feature.

Leakage is the main way behavior datasets produce models that look good and are useless: if thanks received appear in the state, a model learns "people who were thanked had acted", which is true and worthless. The rule is enforced in two ways.

**By construction.** Every source builds the state at the moment of exposure from histories that are cut at *T*. The synthetic generator updates each member's history only after the event's state has been recorded. The two adapters sort each person's earlier events by time and count only those strictly before *T* (`bisect_left`), so an action at or after *T*, including the one being labelled, never enters its own state. Thanks are read only into `outcome_thanks`.

**By name.** `FORBIDDEN_IN_STATE` lists names that are known leaks: `past_thx_received`, `past_thx_given`, `outcome_response`, `outcome_thanks`, `action`, `label_act`. They are checked at three points: `BehaviorEvent.validate()` for each event when it is built, `assert_no_leak(df)` on the whole table before generation output is written, and `assert_no_leak(df)` again at the start of each exporter and of `run_data_protocols`.

The name check catches mistakes, not intent. It cannot tell whether a feature with an innocent name was computed from the future; that is what the construction rule and the tests (`tests/test_ingest.py`, `tests/test_gharchive.py` build events at known times and check the counts) are for. When you write an adapter, compute every state value from data strictly before *T* and add a test with an action placed just after *T*.

One judgement call is worth knowing about: the platform adapter keeps `visit_dwell`, `visit_scroll` and `clicked_reply_button` from the visit record. They describe the exposure itself rather than the person's past, so they are measured during the decision, not before it, and `clicked_reply_button` in particular is close to the reply label. They are kept because the platform logs record them at the visit, but for a strictly pre-exposure state, drop them before exporting.

## The synthetic generator

`YorosixWorld` draws a population of members (latent cooperativeness, sensitivities to urgency, tie, timing and load, activity, influence, cluster, bridge role, home topic) and posts requests one after another. Members in the requester's cluster and bridge members are exposed with a probability that rises with their activity. For each exposure the probability of sharing is

```
logit P(share) = beta0_share + w_latent_coop * latent_coop
               + w_urgency * sens_urgency * urgency
               + w_tie     * sens_tie     * tie
               + w_time    * sens_time    * time_match
               - w_load    * sens_load    * load
               + w_netpos  * netpos
               + w_topic   * topic_fit
               + Normal(0, noise_sd)  [+ w_hidden * hidden]
```

and the probability of replying (if not sharing) uses the same terms with `beta0_reply`. `load` grows with each action and decays with a 12-hour time constant; it is deliberately not in the state, so even a perfect model on the state is slightly misspecified. All weights are in `generation` in the config. `w_hidden` adds a factor that is never in the state, for the misspecification experiment; it is 0 by default, and the default world is unchanged by its presence.

The generator is built to have the properties checked below. Numbers obtained on it show that the pipeline preserves those properties end to end; they are not claims about real behavior.

## The P1-P3 checks

`run_data_protocols` holds out 20% of the requests (all events of a held-out request are in the test set, so a model cannot memorize a request) and computes:

| Check | Question | Test | Pass if |
|---|---|---|---|
| **P1** non-action majority | Does the data contain the exposures where nobody acted? | share of events with an action | < 0.5 |
| **P2** context dependence | Does the situation change the probability of acting, not just who the person is? | absolute standardized logistic coefficients of `req_urgency`, `u_sens_urgency` and `topic_fit`, summed | > 0.05 |
| **P3** label independence | Can the label be read off the rule that built the candidate set? | held-out AUC of a model on `same_cluster` alone | < 0.65 |

P3 targets a specific failure: if candidates were chosen as "members of the requester's community" and almost only they acted, a single structural flag would predict the label and any model would look good for the wrong reason.

The same call reports the held-out AUC of a logistic model and of gradient-boosted trees on all state features, and, for synthetic data with a config, the coefficient-recovery correlation.

What the checks do and do not tell you:

- They check the **shape** of the data, not that the state holds every cause. The misspecification experiment (README) adds a hidden cause; P1-P3 still pass.
- P2 and P3 look for specific column names. On a source without `same_cluster`, P3 uses an AUC of 0.5 and passes by default. On a source without `req_urgency`, `u_sens_urgency` and `topic_fit` (currently the GH Archive adapter), P2 cannot pass. Read the result for such sources as "not tested", not as a property of the data.
- The thresholds are fixed and were chosen for the synthetic world. They are a smoke test, not a statistical test.

## Exporter checks

`run_exporter_checks` checks that each export is usable, not that it is good:

- **RL**: the logged policy earns more reward per step than a uniformly random policy in the offline environment's reward rule.
- **Simulation**: replaying the global share policy on the logged states reproduces the logged share rate within 5 percentage points.
- **Digital twins**: raising `req_urgency` by `counterfactual.urgency_delta` raises the twins' mean predicted share probability. Without a `req_urgency` feature the check reports `counterfactual_supported: False`.

`cbpipe validate` fails (exit code 1) if any data or exporter check fails.

## Known limitations

- `cbpipe validate` and `cbpipe run` currently stop with a `KeyError` on data whose state has no `req_urgency` (for example GH Archive data), because the command-line summary reads `direction_correct`, which the twin check omits in that case. `validation_report.json` is written before the error. The Python functions are not affected.
- The exported Mesa model needs Mesa 2 (`mesa.time` was removed in Mesa 3).
- Real-data state features differ by source, so models trained on one source cannot be applied to another without mapping the features.
