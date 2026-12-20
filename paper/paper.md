---
title: 'cbpipe: a schema-unified pipeline for cooperation-behavior data for reinforcement learning, agent-based simulation and behavioral digital twins'
tags:
  - Python
  - cooperation
  - behavioral data
  - agent-based modeling
  - reinforcement learning
  - digital twins
authors:
  - name: Kazutaka Hayashi
    orcid: 0009-0007-0052-0718
    affiliation: '1'
affiliations:
  - name: YOROSIX, Osaka, Japan
    index: 1
date: 21 December 2026
bibliography: paper.bib
---

# Summary

People help one another all the time: someone sees a request, answers it, passes it on to a friend, or does nothing. Records of these moments are valuable to researchers who build simulations of social behavior, software agents that assist people, and individual-level "digital twin" models, but each of these communities needs the data in a different shape. `cbpipe` is a Python package that turns such records into data that all three can use directly. Every record is first written into one common format, a behavior event, which holds what the person could see just before acting, what they did, and what happened afterwards. From that single format the package exports reinforcement-learning transitions, inputs for agent-based simulation and per-person behavioral models. The events can come from a built-in synthetic generator, whose true causal rules are known, from the CSV exports of a mutual-aid platform, or from public GitHub activity, so the downstream code is the same for synthetic and real data. An automated validation suite checks that the data have the properties these consumers need before anything is exported.

# Statement of need

Data on cooperative behavior is a missing input for several research communities. Agent-based modelers need behavioral rules estimated from observed helping, reinforcement-learning researchers building assistive agents need state-action-reward transitions, and digital-twin researchers need individual-level models that respond to context [@lin2024hdt]. Each community usually prepares its own data ad hoc, and the same three mistakes recur.

First, logs record only actions, so the much larger population of exposures that produced no action is lost, and a model cannot learn the boundary between acting and not acting. Second, behavior is represented by fixed per-person parameters, so a model cannot express that the same person helps in one context and not in another. Third, information that only exists after the action (such as thanks received) leaks into the features, or the label can be recovered from the rule used to build the candidate set, which inflates evaluation results. Evaluation frameworks for synthetic tabular data increasingly treat such leakage as a first-class concern [@lautrup2024syntheval].

`cbpipe` addresses these mistakes in one place and makes each of them testable. Its intended users are researchers in computational social science, agent-based modeling and cooperative AI who need a documented route from interaction logs to model-ready data, and who want to develop and test that route on synthetic data with a known ground truth before real data are available.

# State of the field

Mature tools exist for each consumer on its own. Gymnasium defines the standard interface for reinforcement-learning environments [@towers2024gymnasium] and D4RL established shared offline datasets for it [@fu2020d4rl]; Mesa is the main Python framework for agent-based models [@kazil2020mesa]; the Synthetic Data Vault learns generative models of relational tables [@patki2016sdv]; and domain-specific generators with ML-oriented schemas exist, for example for adaptive health interventions [@rastogi2023healthsyn]. None of them defines how a log of help requests should become an exposure-level record, which fields are forbidden because they are downstream of the action, or how to check that a dataset can support all three consumers at once.

We therefore built a thin layer that sits in front of these tools rather than contributing to any one of them. `cbpipe` writes Gymnasium-compatible transitions and a Mesa model stub instead of reimplementing either framework. Adding the schema and checks to Mesa or Gymnasium would tie them to one consumer, whereas the point of the package is that one validated event table feeds all three. A general synthetic-data library learns to imitate the joint distribution of existing tables; `cbpipe` instead generates data from an explicit, context-dependent behavioral model whose coefficients are saved, so that recovery of the true effects can be tested, and so that counterfactual worlds (for example, raised urgency) can be generated from the same seed.

# Software design

The central design decision is a single record type, `BehaviorEvent`, with one row per exposure rather than per action. The candidate set is the set of people who were shown a request, so non-actions are kept and the label is not implied by how candidates were chosen. An action is a type (none, reply, share) together with intensity, effort, speed and content, because a binary label cannot distinguish a one-word answer from a detailed one or a reply from a hand-on to someone else. The cost of this choice is size: on the default synthetic world about two thirds of the roughly $1.7 \times 10^5$ events are non-actions, which we accept because that boundary is what downstream models must learn.

Leakage is prevented twice. Every source builds the state only from information time-stamped before the exposure, and a fixed list of forbidden field names (thanks, outcomes, the action itself) is checked when each event is constructed and again before every export. The double check costs little and catches a whole class of mistakes by name even when an adapter is written carelessly.

Sources and consumers are decoupled through the event table. Sources are a synthetic generator (members with traits and context sensitivities, requests propagating through a network, actions drawn from a logistic model with a decaying load term), an adapter for platform CSV exports, and an adapter that maps @-mention handoffs in public GitHub issues from GH Archive [@gharchive] to the same schema. Consumers are three exporters: offline reinforcement-learning transitions with an environment stub, per-cluster policies with an initial network for agent-based simulation, and per-person twins with query and counterfactual functions. Adding a source or consumer does not change the others.

Validation is part of the pipeline rather than a separate step. `cbpipe run` generates or ingests data, exports all artifacts and writes a report, exiting with a non-zero code if a check fails. The data checks are P1 (non-actions are the majority), P2 (behavior depends on context, not only on the person) and P3 (a single structural feature such as same-cluster membership does not predict the label well), followed by per-exporter checks and, for synthetic data, a coefficient-recovery check. A misspecified-generator experiment shows the limits of these checks: with a hidden per-exposure factor P1-P3 still pass while the logistic AUC falls from 0.839 to 0.765, so the checks guarantee the shape of the data, not that the state contains every cause.

# Research impact statement

`cbpipe` is new and we do not yet know of research by others that uses it. Its near-term value rests on reproducible, checkable material. On the default synthetic world (seed 42) the non-action share is 68.8%, the same-cluster-only AUC is 0.58, a leakage-free logistic model reaches AUC 0.84 and a gradient-boosted model 0.85, recovered and true generating coefficients correlate at 0.77, and raising urgency by 0.3 raises the action rate from 31.2% to 37.4%. These figures describe the synthetic world and show that the pipeline preserves its properties end to end; they are not claims about real behavior. Every number is regenerated by one command, and the test suite, run in continuous integration, covers the generator, the three exporters, both real-data adapters (on invented data), the validation checks and the documentation. The method and its limitations are described in an accompanying preprint [@hayashi2026pipeline]. The GH Archive adapter lets anyone apply the pipeline to real, public cooperative behavior without access to platform data, and the platform adapter targets the export format of the YOROSIX mutual-aid platform, where the pipeline is intended to prepare data for future studies.

# AI usage disclosure

The core pipeline (schema, generator, adapters and exporters) was designed and written by the author, with AI assistance used for debugging. Packaging, the command-line interface, the GH Archive adapter, the misspecification experiment, tests, documentation and the drafting of this paper were prepared with substantial assistance from an AI coding assistant (Claude, Anthropic). The author reviewed all AI-generated code and text, and every reported number was checked by rerunning the pipeline and the test suite.

# Acknowledgements

The author leads YOROSIX, the mutual-aid platform whose export format the platform adapter targets.

# References
