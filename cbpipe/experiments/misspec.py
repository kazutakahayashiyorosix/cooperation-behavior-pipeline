"""Misspecified-generator experiment.

The generator gets an extra factor (``generation.w_hidden``) that drives the probability of
acting but is never written to the state. A model fit on the state is then misspecified: it
cannot see part of what causes the action. The experiment checks that the data properties
P1-P3 still hold and measures how the held-out AUC changes as the weight of the hidden factor
grows. Two kinds of hidden factor are tried (``generation.hidden_level``):

- ``exposure``: a fresh standard-normal value per exposure (an unobserved momentary state such
  as availability or mood). Nothing in the state can stand in for it, so AUC drops.
- ``member``: a persistent standard-normal trait per member. The state does not contain it, but
  the history features (past shares, replies and conversion) partly reveal it, because members
  with a high hidden trait act more often. On large worlds with long histories AUC can therefore
  stay level or even rise; the hidden trait is only hidden at the first exposures.

Run from the command line::

    python -m cbpipe.experiments.misspec --members 600 --posts 300
"""
import argparse
import copy
import json

from ..config import load_config
from ..schema import events_to_frame
from ..synth import YorosixWorld
from ..validate import run_data_protocols

DEFAULT_WEIGHTS = (0.0, 1.0, 2.0)
LEVELS = ("exposure", "member")


def run_misspec(cfg=None, weights=DEFAULT_WEIGHTS, level="exposure"):
    """Generate one world per hidden-factor weight and run the data protocols on each.

    `level` is ``"exposure"`` or ``"member"`` (see the module docstring). Returns a dict with
    one row per weight (action rate, P1-P3 pass flags, same-cluster AUC, logistic and
    gradient-boosted AUC) and the AUC drop of each row relative to the first row. The member
    population is the same for every weight; the hidden term changes which exposures turn
    into actions, so the random stream diverges from the baseline after the first difference.
    """
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}, got {level!r}")
    cfg = cfg if cfg is not None else load_config()
    rows = []
    for w in weights:
        c = copy.deepcopy(cfg)
        c["generation"]["w_hidden"] = float(w)
        c["generation"]["hidden_level"] = level
        df = events_to_frame(YorosixWorld(c).generate())
        r = run_data_protocols(df)
        rows.append({
            "level": level,
            "w_hidden": float(w),
            "action_rate": r["P1_nonaction_majority"]["action_rate"],
            "P1": r["P1_nonaction_majority"]["pass"],
            "P2": r["P2_context_effective"]["pass"],
            "P3": r["P3_label_independent"]["pass"],
            "same_cluster_auc": r["P3_label_independent"]["same_cluster_auc"],
            "logistic_auc": r["full_model_auc"],
            "gbm_auc": r["gbm_auc"],
        })
    base = rows[0]
    for row in rows:
        row["logistic_auc_drop"] = base["logistic_auc"] - row["logistic_auc"]
        row["gbm_auc_drop"] = base["gbm_auc"] - row["gbm_auc"]
    return {"rows": rows,
            "properties_hold": all(r["P1"] and r["P2"] and r["P3"] for r in rows)}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m cbpipe.experiments.misspec",
                                 description="hidden-factor misspecification experiment")
    ap.add_argument("--members", type=int, help="override world.n_members")
    ap.add_argument("--posts", type=int, help="override world.n_posts")
    ap.add_argument("--seed", type=int, help="override world.seed")
    ap.add_argument("--weights", type=float, nargs="+", default=list(DEFAULT_WEIGHTS),
                    help="hidden-factor weights to try (first one is the baseline)")
    ap.add_argument("--level", choices=LEVELS + ("both",), default="both",
                    help="kind of hidden factor (default: both)")
    ap.add_argument("--json", help="write the result to this JSON file")
    a = ap.parse_args(argv)
    cfg = load_config()
    for k, v in (("n_members", a.members), ("n_posts", a.posts), ("seed", a.seed)):
        if v is not None:
            cfg["world"][k] = v
    levels = LEVELS if a.level == "both" else (a.level,)
    res = {lv: run_misspec(cfg, a.weights, lv) for lv in levels}
    print(f"{'level':>8} {'w_hidden':>8} {'act rate':>8} {'P1':>5} {'P2':>5} {'P3':>5} "
          f"{'logit AUC':>9} {'GBM AUC':>8}")
    for lv in levels:
        for r in res[lv]["rows"]:
            print(f"{lv:>8} {r['w_hidden']:8.2f} {r['action_rate']:8.1%} {str(r['P1']):>5} "
                  f"{str(r['P2']):>5} {str(r['P3']):>5} {r['logistic_auc']:9.3f} {r['gbm_auc']:8.3f}")
    ok = all(res[lv]["properties_hold"] for lv in levels)
    print(f"P1-P3 hold for every weight: {ok}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=2)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
