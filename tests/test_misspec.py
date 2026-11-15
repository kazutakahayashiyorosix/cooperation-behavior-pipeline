"""Tests for the misspecified-generator experiment (small synthetic world)."""
import pytest

from cbpipe import YorosixWorld, events_to_frame, load_config, state_columns
from cbpipe.experiments.misspec import run_misspec


@pytest.fixture(scope="module")
def cfg():
    return load_config(world={"n_members": 600, "n_posts": 300, "seed": 7})


def test_hidden_off_keeps_default_world(cfg):
    # With w_hidden = 0 the generator must reproduce the default world exactly, whatever the level.
    base = events_to_frame(YorosixWorld(cfg).generate())
    for level in ("member", "exposure"):
        c = load_config(world=cfg["world"], generation={"w_hidden": 0.0, "hidden_level": level})
        assert events_to_frame(YorosixWorld(c).generate()).equals(base)


def test_hidden_factor_not_in_state(cfg):
    c = load_config(world=cfg["world"], generation={"w_hidden": 2.0, "hidden_level": "exposure"})
    df = events_to_frame(YorosixWorld(c).generate())
    assert not any("hidden" in col for col in state_columns(df))


def test_unknown_level_rejected(cfg):
    c = load_config(world=cfg["world"], generation={"w_hidden": 1.0, "hidden_level": "bogus"})
    with pytest.raises(ValueError):
        YorosixWorld(c).generate()
    with pytest.raises(ValueError):
        run_misspec(cfg, (0.0,), level="bogus")


def test_exposure_hidden_factor_drops_auc(cfg):
    res = run_misspec(cfg, (0.0, 2.0), level="exposure")
    assert res["properties_hold"]
    base, mis = res["rows"]
    assert mis["logistic_auc_drop"] > 0.05
    assert mis["gbm_auc_drop"] > 0.05
    assert base["logistic_auc_drop"] == 0.0


def test_member_hidden_factor_keeps_properties(cfg):
    # A persistent hidden trait is partly revealed by the history features, so its effect on
    # AUC depends on history length; we only require that P1-P3 still hold.
    res = run_misspec(cfg, (0.0, 2.0), level="member")
    assert res["properties_hold"]
