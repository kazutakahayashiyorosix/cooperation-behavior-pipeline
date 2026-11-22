"""Checks that the files in examples/ stay in sync with the code."""
import copy
import os

from cbpipe import DEFAULT_CONFIG, load_config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLE = os.path.join(ROOT, "examples", "config.yaml")


def _keys(d, prefix=""):
    out = set()
    for k, v in d.items():
        out.add(prefix + k)
        if isinstance(v, dict):
            out |= _keys(v, prefix + k + ".")
    return out


def test_example_config_loads_and_only_changes_size_and_output():
    cfg = load_config(EXAMPLE)
    expected = copy.deepcopy(DEFAULT_CONFIG)
    expected["world"].update(n_members=600, n_posts=300)
    expected["output"]["dir"] = "cbpipe_example_output"
    assert cfg == expected


def test_example_config_uses_only_known_keys():
    import yaml
    with open(EXAMPLE) as f:
        user = yaml.safe_load(f)
    assert _keys(user) <= _keys(DEFAULT_CONFIG)
