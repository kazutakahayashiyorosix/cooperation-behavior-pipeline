"""Checks that docs/api.md covers the public API and that the docs link to existing files."""
import os
import re

import cbpipe

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "docs")

PUBLIC = [n for n in dir(cbpipe) if not n.startswith("_")
          and not isinstance(getattr(cbpipe, n), type(cbpipe))]


def _read(name):
    with open(os.path.join(DOCS, name), encoding="utf-8") as f:
        return f.read()


def test_api_doc_mentions_every_public_name():
    api = _read("api.md")
    missing = [n for n in PUBLIC if f"`{n}" not in api]
    assert not missing, f"not documented in docs/api.md: {missing}"


def test_design_doc_lists_forbidden_state_names():
    design = _read("design.md")
    for name in cbpipe.FORBIDDEN_IN_STATE:
        assert f"`{name}`" in design


def test_relative_links_in_docs_exist():
    for name in ("api.md", "design.md", "usage.md"):
        for target in re.findall(r"\]\(([^)#:]+)(?:#[^)]*)?\)", _read(name)):
            assert os.path.exists(os.path.normpath(os.path.join(DOCS, target))), (name, target)
