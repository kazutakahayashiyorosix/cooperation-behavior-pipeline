"""Checks that paper/paper.md follows the JOSS paper format."""
import re
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / "paper"

REQUIRED_SECTIONS = [
    "Summary",
    "Statement of need",
    "State of the field",
    "Software design",
    "Research impact statement",
    "AI usage disclosure",
    "Acknowledgements",
    "References",
]


def _body():
    text = (PAPER / "paper.md").read_text(encoding="utf-8")
    assert text.startswith("---\n")
    _, front, body = text.split("---\n", 2)
    return front, body


def test_required_sections_in_order():
    _, body = _body()
    headings = re.findall(r"^# (.+)$", body, flags=re.M)
    assert headings == REQUIRED_SECTIONS


def test_word_count_within_joss_limits():
    _, body = _body()
    words = len(body.split())
    assert 750 <= words <= 1750, words


def test_front_matter_fields():
    front, _ = _body()
    for key in ("title:", "tags:", "authors:", "affiliations:", "date:", "bibliography:"):
        assert key in front
    assert "`" not in front.split("\n", 1)[0]  # no backticks in the title


def test_citations_resolve():
    _, body = _body()
    bib = (PAPER / "paper.bib").read_text(encoding="utf-8")
    keys = set(re.findall(r"^@\w+\{([^,]+),", bib, flags=re.M))
    cited = set(re.findall(r"\[@([A-Za-z0-9_]+)\]", body))
    assert cited, "no citations found"
    assert cited <= keys, cited - keys
