"""Tests for the GH Archive @-mention adapter on a tiny invented archive.

All logins, repositories and texts below are invented and written in the test;
no downloaded GitHub data is used.
"""
import gzip
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from cbpipe import assert_no_leak, gharchive_ingest
from cbpipe.cli import main
from cbpipe.gharchive import extract_mentions
from cbpipe.schema import FORBIDDEN_IN_STATE, state_columns

ROOT = Path(__file__).resolve().parents[1]


def _issue(login, repo, num, t, body):
    return {"type": "IssuesEvent", "actor": {"login": login}, "repo": {"name": repo},
            "created_at": t, "payload": {"action": "opened",
                                         "issue": {"number": num, "body": body}}}


def _comment(login, repo, num, t, body):
    return {"type": "IssueCommentEvent", "actor": {"login": login}, "repo": {"name": repo},
            "created_at": t, "payload": {"action": "created", "issue": {"number": num},
                                         "comment": {"body": body}}}


RECORDS = [
    # issue 1: alice hands off to bob; bob replies; alice thanks
    _issue("alice", "demo/one", 1, "2026-01-01T09:00:00Z", "Crash on start, @bob can you look?"),
    _comment("bob", "demo/one", 1, "2026-01-01T10:00:00Z", "Reproduced, fix coming."),
    _comment("alice", "demo/one", 1, "2026-01-01T11:00:00Z", "Thanks a lot!"),
    # issue 2: alice mentions carol (never answers) and dave, who hands on to erin
    _issue("alice", "demo/one", 2, "2026-01-02T09:00:00Z", "@carol @dave docs are out of date"),
    _comment("dave", "demo/one", 2, "2026-01-02T12:00:00Z", "@erin owns the docs"),
    # a bot comment with a mention is ignored entirely
    _comment("helper[bot]", "demo/one", 2, "2026-01-02T12:30:00Z", "@carol ping"),
    # mentions in code, e-mail addresses and team mentions are not handoffs
    _comment("erin", "demo/one", 2, "2026-01-02T13:00:00Z",
             "see `@carol` and mail x@example.org, cc @demo/core"),
    # issue 3 (other repo, same number): bob mentioned twice before replying once
    _issue("frank", "demo/two", 1, "2026-01-03T09:00:00Z", "@bob question"),
    _comment("frank", "demo/two", 1, "2026-01-03T10:00:00Z", "@bob any news?"),
    _comment("bob", "demo/two", 1, "2026-01-03T11:00:00Z", "Answered in the wiki."),
    # bob is mentioned late: his answer comes after the 168 h window
    _comment("frank", "demo/two", 1, "2026-01-04T09:00:00Z", "@bob one more thing"),
    _comment("bob", "demo/two", 1, "2026-01-12T09:00:00Z", "sorry, late"),
    # unrelated event types are skipped
    {"type": "WatchEvent", "actor": {"login": "zed"}, "repo": {"name": "demo/one"},
     "created_at": "2026-01-02T00:00:00Z", "payload": {"action": "started"}},
]


@pytest.fixture
def archive(tmp_path):
    p = tmp_path / "2026-01-01-0.json.gz"
    with gzip.open(p, "wt", encoding="utf-8") as fh:
        for r in RECORDS:
            fh.write(json.dumps(r) + "\n")
    return p


def test_extract_mentions():
    assert extract_mentions("hi @Bob and @bob, @carol-x.") == ["bob", "carol-x"]
    assert extract_mentions("```\n@a\n``` `@b` x@c.org @org/team") == []
    assert extract_mentions("") == []


def test_candidate_set_and_action_labels(archive):
    df = gharchive_ingest(archive)
    # mentions: bob(i1), carol(i2), dave(i2), erin(i2), bob x3 (i3); bot and code mentions dropped
    assert len(df) == 7
    acts = df.action.tolist()
    assert acts == ["reply", "none", "share", "reply", "none", "reply", "none"]
    # non-acting exposures are kept; erin replied (her comment only mentions code/team)
    assert (df.action == "none").sum() == 3
    # repo-qualified issues: demo/one#1 and demo/two#1 are different requests
    assert df.request_id.nunique() == 3
    # first mention of bob on issue 3 is closed by the second mention, so the
    # answer is attributed to the later exposure only
    i3 = df[df.request_id == 3]
    assert i3.action.tolist() == ["none", "reply", "none"]
    assert (df.outcome_response == (df.action != "none").astype(int)).all()


def test_outcome_thanks_is_downstream(archive):
    df = gharchive_ingest(archive)
    assert df.outcome_thanks.tolist() == [1, 0, 0, 0, 0, 0, 0]


def test_state_uses_only_events_before_mention(archive):
    df = gharchive_ingest(archive)
    first = df.iloc[0]                      # bob, 01-01 09:00: nothing before
    assert first.state__past_exposures == 0
    assert first.state__past_replies == 0
    assert first.state__tie_strength == 0
    later = df.iloc[5]                      # bob, 01-03 10:00
    assert later.state__past_exposures == 2           # two earlier mentions
    assert later.state__past_replies == 1             # his 01-01 reply only
    assert later.state__past_conversion == pytest.approx(0.5)
    assert later.state__tie_strength == 1             # frank mentioned him at 09:00
    dave = df.iloc[2]
    assert dave.state__handoff_n_mentions == 2
    assert dave.state__req_text_length == len("@carol @dave docs are out of date")
    # actors are pseudonymous integers, no logins in the output
    assert df.actor_id.dtype.kind == "i"
    assert not any(df.astype(str).apply(lambda c: c.str.contains("alice|bob")).any())


def test_no_leak_and_window(archive):
    df = gharchive_ingest(archive)
    assert assert_no_leak(df)
    bare = {c.replace("state__", "") for c in state_columns(df)}
    assert not bare & set(FORBIDDEN_IN_STATE)
    # a wider window turns the late answer into a reply
    wide = gharchive_ingest(archive, window_hours=24 * 30)
    assert wide.action.iloc[-1] == "reply"
    # censoring: with a 9-day window only the last mention's window runs past the
    # end of the archive (01-12 09:00), so only that exposure is dropped
    assert len(gharchive_ingest(archive, drop_censored=True)) == 7
    assert len(gharchive_ingest(archive, window_hours=216, drop_censored=True)) == 6


def test_empty_input_raises(tmp_path):
    p = tmp_path / "empty.json"
    p.write_text(json.dumps({"type": "WatchEvent", "payload": {}}) + "\n")
    with pytest.raises(ValueError):
        gharchive_ingest(p)


def test_cli_and_sample_builder(archive, tmp_path):
    out = tmp_path / "out"
    main(["ingest-gharchive", "--gharchive", str(archive), "--out", str(out)])
    assert len(pd.read_parquet(out / "events.parquet")) == 7

    sample = tmp_path / "sample.jsonl.gz"
    subprocess.run([sys.executable, str(ROOT / "examples/gharchive/build_sample.py"),
                    str(archive), "--out", str(sample)], check=True)
    text = gzip.open(sample, "rt").read()
    for name in ("alice", "bob", "carol", "dave", "erin", "frank", "demo/", "Crash"):
        assert name not in text
    # the pseudonymised sample yields the same events
    a, b = gharchive_ingest(archive), gharchive_ingest(sample)
    cols = ["action", "outcome_thanks", "state__past_exposures", "state__tie_strength",
            "state__req_text_length", "state__handoff_text_length"]
    pd.testing.assert_frame_equal(a[cols], b[cols])
