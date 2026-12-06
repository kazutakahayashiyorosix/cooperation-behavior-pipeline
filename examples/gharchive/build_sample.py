"""Build a small, pseudonymised sample from public GH Archive files.

Usage (download one or more hourly files from https://www.gharchive.org first):

    python examples/gharchive/build_sample.py 2024-01-15-{10..13}.json.gz \
        --out examples/gharchive/sample.jsonl.gz --max-issues 200

The output keeps only issue openings and issue comments on issues that contain at
least one @-mention handoff, and removes everything that identifies a person or
project: logins become user0001, user0002, ...; repositories become repo001, ...;
bodies are reduced to the (pseudonymised) mentions plus a "thanks" token when the
original thanked someone; the original length is kept as `body_length`.
The result can be read directly by `cbpipe.gharchive.gharchive_ingest`.
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cbpipe.gharchive import _THANKS, extract_mentions, read_gharchive  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("inputs", nargs="+", help="GH Archive .json.gz files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-issues", type=int, default=200)
    a = ap.parse_args(argv)

    posts = read_gharchive(a.inputs)
    posts["mentions"] = [extract_mentions(b) for b in posts["body"]]
    with_handoff = posts.loc[[bool(m) for m in posts["mentions"]], "issue"].unique()
    keep = set(with_handoff[: a.max_issues])
    posts = posts[posts["issue"].isin(keep)]

    users, repos = {}, {}
    def pu(login):
        return users.setdefault(login, f"user{len(users) + 1:04d}")
    def pr(repo):
        return repos.setdefault(repo, f"repo{len(repos) + 1:03d}")

    n = 0
    with gzip.open(a.out, "wt", encoding="utf-8") as fh:
        for r in posts.itertuples(index=False):
            repo, num = r.issue.rsplit("#", 1)
            body = " ".join("@" + pu(m) for m in r.mentions)
            if _THANKS.search(r.body or ""):
                body = (body + " thanks").strip()
            item = {"body": body, "body_length": int(r.body_length)}
            issue = {"number": int(num)}
            if r.kind == "issue":
                typ, payload = "IssuesEvent", {"action": "opened", "issue": {**issue, **item}}
            else:
                typ, payload = "IssueCommentEvent", {"action": "created", "issue": issue, "comment": item}
            fh.write(json.dumps({"type": typ, "actor": {"login": pu(r.author)},
                                 "repo": {"name": pr(repo)},
                                 "created_at": r.time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                 "payload": payload}) + "\n")
            n += 1
    print(f"wrote {n} records on {len(keep)} issues, {len(users)} pseudonymised users -> {a.out}")


if __name__ == "__main__":
    main()
