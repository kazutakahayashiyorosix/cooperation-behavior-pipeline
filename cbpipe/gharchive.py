"""
Public-data adapter: @-mention handoffs in GitHub issues (GH Archive) -> BehaviorEvent.

GH Archive (https://www.gharchive.org) publishes the public GitHub event stream as
hourly JSON-lines files. This adapter reads `IssuesEvent` (opened) and
`IssueCommentEvent` (created) records and treats every @-mention as a handoff,
the GitHub analogue of a help request reaching a member:

  - request  = an issue (repo + issue number)
  - exposure = user A mentions @B in the issue body or in a comment at time T
               (the candidate set; non-responding mentions are kept as action "none")
  - action   = B's first comment on the same issue after T, within `window_hours`
               and before B is mentioned there again:
                 "share" if that comment mentions someone else (B hands it on),
                 "reply" otherwise, "none" if B does not comment
  - state    = only B's activity in the archive strictly before T, plus the
               handoff context known at T (leak prevention as in `ingest`)
  - outcome  = outcome_response follows the action; outcome_thanks = A comments
               on the issue after B's action with a thank-you (downstream only)

Logins are never written to the output: users and issues get integer IDs in order
of first appearance. Bot accounts (`[bot]` suffix) and mentions inside code are
ignored. A comment may carry an optional `body_length` field, used instead of
len(body); the sample builder in `examples/gharchive/` uses it after reducing
bodies to their mentions.
"""
import bisect
import gzip
import json
import re
from collections import defaultdict

import pandas as pd

from .schema import FORBIDDEN_IN_STATE, BehaviorEvent, events_to_frame

# GitHub login: alphanumerics and single hyphens, max 39 chars, not part of an
# e-mail address or a longer word, and not an @org/team mention.
_MENTION = re.compile(r"(?<![\w.@/-])@([A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38})(?![\w/-])")
_CODE = re.compile(r"```.*?```|`[^`\n]*`", re.S)
_THANKS = re.compile(r"\b(thanks|thank you|thx|ty)\b", re.I)


def extract_mentions(text):
    """Return the lower-cased logins @-mentioned in `text`, outside code, in order."""
    if not text:
        return []
    seen, out = set(), []
    for m in _MENTION.finditer(_CODE.sub(" ", text)):
        login = m.group(1).lower()
        if login not in seen:
            seen.add(login)
            out.append(login)
    return out


def _open(path):
    return gzip.open(path, "rt", encoding="utf-8") if str(path).endswith(".gz") else open(path, encoding="utf-8")


def read_gharchive(paths):
    """Read GH Archive JSON-lines files and return issue posts as a DataFrame.

    One row per issue opening or issue comment: issue key, author login, time,
    body text and body length. Other event types are skipped.
    """
    if isinstance(paths, (str, bytes)) or hasattr(paths, "__fspath__"):
        paths = [paths]
    rows = []
    for p in paths:
        with _open(p) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                ev = json.loads(line)
                typ, pl = ev.get("type"), ev.get("payload") or {}
                if typ == "IssuesEvent" and pl.get("action") == "opened":
                    item, kind = pl.get("issue") or {}, "issue"
                elif typ == "IssueCommentEvent" and pl.get("action") == "created":
                    item, kind = pl.get("comment") or {}, "comment"
                else:
                    continue
                issue = pl.get("issue") or {}
                login = ((ev.get("actor") or {}).get("login") or "").lower()
                if not login or login.endswith("[bot]") or issue.get("number") is None:
                    continue
                body = item.get("body") or ""
                rows.append({
                    "issue": f"{(ev.get('repo') or {}).get('name', '')}#{issue['number']}",
                    "kind": kind,
                    "author": login,
                    "time": pd.to_datetime(ev.get("created_at") or item.get("created_at"), utc=True),
                    "body": body,
                    "body_length": int(item.get("body_length", len(body))),
                })
    cols = ["issue", "kind", "author", "time", "body", "body_length"]
    df = pd.DataFrame(rows, columns=cols)
    return df.sort_values("time", kind="stable").reset_index(drop=True)


def gharchive_ingest(paths, out_path=None, window_hours=168.0, drop_censored=False):
    """Map @-mention handoffs in GH Archive files to the BehaviorEvent schema.

    Parameters
    ----------
    paths : path or list of paths to GH Archive `.json` / `.json.gz` files.
    out_path : optional parquet path for the events table.
    window_hours : how long after a mention a comment still counts as the response.
    drop_censored : drop mentions whose response window runs past the last record in
        the archive (their "none" label is not yet final). Off by default so that
        short samples are not emptied.
    """
    posts = read_gharchive(paths)
    if len(posts) == 0:
        raise ValueError("no issue or issue-comment events found in the input")
    window = pd.Timedelta(hours=window_hours)
    t_end = posts["time"].max()

    user_id, issue_id = {}, {}

    def uid(login):
        return user_id.setdefault(login, len(user_id) + 1)

    def iid(key):
        return issue_id.setdefault(key, len(issue_id) + 1)

    posts["mentions"] = [[m for m in extract_mentions(b) if m != a]
                         for b, a in zip(posts["body"], posts["author"])]

    # Per-user histories (sorted times) for leak-free state counts
    user_posts = defaultdict(list)        # any comment / issue by the user
    user_handoffs = defaultdict(list)     # posts by the user that mention someone
    user_mentioned = defaultdict(list)    # times the user was mentioned
    pair_times = defaultdict(list)        # times A and B interacted by mention (either way)
    issue_first = {}                      # issue key -> first post (length known at that time)
    by_issue_author = defaultdict(list)   # (issue, author) -> [(time, n_mentions, body)]
    exposures = []
    for r in posts.itertuples(index=False):
        user_posts[r.author].append(r.time)
        if r.mentions:
            user_handoffs[r.author].append(r.time)
        issue_first.setdefault(r.issue, (r.time, r.body_length))
        by_issue_author[(r.issue, r.author)].append((r.time, len(r.mentions), r.body))
        for b in r.mentions:
            if b.endswith("[bot]"):
                continue
            user_mentioned[b].append(r.time)
            pair_times[frozenset((r.author, b))].append(r.time)
            exposures.append((r.time, r.issue, r.author, b, r.body_length, len(r.mentions)))

    # Next time B is mentioned on the same issue, to keep exposures from sharing a response
    next_mention = {}
    last_seen = {}
    for k in range(len(exposures) - 1, -1, -1):
        T, issue, _, b, _, _ = exposures[k]
        next_mention[k] = last_seen.get((issue, b))
        last_seen[(issue, b)] = T

    def before(lst, T):
        return bisect.bisect_left(lst, T)

    events, n_censored = [], 0
    for k, (T, issue, a, b, h_len, h_n) in enumerate(exposures):
        horizon = T + window
        if next_mention[k] is not None and next_mention[k] < horizon:
            horizon = next_mention[k]
        if drop_censored and next_mention[k] is None and T + window > t_end:
            n_censored += 1
            continue

        # Action: B's first comment on this issue in (T, horizon]
        resp = next(((t, n, body) for t, n, body in by_issue_author.get((issue, b), [])
                     if T < t <= horizon), None)
        if resp is None:
            action = "none"
        else:
            action = "share" if resp[1] > 0 else "reply"

        # Outcome (downstream): A thanks after B's response
        thanks = 0
        if resp is not None:
            thanks = int(any(t > resp[0] and _THANKS.search(body or "")
                             for t, _, body in by_issue_author.get((issue, a), [])))

        # State: only information from strictly before T, plus the handoff itself
        past_posts = before(user_posts.get(b, []), T)
        past_shares = before(user_handoffs.get(b, []), T)
        past_replies = past_posts - past_shares
        past_exposures = before(user_mentioned.get(b, []), T)
        past_conv = min(1.0, (past_posts / past_exposures)) if past_exposures else 0.0
        pair_prior = before(pair_times[frozenset((a, b))], T)
        first_t, first_len = issue_first[issue]
        state = {
            "past_shares": past_shares,
            "past_replies": past_replies,
            "past_exposures": past_exposures,
            "past_conversion": past_conv,
            "req_text_length": float(first_len) if first_t <= T else 0.0,
            "handoff_text_length": float(h_len),
            "handoff_n_mentions": h_n,
            "tie_strength": float(pair_prior),
            "requester_past_posts": before(user_posts.get(a, []), T),
        }
        for f in FORBIDDEN_IN_STATE:
            state.pop(f, None)

        acted = action != "none"
        speed = 0.0
        if acted:
            speed = float(max(0.0, 1.0 - (resp[0] - T) / window))
        ev = BehaviorEvent(
            event_id=len(events) + 1, timestamp=str(T), actor_id=uid(b),
            request_id=iid(issue), state=state, action=action,
            intensity=0.5 if acted else 0.0, content_topic=-1,
            speed=speed, effort=0.5 if acted else 0.0,
            outcome_response=int(acted), outcome_thanks=thanks,
            tie_strength=float(pair_prior), netpos=0.0, cluster_id=-1,
        )
        ev.validate()
        events.append(ev)

    df = events_to_frame(events)
    if out_path:
        df.to_parquet(out_path, index=False)
    acted = (df["action"] != "none").mean() if len(df) else 0.0
    print(f"[gharchive] events={len(df)} mention handoffs from {len(posts)} issue posts"
          + (f" ({n_censored} censored dropped)" if drop_censored else ""))
    if len(df):
        print(f"  acted={acted:.1%} non-acted={1 - acted:.1%}")
        print(f"  action dist: {df['action'].value_counts().to_dict()}")
    return df
