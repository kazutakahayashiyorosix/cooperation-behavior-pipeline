# GH Archive sample

`build_sample.py` reduces downloaded hourly files from [GH Archive](https://www.gharchive.org) to a small, pseudonymised sample for `cbpipe ingest-gharchive`:

- only issue openings and issue comments on issues with at least one @-mention are kept;
- logins become `user0001`, `user0002`, ...; repository names become `repo001`, ...;
- comment text is replaced by the pseudonymised mentions (plus `thanks` when the original thanked someone), and the original length is kept as `body_length`.

```bash
python examples/gharchive/build_sample.py 2024-01-15-10.json.gz 2024-01-15-11.json.gz \
    --out examples/gharchive/sample.jsonl.gz --max-issues 200
cbpipe ingest-gharchive --gharchive examples/gharchive/sample.jsonl.gz --out gh
```

No sample is committed yet: GH Archive is not reachable from the automated environment that develops this repository, so it must be built from a manual download.
