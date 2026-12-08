"""Set aside cached model calls made while a server was broken, so reruns call the model again (D30: nothing is deleted).

On Dec 8 the agent server degenerated (it answered "3333..." until its output limit) while two jobs shared it;
see notes/2026-12-08-agent-server-degenerate.md. Calls that were cut off are never reused from the cache, but
calls made while it was degrading that finished early are cached and would be. This renames the raw-call file
of every ledger row that matches (role, tags, from a UTC time on) to <key>.attempt<N>.json, the audit log's
form for a superseded attempt, and lists what it renamed in results/raw_calls/set_aside_<stamp>.jsonl.

Usage:
  uv run python scripts/set_aside_calls.py --role agent --tags stage1-answers stage1-seed1 --since 2026-12-08T08 [--dry-run]
"""
import argparse
import json
import time

from memrecon.llm import _preserve_attempt
from memrecon.memora import ROOT

RAW = ROOT / "results" / "raw_calls"
ap = argparse.ArgumentParser()
ap.add_argument("--role", required=True)
ap.add_argument("--tags", nargs="+", required=True)
ap.add_argument("--since", required=True, help="UTC, as the ledger's 'at' (e.g. 2026-12-08T08)")
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()

keys = {}
for line in open(RAW / "ledger.jsonl", encoding="utf-8"):
    r = json.loads(line)
    if r.get("role") == args.role and r.get("tag") in args.tags and r.get("at", "") >= args.since:
        keys[r["key"]] = r
moved = []
for key, r in keys.items():
    path = RAW / args.role / key[:2] / f"{key}.json"
    if path.exists():
        target = path if args.dry_run else _preserve_attempt(path)
        moved.append({"key": key, "tag": r.get("tag"), "at": r.get("at"), "finish_reason": r.get("finish_reason"), "to": target.name})
print(f"{len(keys)} ledger keys match; {len(moved)} cached files {'would be' if args.dry_run else 'were'} set aside "
      f"({sum(m['finish_reason'] != 'length' for m in moved)} of them not cut off, which a rerun would otherwise reuse)")
if not args.dry_run and moved:
    out = RAW / f"set_aside_{time.strftime('%Y%m%dT%H%M%S')}.jsonl"
    out.write_text("".join(json.dumps(m) + "\n" for m in moved), encoding="utf-8")
    print(f"list: {out.relative_to(ROOT)}")
