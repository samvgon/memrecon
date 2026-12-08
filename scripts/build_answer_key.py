"""The answer key for the test personas (D63): the frozen extractor and split pass, run unchanged.

The development personas' key is E30 (probe_extract_v4, D48) plus E31's split pass (probe_split_v1, D49),
hand-checked by Sam and frozen (D50, D51). This runs the same two steps, with the same prompts, sessions
and record rule, on the held-out test personas, so Stage 1 can be graded there. Nothing is tuned: the
extractor and splitter are used exactly as frozen, and nothing about the test personas is looked at here
beyond the counts printed at the end.

Writes results/probes/key_<persona>.jsonl (the extractor's rows) and key_split_<persona>.jsonl (the parts
of split rows), each written atomically once a persona is done; a persona whose two files exist is skipped.
Calls are cached, so an interrupted run resumes cheaply. Needs the judge server (about 1.5 hours for all
seven test personas, scaled from E30 and E31 on the development personas).

Usage (on the EVO-X2, inside tmux):  uv run python scripts/build_answer_key.py [--personas ...]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "explore"))
from common import ROOT, flagged_turns, iter_sessions, record_key  # noqa: E402
from memrecon.llm import client as model_client  # noqa: E402
from memrecon.memora import test_personas  # noqa: E402
from memrecon.probes import ProbeExtractor, ProbeSplitter, split_candidate  # noqa: E402

OUT = ROOT / "results" / "probes"
EXTRACT_PROMPT = "probe_extract_v4"  # D48, as E30
LOG = ROOT / "results" / "probes" / "key_progress.log"


def record_of(s):
    """As E30: the record a session is about (A10), goals by subcategory, otherwise the session itself."""
    k = record_key(s)
    if k is not None:
        return k
    d = s.get("operation_details") or {}
    if s.get("session_type") == "goal":
        return ("goal", str(d.get("subcategory")))
    return ("session", s["session_id"])


def write_lines(path, items):
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def say(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


ap = argparse.ArgumentParser()
ap.add_argument("--personas", nargs="*", default=None, help="default: all test personas")
args = ap.parse_args()
personas = args.personas or test_personas()
if any(p not in test_personas() for p in personas):
    sys.exit("This builds the test personas' key; the development key is E30 + E31.")
OUT.mkdir(parents=True, exist_ok=True)
judge = model_client("judge")
for persona in personas:
    base, parts = OUT / f"key_{persona}.jsonl", OUT / f"key_split_{persona}.jsonl"
    if base.exists() and parts.exists():
        say(f"{persona}: key exists, skipped")
        continue
    t0 = time.monotonic()
    ex = ProbeExtractor(judge, persona=persona, tag="key", prompt=EXTRACT_PROMPT)
    sessions = [s for _, _, s in iter_sessions(persona) if s.get("operation") in ("add", "update", "delete") and flagged_turns(s)]
    rows, failed = [], []
    for s in sessions:
        out = ex.extract(s, record_of(s))
        if not out.ok:
            failed.append(s["session_id"])
        rows += out.rows
    lines = {(s["session_id"], n): t["message"] for _, _, s in iter_sessions(persona) for n, t in enumerate(s.get("conversation", []), 1)}
    sp = ProbeSplitter(judge, persona=persona, tag="key")
    split_rows, decisions, split_failed = [], [], 0
    for r in [r for r in rows if split_candidate(r)]:
        out = sp.split(r, lines[(r.session, r.line)])
        split_failed += int(not out.ok)
        decisions.append({"persona": persona, "row_id": r.row_id, "detail": r.detail, "ok": out.ok, "parts": [p.detail for p in out.rows]})
        split_rows += out.rows
    write_lines(OUT / f"key_split_decisions_{persona}.jsonl", decisions)
    write_lines(base, [{"persona": persona, **r.to_json()} for r in rows])
    write_lines(parts, [{"persona": persona, **p.to_json()} for p in split_rows])
    write_lines(OUT / f"key_failed_sessions_{persona}.jsonl", [{"session": x} for x in failed])
    say(f"{persona}: {len(sessions)} sessions, {len(rows)} rows, {len(failed)} sessions failed; "
        f"{len(decisions)} split candidates, {sum(1 for d in decisions if d['parts'])} split, {split_failed} failed; "
        f"{time.monotonic() - t0:.0f} s")
