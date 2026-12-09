"""E58 (exploratory, not pre-registered): how much of keep's larger store carries no user-stated detail?

Question: keep stores 43% more text than discard (E54). Is the extra made of copies that still carry what the user
said, or of rewrites about the moment ("the user has requested the removal of ...") that carry no user fact? Ingestion
stores the same facts under every policy (E53: identical when told), so any difference comes from the write policy.
Method: for each test persona and the note arm's discard, replace and keep, the live memories at the end of history
(main Stage 1 run, D64's key and code grader as E53). Each memory is classed as holding at least one code-graded detail
that is true at the end; otherwise holding only details that are no longer true (outdated values); otherwise holding
none. Under keep, kept copies (written from memory) and notes written by ingestion are reported apart. Counts and
characters. Reads saved files only; no model calls.
Limits: only code-graded details count (numbers, dates, names, titles, items); a memory whose only content is a
judge-graded detail (a preference, a task) is classed "none", so "none" is an upper bound on clutter. A detail matched
in a memory about another record can count (R08).
"""
import json
from collections import Counter, defaultdict

from common import ROOT, flagged_turns, iter_sessions, record_key
from E53_stage1_fidelity import finished_run, holds, load_rows, stage1_config
from memrecon.memora import test_personas
from memrecon.memory import MemoryStore
from memrecon.probes import build_table, grading_view, true_at

CONDS = [("note", "discard"), ("note", "replace"), ("note", "keep")]


def classify(text, current, stale, by_row):
    if any(holds(p, text, by_row) for p in current):
        return "current"
    if any(holds(p, text, by_row) for p in stale):
        return "outdated only"
    return "none"


if __name__ == "__main__":
    cfg = stage1_config()
    print(f"Stage 1 run {cfg.name} (main run); exploratory, after D64")
    print()
    n = defaultdict(Counter)
    chars = defaultdict(Counter)
    for persona in test_personas():
        rows = load_rows("key", persona) + load_rows("key_split", persona)
        sessions = [s for _, _, s in iter_sessions(persona)]
        with_rows = {r.session for r in rows}
        failed = {s["session_id"] for s in sessions if s.get("operation") in ("add", "update", "delete") and flagged_turns(s)
                  and s["session_id"] not in with_rows}
        bad = {(record_key(s) or ("session", s["session_id"])) for s in sessions if s["session_id"] in failed}
        entries = build_table([r for r in rows if r.record not in bad])
        by_row = {e["row_id"]: e for e in entries if e.get("row_id")}
        last = sessions[-1]["session_id"]
        current = [p for p in grading_view(true_at(entries, last)) if p["grade"] == "code" and p["state"] == "true"]
        cur_keys = {(p["record"], p["field"], p["detail"]) for p in current}
        stale = [p for p in grading_view(entries) if p["grade"] == "code" and (p["record"], p["field"], p["detail"]) not in cur_keys]
        for cond in CONDS:
            run = finished_run(cfg / persona / cond[0] / cond[1])
            snaps = [s for s in sorted((run / "snapshots").glob("session_*.json")) if not s.name.endswith(".summary.json")]
            store = MemoryStore.load(snaps[-1])
            for m in store.active():
                c = classify(m.text, current, stale, by_row)
                group = cond[1] if cond[1] != "keep" else ("keep: kept copy" if m.written_from == "memory" else "keep: ingestion note")
                for g in {group, cond[1]}:
                    n[g][c] += 1
                    chars[g][c] += len(m.text)

    print("LIVE MEMORIES AT THE END, 7 test personas: share holding a current user detail, only outdated values, or none")
    print("  (memories; characters)")
    for g in ["discard", "replace", "keep", "keep: ingestion note", "keep: kept copy"]:
        tot, tch = sum(n[g].values()), sum(chars[g].values())
        parts = ", ".join(f"{c} {n[g][c]} ({100 * n[g][c] / tot:.0f}%; {100 * chars[g][c] / tch:.0f}% of characters)"
                          for c in ("current", "outdated only", "none")) if tot else "none"
        print(f"  {g:22} {tot:4} memories, {tch:7,} characters: {parts}")
    d, k = sum(chars['discard'].values()), sum(chars['keep'].values())
    print()
    print(f"keep minus discard: {k - d:+,} characters; of keep's characters, kept copies hold {sum(chars['keep: kept copy'].values()):,}, "
          f"of which {chars['keep: kept copy']['none']:,} are in copies with no code-graded user detail")
