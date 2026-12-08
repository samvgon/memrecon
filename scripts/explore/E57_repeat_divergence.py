"""E57: where, and how, does the seed 1 repeat run differ from the main Stage 1 run?

Question: E56 found 6 of 7 personas identical to the main run and academic_researcher different. Is that ordinary
nondeterminism (one call's output differs, and the difference compounds), or an error (a different start, missing or
failed sessions, leftovers from the set-aside overnight attempt)?
Method: for every persona, condition and session, compares the two runs' store snapshots byte for byte; reports
whether each persona's runs are identical, the first session where they differ, the memories that differ there (text
in each run), and each run's recorded ingestion and recall failures. Reads saved files only; no model calls.
What would point to an error: a difference at session 1 or in every condition at once from the start, different
session counts, failures in one run only, or a difference in the log arm (whose calls do not depend on recall).
"""
import json

from common import ROOT
from memrecon.memora import test_personas
from memrecon.memory import MemoryStore

STAGE1 = ROOT / "results" / "stage1"
CONDITIONS = [("note", "discard"), ("note", "replace"), ("note", "keep"), ("log", "none")]


def config(seed):
    for p in sorted(STAGE1.iterdir()):
        f = p / "config.json"
        if p.is_dir() and f.exists() and (p / "report.md").exists():
            c = json.loads(f.read_text())
            if not c.get("pilot") and c.get("seed", 0) == seed and c.get("sessions") == "all":
                return p
    raise SystemExit(f"no finished run with seed {seed}")


def run_dir(cfg, persona, cond):
    runs = sorted((r for r in (cfg / persona / cond[0] / cond[1]).glob("run_*") if (r / "summary.json").exists()), key=lambda r: int(r.name[4:]))
    return runs[-1]


def snaps(run):
    return {int(s.stem.split("_")[1]): s for s in (run / "snapshots").glob("session_*.json") if not s.name.endswith(".summary.json")}


if __name__ == "__main__":
    main, rep = config(0), config(1)
    print(f"main run {main.name}, repeat run {rep.name}")
    print()
    for persona in test_personas():
        print(f"== {persona}")
        for cond in CONDITIONS:
            a, b = run_dir(main, persona, cond), run_dir(rep, persona, cond)
            sa, sb = snaps(a), snaps(b)
            sm, sr = json.loads((a / "summary.json").read_text()), json.loads((b / "summary.json").read_text())
            fails = f"failures main {sm.get('failures', 0)}/{sm.get('ingest_failures', 0)}, repeat {sr.get('failures', 0)}/{sr.get('ingest_failures', 0)} (recall/ingest)"
            if sorted(sa) != sorted(sb):
                print(f"  {cond[0]}/{cond[1]}: DIFFERENT SESSION SETS ({len(sa)} vs {len(sb)}); {fails}")
                continue
            first = next((sid for sid in sorted(sa) if sa[sid].read_bytes() != sb[sid].read_bytes()), None)
            if first is None:
                print(f"  {cond[0]}/{cond[1]}: identical in all {len(sa)} sessions; {fails}")
                continue
            n_diff = sum(sa[s].read_bytes() != sb[s].read_bytes() for s in sa)
            print(f"  {cond[0]}/{cond[1]}: first differs at session {first}, differs in {n_diff} of {len(sa)} sessions; {fails}")
            ma, mb = MemoryStore.load(sa[first]), MemoryStore.load(sb[first])
            shown = 0
            for mid in sorted(set(ma.memories) | set(mb.memories)):
                x, y = ma.memories.get(mid), mb.memories.get(mid)
                tx = None if x is None else (x.text, x.retired, x.depth)
                ty = None if y is None else (y.text, y.retired, y.depth)
                if tx != ty and shown < 3:
                    shown += 1
                    print(f"      [{mid}] main:   {tx!r}"[:400])
                    print(f"      [{mid}] repeat: {ty!r}"[:400])
            sess_a = json.loads((a / "sessions" / f"session_{first:03d}.json").read_text())
            sess_b = json.loads((b / "sessions" / f"session_{first:03d}.json").read_text())
            if sess_a.get("turns") != sess_b.get("turns"):
                print("      the recall records of that session differ too (selection or rewrite)")
            elif sess_a.get("ingest_ok") != sess_b.get("ingest_ok"):
                print(f"      ingestion ok: main {sess_a.get('ingest_ok')}, repeat {sess_b.get('ingest_ok')}")
            else:
                print("      recall records identical: the difference comes from ingestion")
        print()
