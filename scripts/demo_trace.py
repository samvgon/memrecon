"""Export one memory's recall history under discard, replace and keep, for the final demo page.

Finds, in each condition's store of the main Stage 1 run, the memory (or memories) whose first version contains
--text and was written in --session, follows it through replace (same memory) and keep (kept copies), and lists
every user turn that recalled it: the user's words, the memory as it stood, the rewrite, and what the write policy
did with it; plus the memory at the end of history. Reads saved records only; no model calls.

Usage:  uv run python scripts/demo_trace.py --persona academic_researcher --session 35 --text '$7.52' --name breakfast
Writes demo/trace_<name>.json (small; commit it so the page can be built from it).
"""
import argparse
import json

from memrecon.memora import ROOT, sessions
from memrecon.memory import MemoryStore

ap = argparse.ArgumentParser()
ap.add_argument("--persona", required=True)
ap.add_argument("--session", type=int, required=True, help="session the memory was written in")
ap.add_argument("--text", required=True, help="a piece of the memory's first version")
ap.add_argument("--name", required=True)
args = ap.parse_args()

stage1 = ROOT / "results" / "stage1"
cfg = next(p for p in sorted(stage1.iterdir()) if (p / "config.json").exists() and (p / "report.md").exists()
           and not json.loads((p / "config.json").read_text()).get("pilot") and not json.loads((p / "config.json").read_text()).get("seed"))
convo = {s["session_id"]: s for s in sessions(args.persona)}


def said(sid, turn):
    c = convo[sid].get("conversation", [])
    return c[turn - 1].get("message", "") if 0 < turn <= len(c) else ""


out = {"persona": args.persona, "run": cfg.name, "conditions": {}}
for pol in ("discard", "replace", "keep"):
    run = sorted((r for r in (cfg / args.persona / "note" / pol).glob("run_*") if (r / "summary.json").exists()), key=lambda r: int(r.name[4:]))[-1]
    snaps = [s for s in sorted((run / "snapshots").glob("session_*.json")) if not s.name.endswith(".summary.json")]
    end = MemoryStore.load(snaps[-1])
    roots = [m.id for m in end.memories.values() if m.created_at.session_id == args.session and args.text in m.versions[0].text]
    line, todo = set(), list(roots)
    while todo:
        mid = todo.pop()
        if mid in line:
            continue
        line.add(mid)
        todo += [x.id for x in end.memories.values() if mid in x.parents and x.written_from == "memory"]
    events = []
    for f in sorted((run / "sessions").glob("session_*.json")):
        rec = json.loads(f.read_text())
        for t in rec["turns"]:
            for mid in t["selected"]:
                if mid in line:
                    action = ("thrown away" if pol == "discard" else "identical, nothing written" if mid in t["unchanged"]
                              else "written over the memory" if pol == "replace" else "added beside it as a new memory")
                    events.append({"session": rec["session"], "turn": t["turn"], "user": said(rec["session"], t["turn"]),
                                   "memory": mid, "rewrite": t["rewrites"].get(mid), "action": action})
    out["conditions"][pol] = {
        "told": [{"id": m, "text": end.memories[m].versions[0].text, "session": args.session} for m in roots],
        "events": events,
        "end": [{"id": m, "text": end.memories[m].text, "depth": end.memories[m].depth, "retired": end.memories[m].retired,
                 "versions": [{"session": v.at.session_id, "depth": v.depth, "text": v.text} for v in end.memories[m].versions]}
                for m in sorted(line)]}
    print(f"{pol}: {len(roots)} memory, {len(line)} in its line, recalled {len(events)} times; end: "
          + " | ".join(f"[{m}] {end.memories[m].text[:90]}" for m in sorted(line)))
dest = ROOT / "demo" / f"trace_{args.name}.json"
dest.parent.mkdir(exist_ok=True)
dest.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"written: {dest.relative_to(ROOT)}")
