"""E55: the error-analysis sample for Stage 1 (D64 (8)): what happened to details discard kept and replace or keep lost?

Question: for a stratified sample of probes held at the end under discard but not under replace (or keep), what did
the rewrites do to the detail: lost it, changed its value, made it vaguer, merged it with another memory, invented a
detail, or kept it in words the code grader missed (a check on the measure, added Dec 8)? And for keep's
conflicting copies (D64 (4)), does the other copy only leave the detail out, or contradict it?
Method: reads E53's per-probe file and the Stage 1 snapshots; makes no model calls. Strata (seed 329):
  A. replace, lost: round-robin over kind x depth group so every kind and every depth group appears at least a few
     times (28 items);
  B. keep, lost: the same (8 items);
  C. keep, conflicting copies (6 items);
  D. replace, rewritten and still held, at random: the typical case (6 items).
For each item: the user's line the probe comes from, the memory that held it when told, every later version of that
memory (replace) or every copy kept from it (keep), with its depth and session, what replaced each retired one
(ingestion's update, followed to the end; added Dec 8, since a loss often happens there and the first version did not
show it), and the same memory under discard at the end. Labels are drafted by Claude and checked by Sam (D64 (8)); this script only prints the cases.
"""
import json
import random
from collections import defaultdict

from common import ROOT, iter_sessions
from E53_stage1_fidelity import family, holds, key_of, load_rows, stage1_config
from memrecon.memora import test_personas
from memrecon.memory import MemoryStore
from memrecon.probes import build_table, grading_view, true_at

SEED = 329
QUOTA = {"A": 28, "B": 8, "C": 6, "D": 6}


def depth_group(d):
    return "4+" if d is not None and d >= 4 else str(d)


def round_robin(items, n, rng):
    cells = defaultdict(list)
    for it in items:
        cells[(it["kind"], depth_group(it["depth"]))].append(it)
    for c in cells.values():
        rng.shuffle(c)
    order = sorted(cells)
    rng.shuffle(order)
    out = []
    while len(out) < n and any(cells.values()):
        for c in order:
            if cells[c] and len(out) < n:
                out.append(cells[c].pop())
    return out


if __name__ == "__main__":
    cfg = stage1_config()
    rng = random.Random(SEED)
    per_probe = [json.loads(x) for x in (ROOT / "results" / "stage1" / f"E53_{cfg.name}_probes.jsonl").read_text().splitlines() if x.strip()]
    pools = defaultdict(list)
    for r in per_probe:
        d, rp, kp = r["note/discard"], r["note/replace"], r["note/keep"]
        if d["end"] and not rp["end"] and rp["told"]:
            pools["A"].append({**rp, "persona": r["persona"], "probe": r["probe"], "cond": "replace"})
        if d["end"] and not kp["end"] and kp["told"]:
            pools["B"].append({**kp, "persona": r["persona"], "probe": r["probe"], "cond": "keep"})
        if kp["conflict"]:
            pools["C"].append({**kp, "persona": r["persona"], "probe": r["probe"], "cond": "keep"})
        if rp["rewritten"] and rp["end"]:
            pools["D"].append({**rp, "persona": r["persona"], "probe": r["probe"], "cond": "replace"})
    sample = []
    for s in "ABCD":
        picked = round_robin(pools[s], QUOTA[s], rng) if s in "AB" else rng.sample(pools[s], min(QUOTA[s], len(pools[s])))
        sample += [{**x, "stratum": s} for x in picked]
    print(f"Stage 1 run {cfg.name}; pools: " + ", ".join(f"{s} {len(pools[s])}" for s in "ABCD") + f"; sample {len(sample)}")
    print("Strata: A replace lost, B keep lost, C keep conflicting copies, D replace rewritten and held (typical case)")
    print()

    cache = {}

    def store(persona, cond, sid):
        arm, pol = cond
        k = (persona, cond, sid)
        if k not in cache:
            run = sorted((r for r in (cfg / persona / arm / pol).glob("run_*") if (r / "summary.json").exists()), key=lambda r: int(r.name[4:]))[-1]
            cache[k] = MemoryStore.load(run / "snapshots" / f"session_{sid:03d}.json")
        return cache[k]

    probes, lines, last, line_of = {}, {}, {}, {}
    for persona in test_personas():
        rows = load_rows("key", persona) + load_rows("key_split", persona)
        line_of.update({(persona, r.row_id): r.line for r in rows})
        entries = build_table(rows)
        sessions = [s for _, _, s in iter_sessions(persona)]
        last[persona] = sessions[-1]["session_id"]
        by_row = {e["row_id"]: e for e in entries if e.get("row_id")}
        for p in grading_view(true_at(entries, last[persona])):
            probes[(persona, key_of(p))] = (p, by_row)
        for s in sessions:
            for n, t in enumerate(s.get("conversation", []), 1):
                lines[(persona, s["session_id"], n)] = t.get("message", "")

    out = []
    for i, it in enumerate(sample, 1):
        p, by_row = probes[(it["persona"], it["probe"])]
        cond = ("note", it["cond"])
        told = store(it["persona"], cond, p["from_session"])
        end = store(it["persona"], cond, last[it["persona"]])
        held = [m.id for m in told.active() if holds(p, m.text, by_row)]
        fam, _, _, _ = family(told, end, held)
        print(f"=== {i}. [{it['stratum']}] {it['persona']} · {it['cond']} · {p['kind']} · depth {depth_group(it['depth'])} · "
              f"detail: {p['detail']!r} (told in session {p['from_session']})")
        print(f"  user said: {lines.get((it['persona'], p['from_session'], line_of.get((it['persona'], p.get('row_id')))), '(line not found)')!r}")
        for mid in held:
            print(f"  held when told [{mid}]: {told.memories[mid].text!r}")
        for mid in sorted(fam, key=lambda m: (end.memories[m].created_at.session_id, end.memories[m].depth, m)):  # id breaks ties, so the listing order is the same on every run
            m = end.memories[mid]
            later = [v for v in m.versions if v.at.session_id >= p["from_session"]] if it["cond"] == "replace" else m.versions[-1:]
            for v in later:
                mark = "holds" if holds(p, v.text, by_row) else "MISSING"
                print(f"    [{mid}] depth {v.depth}, session {v.at.session_id}{' (retired)' if m.retired else ''} — {mark}: {v.text!r}")
        # What replaced a retired family memory (ingestion's update or a forget), followed to the end.
        seen = set()
        todo = [(mid, 0) for mid in sorted(fam) if end.memories[mid].retired]
        while todo:
            mid, lvl = todo.pop(0)
            m = end.memories[mid]
            nxt = [x for x in end.memories.values() if mid in x.parents and x.written_from != "memory" and x.id not in seen]
            if m.retired and not nxt:
                print(f"    {'  ' * lvl}-> [{mid}] {m.retired} at session {m.retired_at.session_id if m.retired_at else '?'}, nothing written from it")
            for x in nxt:
                seen.add(x.id)
                mark = "holds" if holds(p, x.text, by_row) else "MISSING"
                state = f"retired ({x.retired}, session {x.retired_at.session_id})" if x.retired else "live"
                print(f"    {'  ' * lvl}-> [{mid}] superseded at session {x.created_at.session_id} by [{x.id}] "
                      f"({x.written_from}, depth {x.depth}, {state}) — {mark}: {x.text!r}")
                if x.retired and lvl < 4:
                    todo.append((x.id, lvl + 1))
        dis_end = store(it["persona"], ("note", "discard"), last[it["persona"]])
        dis = [m.text for m in dis_end.active() if holds(p, m.text, by_row)]
        print(f"  under discard at the end: {dis[0]!r}" if dis else "  under discard at the end: (not held)")
        print()
        out.append({"n": i, "stratum": it["stratum"], "persona": it["persona"], "condition": it["cond"], "kind": p["kind"],
                    "detail": p["detail"], "depth": it["depth"], "label": None, "note": ""})
    path = ROOT / "results" / "stage1" / f"E55_{cfg.name}_sample.jsonl"
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8")
    print(f"written: {path.relative_to(ROOT)} (the sample, with an empty label per item)")
