"""E62: Stage 1, how does holding a detail relate to how often its memory was recalled and rewritten? (exploratory)

Question: E53 section 4 groups probes by depth at the end. Depth counts stored rewrites and ingestion updates, and
under discard it never moves. How often a memory was accessed is a separate measure: per probe, how many times was
its memory found by retrieval (recalled) and chosen as useful, and so rewritten (selected), over the week; and how
does the share held at the end change with that count, under each condition and against discard on the same probes?
Method: as E53 (same config, answer key, records left out, snapshots, E53's holds and family; no model calls). For
each current probe held when told, in each condition's own run, the family's memories at the end (E53's family: the
memories holding the probe when told plus every kept child) and the sum of their times_recalled and times_selected
(memory.py, D25, D54). Two groupings: (A) by the probe's selection count under discard, an exposure measure the
write policy cannot change, since discard never alters the memory, compared across conditions on the same probes;
(B) by each condition's own selection count. Groups: 0, 1, 2-3, 4-7, 8+. Per group of 30+ probes: replace's and
keep's difference from discard, E53's sign test on the discordant probes, Holm within each grouping.
Section C separates the user's changes from the agent's: probes are split by whether the user later updated or
partly deleted the probe's record (Memora's own log, common.record_key, A10, as E61 section 5; goal probes have no
log record and are counted as not changed) and by whether the memory was ever selected, and so rewritten, under
discard (0 vs 1+), and the four cells are compared across conditions on the same probes.
Limits: exploratory, not pre-registered. Counts follow E53's family, so an ingestion update's new note (which
supersedes the told memory) is not followed and its accesses are not counted. In (B) the groups differ between
conditions, so (B) is descriptive only. Probes not held when told (82, ingestion loss) are left out, as in E53 4.
"""
from collections import defaultdict

from common import flagged_turns, iter_sessions, record_key
from E53_stage1_fidelity import CONDITIONS, family, finished_run, holds, key_of, load_rows, pct, sign_test, stage1_config
from memrecon.memora import test_personas
from memrecon.memory import MemoryStore
from memrecon.probes import build_table, grading_view, true_at

BINS = [(0, 0, "0"), (1, 1, "1"), (2, 3, "2-3"), (4, 7, "4-7"), (8, 10**9, "8+")]
MIN_TEST = 30


def bin_of(n):
    return next(lab for lo, hi, lab in BINS if lo <= n <= hi)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [None] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


if __name__ == "__main__":
    cfg = stage1_config()
    print(f"Stage 1 run {cfg.name}")
    res = defaultdict(dict)  # cond -> (persona, key) -> {...}
    for persona in test_personas():
        sessions = [s for _, _, s in iter_sessions(persona)]
        rows = load_rows("key", persona) + load_rows("key_split", persona)
        with_rows = {r.session for r in rows}
        failed = {s["session_id"] for s in sessions if s.get("operation") in ("add", "update", "delete") and flagged_turns(s)
                  and s["session_id"] not in with_rows}
        bad = {(record_key(s) or ("session", s["session_id"])) for s in sessions if s["session_id"] in failed}
        entries = build_table([r for r in rows if r.record not in bad])
        ops = defaultdict(list)
        for s in sessions:
            rk = record_key(s)
            if rk is not None and s.get("operation") in ("update", "delete"):
                ops[rk].append(s["session_id"])
        last = sessions[-1]["session_id"]
        by_row = {e["row_id"]: e for e in entries if e.get("row_id")}
        probes = [p for p in grading_view(true_at(entries, last)) if p["grade"] == "code" and p["state"] == "true"]
        for cond in CONDITIONS:
            snaps = finished_run(cfg / persona / cond[0] / cond[1]) / "snapshots"
            cache = {}

            def store_at(sid):
                if sid not in cache:
                    cache[sid] = MemoryStore.load(snaps / f"session_{sid:03d}.json")
                return cache[sid]

            end = store_at(last)
            end_live = end.active()
            for p in probes:
                told = store_at(p["from_session"])
                held_ids = [m.id for m in told.active() if holds(p, m.text, by_row)]
                if not held_ids:
                    continue
                fam, rewritten, depth, live = family(told, end, held_ids)
                mems = [end.memories[m] for m in fam]
                res[cond][(persona, key_of(p))] = {
                    "end": any(holds(p, m.text, by_row) for m in end_live),
                    "recalled": sum(getattr(m, "times_recalled", 0) for m in mems),
                    "selected": sum(getattr(m, "times_selected", 0) for m in mems),
                    "rewritten": rewritten,
                    "user_changed": any(sid > p["from_session"] for sid in ops.get(tuple(p["record"]) if p.get("record") else (), [])),
                }
        print(f"  {persona}: {len(probes)} probes")

    disc = res[("note", "discard")]
    print(f"probes held when told under discard: {len(disc)} (E53 section 4: 1,367)")
    print()

    print("0. ACCESS COUNTS PER PROBE (sum over the probe's family at the end)")
    for cond in CONDITIONS:
        r = res[cond]
        sel = sorted(v["selected"] for v in r.values())
        rec = sorted(v["recalled"] for v in r.values())
        n = len(sel)
        print(f"  {cond[0]}/{cond[1]:7} n={n}  recalled: median {rec[n // 2]}, max {rec[-1]};  selected (rewritten): median {sel[n // 2]}, "
              f"max {sel[-1]}, none {sum(1 for x in sel if x == 0)} ({pct(sum(1 for x in sel if x == 0), n)})")
    print()

    print("A. BY HOW OFTEN THE MEMORY WAS SELECTED UNDER DISCARD (same probes in every condition)")
    keys = [k for k in disc if all(k in res[c] for c in CONDITIONS)]
    print(f"  probes held when told in every condition: {len(keys)}")
    print(f"  {'selected':>9} {'n':>5}  {'discard':>8} {'replace':>8} {'keep':>8} {'log':>8}")
    groups = defaultdict(list)
    for k in keys:
        groups[bin_of(disc[k]["selected"])].append(k)
    tests = []
    for _, _, lab in BINS:
        ks = groups.get(lab, [])
        if not ks:
            continue
        n = len(ks)
        held = [pct(sum(res[c][k]["end"] for k in ks), n) for c in CONDITIONS]
        print(f"  {lab:>9} {n:5}  {held[0]:>8} {held[1]:>8} {held[2]:>8} {held[3]:>8}")
        if n >= MIN_TEST:
            for pol in ("replace", "keep"):
                r = res[("note", pol)]
                od = sum(1 for k in ks if disc[k]["end"] and not r[k]["end"])
                op = sum(1 for k in ks if r[k]["end"] and not disc[k]["end"])
                diff = 100 * (sum(r[k]["end"] for k in ks) - sum(disc[k]["end"] for k in ks)) / n
                tests.append((lab, pol, diff, od, op, sign_test(od, op)))
    adj = holm([t[5] for t in tests])
    print(f"  vs discard (groups of {MIN_TEST}+; Holm over {len(tests)} tests):")
    for (lab, pol, diff, od, op, p), a in zip(tests, adj):
        print(f"    selected {lab:>4} {pol:7} {diff:+6.1f} points  only discard {od:4}, only {pol} {op:4}  p = {p:.3g}  Holm {a:.3g}")
    print()

    print("B. BY EACH CONDITION'S OWN SELECTION COUNT (descriptive: groups differ between conditions)")
    for cond in CONDITIONS[:3]:
        r = res[cond]
        g = defaultdict(list)
        for k, v in r.items():
            g[bin_of(v["selected"])].append(v)
        print(f"  {cond[0]}/{cond[1]:7} " + "; ".join(
            f"{lab}: n={len(g[lab])} held {pct(sum(v['end'] for v in g[lab]), len(g[lab]))}" for _, _, lab in BINS if g.get(lab)))

    print()
    print("C. USER CHANGES VS AGENT REWRITES (same probes in every condition)")
    print("  user changed later = the user updated or partly deleted the record after the probe was told (Memora's log);")
    print("  used = the memory was selected, and so rewritten, at least once under discard")
    print(f"  {'cell':34} {'n':>5}  {'discard':>8} {'replace':>8} {'keep':>8} {'log':>8}")
    cells = defaultdict(list)
    for k in keys:
        cells[(disc[k]["user_changed"], disc[k]["selected"] > 0)].append(k)
    tests = []
    for uc in (False, True):
        for used in (False, True):
            ks = cells.get((uc, used), [])
            if not ks:
                continue
            name = f"{'user changed later' if uc else 'user did not change'}, {'used' if used else 'never used'}"
            n = len(ks)
            held = [pct(sum(res[c][k]["end"] for k in ks), n) for c in CONDITIONS]
            print(f"  {name:34} {n:5}  {held[0]:>8} {held[1]:>8} {held[2]:>8} {held[3]:>8}")
            if n >= MIN_TEST:
                for pol in ("replace", "keep"):
                    r = res[("note", pol)]
                    od = sum(1 for k in ks if disc[k]["end"] and not r[k]["end"])
                    op = sum(1 for k in ks if r[k]["end"] and not disc[k]["end"])
                    diff = 100 * (sum(r[k]["end"] for k in ks) - sum(disc[k]["end"] for k in ks)) / n
                    tests.append((name, pol, diff, od, op, sign_test(od, op)))
    adj = holm([t[5] for t in tests])
    print(f"  vs discard (cells of {MIN_TEST}+; Holm over {len(tests)} tests):")
    for (name, pol, diff, od, op, p), a in zip(tests, adj):
        print(f"    {name:34} {pol:7} {diff:+6.1f} points  only discard {od:4}, only {pol} {op:4}  p = {p:.3g}  Holm {a:.3g}")
