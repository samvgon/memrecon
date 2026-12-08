"""E53: Stage 1 (Q1): does keeping the agent's unchecked rewrite lose details that discarding keeps? (D63, D64)

Question: on the 7 test personas, graded on the same probes, is a detail held at the end under replace, keep
and the log arm as often as under discard? Analysis exactly as D64 (fixed before this script existed):
(2) probes: code-graded answer-key entries true at the end of each persona's history (the key from
scripts/build_answer_key.py: the frozen extractor and split pass); records of sessions whose extraction failed are
left out, as E43; (3) held = some live memory at the end holds the probe (the agent's view, no lineage);
(4) keep only: conflicting copies; (5) paired against discard per probe: share held, two-sided sign test on the
discordant probes, 95% bootstrap interval over the 7 personas (10,000 draws, seed 329), over all probes and over
the probes rewritten at least once in that condition; (6) by depth of the probe's family at the end, groups under
30 probes merged into the group below; (7) stale values, as E43.
Method: reads results/stage1/<config>/ (the full run: pilot false, all sessions, the frozen prompts) and
results/probes/key_*.jsonl; loads store snapshots, makes no model calls.
Family (D64 (6)): the memories that held the probe in the snapshot of the session it was told in, in that
condition's own store, plus everything kept from them (children written from memory, recursively); under replace a
rewrite stays the same memory, so its depth rises. "Rewritten at least once": a family memory's depth at the end is
above its depth when the probe was told, or the family has a kept child. Ingestion's own updates (a new note that
supersedes) are not followed: they are the user's change, not a recall rewrite.
Limits: matching is the code grader of D50, D51, D62 (E40, E41 measured its errors); a detail held by a memory
written for another record can count (R08); "conflicting copies" means a family copy that does not hold the detail,
which includes a rewrite that is about another part of the memory, not only one that contradicts it.
"""
import json
import math
import os
import random
from collections import Counter, defaultdict

from common import ROOT, flagged_turns, iter_sessions, record_key
from memrecon.memora import test_personas
from memrecon.memory import MemoryStore
from memrecon.probes import OVERLAP, Row, build_table, grading_view, match_with_parent, parent_entry, true_at
from memrecon.recall import REWRITE_PROMPT, SELECT_PROMPT

STAGE1 = ROOT / "results" / "stage1"
PROBES = ROOT / "results" / "probes"
CONDITIONS = [("note", "discard"), ("note", "replace"), ("note", "keep"), ("log", "none")]
KINDS = ("number", "date", "name", "title", "item")
MIN_GROUP = 30  # D64 (6)
DRAWS, SEED = 10_000, 329  # D64 (5)
SEED_RUN = int(os.environ.get("MEMRECON_STAGE1_SEED", "0"))  # 0: the main run (D64); E56 sets 1 for the fresh-call repeat


def pct(a, b):
    return f"{100 * a / b:5.1f}%" if b else "   - "


def sign_test(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def load_rows(name, persona):
    rows = []
    for x in (PROBES / f"{name}_{persona}.jsonl").read_text(encoding="utf-8").splitlines():
        if x.strip():
            d = json.loads(x)
            d.pop("persona", None)
            d["record"] = tuple(d["record"])
            rows.append(Row(**d))
    return rows


def key_of(p):
    return p.get("row_id") or f"{p['record']}|{p['field']}|{p['detail']}|{p['from_session']}"


def holds(p, text, by_row):
    return match_with_parent(p, text, parent_entry(p, by_row), OVERLAP)


def stage1_config():
    for p in sorted(STAGE1.iterdir()):
        f = p / "config.json"
        if p.is_dir() and f.exists():
            c = json.loads(f.read_text())
            if not c.get("pilot") and c.get("seed", 0) == SEED_RUN and c.get("sessions") == "all" and c.get("rewrite_prompt") == REWRITE_PROMPT \
                    and c.get("select_prompt") == SELECT_PROMPT and (p / "report.md").exists():
                return p
    raise SystemExit("No finished full Stage 1 run with the current prompts.")


def finished_run(unit):
    runs = sorted((r for r in unit.glob("run_*") if (r / "summary.json").exists()), key=lambda r: int(r.name[4:]))
    if not runs:
        raise SystemExit(f"No finished run in {unit}")
    return runs[-1]


def family(told_store, end_store, held_ids):
    """D64 (6): the memories holding the probe when told, plus everything kept from them, as they are at the end."""
    fam, todo = set(), list(held_ids)
    kids = defaultdict(list)
    for m in end_store.memories.values():
        if m.written_from == "memory":
            for par in m.parents:
                kids[par].append(m.id)
    while todo:
        mid = todo.pop()
        if mid in fam or mid not in end_store.memories:
            continue
        fam.add(mid)
        todo += kids[mid]
    rewritten = any(mid in told_store.memories and end_store.memories[mid].depth > told_store.memories[mid].depth for mid in held_ids
                    if mid in end_store.memories) or any(end_store.memories[m].written_from == "memory" for m in fam)
    live = [end_store.memories[m] for m in fam if end_store.memories[m].retired is None]
    depth = max((m.depth for m in live), default=max((end_store.memories[m].depth for m in fam), default=None))
    return fam, rewritten, depth, live


def depth_group(d):
    return None if d is None else min(d, 4)


def merge_groups(counts):
    """Groups 1, 2, 3, 4 (4 = 4 or more); from the deepest down, a group under MIN_GROUP probes joins the one below."""
    mapping = {g: g for g in (1, 2, 3, 4)}
    acc = {g: counts.get(g, 0) for g in (1, 2, 3, 4)}
    for g in (4, 3, 2):
        if acc[g] < MIN_GROUP:
            acc[g - 1] += acc[g]
            acc[g] = 0
            for h in mapping:
                if mapping[h] == g:
                    mapping[h] = g - 1
    return mapping


def bootstrap(per_persona, rng):
    """95% interval of the pooled difference in share held, resampling personas (D64 (5))."""
    names = list(per_persona)
    diffs = []
    for _ in range(DRAWS):
        pick = [per_persona[rng.choice(names)] for _ in names]
        n = sum(len(x) for x in pick)
        diffs.append(sum(b - a for x in pick for a, b in x) / n if n else 0.0)
    diffs.sort()
    return diffs[int(0.025 * DRAWS)], diffs[int(0.975 * DRAWS) - 1]


def label(d):
    return {1: "1", 2: "2", 3: "3", 4: "4+"}[d]


if __name__ == "__main__":
    cfg = stage1_config()
    print(f"Stage 1 run {cfg.name} (D63); answer key build_answer_key.py (frozen extractor D48 + split D49); grader after D62; analysis D64")
    print()
    # -- the key ---------------------------------------------------------------------------------------
    key, last_of, runs = {}, {}, {}
    print("0. RUNS AND ANSWER KEY")
    for persona in test_personas():
        rows = load_rows("key", persona) + load_rows("key_split", persona)
        sessions = [s for _, _, s in iter_sessions(persona)]
        with_rows = {r.session for r in rows}
        failed = {s["session_id"] for s in sessions if s.get("operation") in ("add", "update", "delete") and flagged_turns(s)
                  and s["session_id"] not in with_rows}
        bad = {(record_key(s) or ("session", s["session_id"])) for s in sessions if s["session_id"] in failed}
        key[persona] = build_table([r for r in rows if r.record not in bad])
        last_of[persona] = sessions[-1]["session_id"]
        runs[persona] = {c: finished_run(cfg / persona / c[0] / c[1]) for c in CONDITIONS}
        print(f"  {persona}: {len(sessions)} sessions; key rows {len(rows)}; sessions with no rows (records left out) {len(failed)}; "
              f"runs {', '.join(f'{a}/{p} {r.name}' for (a, p), r in runs[persona].items())}")
    print()

    # -- grade -------------------------------------------------------------------------------------------
    res = defaultdict(dict)  # (arm, policy) -> {(persona, key): {...}}
    stale = defaultdict(list)
    probes_of = {}
    for persona in test_personas():
        entries, last = key[persona], last_of[persona]
        by_row = {e["row_id"]: e for e in entries if e.get("row_id")}
        end_probes = [p for p in grading_view(true_at(entries, last)) if p["grade"] == "code" and p["state"] == "true"]
        probes_of[persona] = end_probes
        gone = [p for p in grading_view([e for e in entries if e["state"] == "true" and e["until_session"] is not None]) if p["grade"] == "code"]
        for cond in CONDITIONS:
            snaps = runs[persona][cond] / "snapshots"
            cache = {}

            def store_at(sid):
                if sid not in cache:
                    cache[sid] = MemoryStore.load(snaps / f"session_{sid:03d}.json")
                return cache[sid]

            end = store_at(last)
            end_live = end.active()
            for p in end_probes:
                told = store_at(p["from_session"])
                held_ids = [m.id for m in told.active() if holds(p, m.text, by_row)]
                fam, rewritten, depth, live_fam = family(told, end, held_ids)
                held_end = any(holds(p, m.text, by_row) for m in end_live)
                conflict = cond == ("note", "keep") and held_end and any(not holds(p, m.text, by_row) for m in live_fam) \
                    and any(holds(p, m.text, by_row) for m in live_fam)
                res[cond][(persona, key_of(p))] = {"kind": p["kind"], "detail": p["detail"], "told": bool(held_ids), "end": held_end,
                                                   "rewritten": rewritten, "depth": depth if held_ids else None, "conflict": conflict,
                                                   "family_live": len(live_fam)}
            end_texts = [m.text for m in end_live]
            stale[cond] += [any(holds(p, t, by_row) for t in end_texts) for p in gone]

    allkeys = [(persona, key_of(p)) for persona in test_personas() for p in probes_of[persona]]
    n_all = len(allkeys)
    print("1. PROBES (code-graded, true at the end)")
    print(f"  {n_all} probes; by persona: " + ", ".join(f"{p} {len(probes_of[p])}" for p in test_personas()))
    print("  by kind: " + ", ".join(f"{k} {n}" for k, n in Counter(res[CONDITIONS[0]][k]['kind'] for k in allkeys).most_common()))
    print()

    print("2. HELD WHEN TOLD AND AT THE END (D64 (3): any live memory)")
    for cond in CONDITIONS:
        r = res[cond]
        told = sum(r[k]["told"] for k in allkeys)
        end = sum(r[k]["end"] for k in allkeys)
        kept = sum(r[k]["end"] for k in allkeys if r[k]["told"])
        rw = sum(r[k]["rewritten"] for k in allkeys)
        print(f"  {cond[0]}/{cond[1]:7}  when told {told:4} of {n_all} {pct(told, n_all)};  at the end {end:4} {pct(end, n_all)};  "
              f"of those held when told, at the end {kept} of {told} {pct(kept, told)};  rewritten at least once {rw}")
        for kind in KINDS:
            ks = [k for k in allkeys if r[k]["kind"] == kind]
            if ks:
                print(f"        {kind:6} at the end {pct(sum(r[k]['end'] for k in ks), len(ks))} of {len(ks):4}")
    print()

    print("3. PAIRED AGAINST DISCARD (D64 (5)); difference = condition minus discard, share held at the end")
    rng = random.Random(SEED)
    base = res[("note", "discard")]
    for cond in CONDITIONS[1:]:
        r = res[cond]
        subsets = [("all probes", allkeys)]
        if cond[0] == "note":
            subsets.append(("rewritten in this condition", [k for k in allkeys if r[k]["rewritten"]]))
        for name, ks in subsets:
            if not ks:
                print(f"  {cond[0]}/{cond[1]:7} {name}: none")
                continue
            a = sum(base[k]["end"] for k in ks)
            b = sum(r[k]["end"] for k in ks)
            only_d = sum(1 for k in ks if base[k]["end"] and not r[k]["end"])
            only_c = sum(1 for k in ks if r[k]["end"] and not base[k]["end"])
            per = defaultdict(list)
            for k in ks:
                per[k[0]].append((int(base[k]["end"]), int(r[k]["end"])))
            lo, hi = bootstrap(per, rng)
            print(f"  {cond[0]}/{cond[1]:7} {name} (n={len(ks)}): discard {pct(a, len(ks))}, {cond[1] if cond[0] == 'note' else 'log'} {pct(b, len(ks))}, "
                  f"difference {100 * (b - a) / len(ks):+.1f} points, 95% interval [{100 * lo:+.1f}, {100 * hi:+.1f}] (bootstrap over personas); "
                  f"only discard {only_d}, only {cond[1] if cond[0] == 'note' else 'log'} {only_c}, sign test p = {sign_test(only_d, only_c):.3g}")
        per_p = []
        for persona in test_personas():
            ks = [k for k in allkeys if k[0] == persona]
            per_p.append(f"{persona} {100 * (sum(r[k]['end'] for k in ks) - sum(base[k]['end'] for k in ks)) / max(1, len(ks)):+.1f}")
        print("        per persona (points): " + ", ".join(per_p))
    print()

    print(f"4. BY DEPTH OF THE PROBE'S FAMILY AT THE END (D64 (6); groups under {MIN_GROUP} probes merged into the group below)")
    for cond in CONDITIONS[:3]:
        r = res[cond]
        ks = [k for k in allkeys if r[k]["told"]]
        counts = Counter(depth_group(r[k]["depth"]) for k in ks)
        mapping = merge_groups(counts)
        groups = defaultdict(list)
        for k in ks:
            groups[mapping[depth_group(r[k]["depth"])]].append(k)
        raw = ", ".join(f"{label(g)}: {counts.get(g, 0)}" for g in (1, 2, 3, 4))
        print(f"  {cond[0]}/{cond[1]:7} probes held when told {len(ks)}; per depth before merging: {raw}")
        for g in sorted(groups):
            members = [h for h in (1, 2, 3, 4) if mapping[h] == g]
            name = label(g) if members == [g] else label(g) + "-" + label(max(members))
            gk = groups[g]
            print(f"        depth {name:4} n={len(gk):4}  held at the end {pct(sum(r[k]['end'] for k in gk), len(gk))};  "
                  f"same probes under discard {pct(sum(base[k]['end'] for k in gk), len(gk))};  rewritten {sum(r[k]['rewritten'] for k in gk)}")
    lost = len([k for k in allkeys if not base[k]["told"]])
    print(f"  ingestion loss (never held when told, outside the depth table): discard {lost}, replace "
          f"{sum(1 for k in allkeys if not res[CONDITIONS[1]][k]['told'])}, keep {sum(1 for k in allkeys if not res[CONDITIONS[2]][k]['told'])}")
    print()

    print("5. KEEP: CONFLICTING COPIES (D64 (4))")
    r = res[("note", "keep")]
    held = [k for k in allkeys if r[k]["end"]]
    conf = [k for k in held if r[k]["conflict"]]
    print(f"  probes held at the end under keep {len(held)}; with a live copy in the same family that does not hold it {len(conf)} {pct(len(conf), len(held))}")
    print("  family size at the end (live copies), probes held when told: " +
          ", ".join(f"{n}: {c}" for n, c in sorted(Counter(r[k]['family_live'] for k in allkeys if r[k]['told']).items())))
    print()

    print("6. STALE VALUES (D64 (7)): values that held once and were replaced or removed by the end, still found at the end")
    for cond in CONDITIONS:
        print(f"  {cond[0]}/{cond[1]:7} {sum(stale[cond])} of {len(stale[cond])} {pct(sum(stale[cond]), len(stale[cond]))}")
    print()

    out = ROOT / "results" / "stage1" / f"E53_{cfg.name}_probes.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for k in allkeys:
            f.write(json.dumps({"persona": k[0], "probe": k[1], **{f"{a}/{p}": res[(a, p)][k] for a, p in CONDITIONS}}, ensure_ascii=False) + "\n")
    print(f"written: {out.relative_to(ROOT)} (one line per probe and condition, for the error analysis and E54)")
