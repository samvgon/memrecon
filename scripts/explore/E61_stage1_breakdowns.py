"""E61: Stage 1, how do the write policies differ by kind of fact? (exploratory characterization)

Question: E53 gives one number per condition. Where do the conditions differ? For the probes current at the end,
broken down by the kind of record they belong to (activity / preference / goal, and the finer record type), by probe
kind, by persona, by whether the record changed after the probe was told, and by when in the week it was told: how
many probes does each condition hold at the end, how often was the probe's memory rewritten, and is replace's or
keep's difference from discard larger than chance in that group?
Method: reads E53's per-probe file, results/stage1/E53_<config>_probes.jsonl (written by E53, not changed here),
and rebuilds the answer key exactly as E53 section 0 (same rows, same records left out) only to attach each probe's
record, kind and session told (joined on E53's key_of; every probe must match). Changes to the record after the
probe was told come from Memora's own log (common.record_key, A10), as E60 section 7. Per group: held at the end
under each condition; share rewritten at least once under replace and keep; probes held only under discard and only
under the policy, E53's two-sided sign test on those, and a Holm adjustment within each breakdown (2 policies x its
groups). Groups under 30 probes are printed but not tested.
Limits: exploratory, not part of D64's pre-registered tests; many comparisons; groups are different probes, so a
difference between groups is not itself tested. Goal probes have no record in Memora's log (E60), so they fall in
"no log record" in breakdown 5.
"""
import json
from collections import Counter, defaultdict

from common import ROOT, flagged_turns, iter_sessions, record_key
from E53_stage1_fidelity import CONDITIONS, key_of, load_rows, pct, sign_test, stage1_config
from memrecon.memora import test_personas
from memrecon.probes import build_table, grading_view, true_at

MIN_TEST = 30
COND = [f"{a}/{p}" for a, p in CONDITIONS]  # note/discard, note/replace, note/keep, log/none


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [None] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def group_of(record):
    t = str(record[0]).lower() if record else "?"
    return "preference" if t == "preference" else "goal" if t.startswith("goal") else "activity"


def breakdown(title, rows, keyf, order=None):
    groups = defaultdict(list)
    for r in rows:
        groups[keyf(r)].append(r)
    names = order or sorted(groups, key=lambda g: -len(groups[g]))
    print(title)
    print(f"  {'group':22} {'n':>5}  {'discard':>8} {'replace':>8} {'keep':>8} {'log':>8}   rewritten: replace  keep")
    tests = []
    for g in names:
        rs = groups.get(g, [])
        if not rs:
            continue
        n = len(rs)
        held = [pct(sum(r[c]["end"] for r in rs), n) for c in COND]
        rw = [pct(sum(r[f"note/{p}"]["rewritten"] for r in rs), n) for p in ("replace", "keep")]
        print(f"  {str(g):22} {n:5}  {held[0]:>8} {held[1]:>8} {held[2]:>8} {held[3]:>8}   {rw[0]:>17} {rw[1]:>5}")
        if n >= MIN_TEST:
            for pol in ("replace", "keep"):
                k = f"note/{pol}"
                only_d = sum(1 for r in rs if r["note/discard"]["end"] and not r[k]["end"])
                only_p = sum(1 for r in rs if r[k]["end"] and not r["note/discard"]["end"])
                diff = 100 * (sum(r[k]["end"] for r in rs) - sum(r["note/discard"]["end"] for r in rs)) / n
                tests.append((g, pol, diff, only_d, only_p, sign_test(only_d, only_p)))
    if tests:
        adj = holm([t[5] for t in tests])
        print(f"  vs discard (groups of {MIN_TEST}+; Holm over the {len(tests)} tests in this breakdown):")
        for (g, pol, diff, od, op, p), a in zip(tests, adj):
            print(f"    {str(g):22} {pol:7} {diff:+6.1f} points  only discard {od:4}, only {pol} {op:4}  p = {p:.3g}  Holm {a:.3g}")
    print()


if __name__ == "__main__":
    cfg = stage1_config()
    path = ROOT / "results" / "stage1" / f"E53_{cfg.name}_probes.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    print(f"Stage 1 run {cfg.name}; {len(rows)} probes from {path.name}")

    # attach record, kind and session told, rebuilding the answer key as E53 section 0
    info, order_of, ops = {}, {}, defaultdict(list)
    for persona in test_personas():
        sessions = [s for _, _, s in iter_sessions(persona)]
        krows = load_rows("key", persona) + load_rows("key_split", persona)
        with_rows = {r.session for r in krows}
        failed = {s["session_id"] for s in sessions if s.get("operation") in ("add", "update", "delete") and flagged_turns(s)
                  and s["session_id"] not in with_rows}
        bad = {(record_key(s) or ("session", s["session_id"])) for s in sessions if s["session_id"] in failed}
        entries = build_table([r for r in krows if r.record not in bad])
        for p in grading_view(true_at(entries, sessions[-1]["session_id"])):
            if p["grade"] == "code" and p["state"] == "true":
                info[(persona, key_of(p))] = p
        ids = [s["session_id"] for s in sessions]
        order_of[persona] = {sid: i / len(ids) for i, sid in enumerate(ids)}
        for s in sessions:
            k = record_key(s)
            if k is not None and s.get("operation") in ("update", "delete"):
                ops[(persona, k)].append(s["session_id"])
    missing = [r for r in rows if (r["persona"], r["probe"]) not in info]
    print(f"probes matched to the answer key: {len(rows) - len(missing)} of {len(rows)} (must be all)")
    rows = [r for r in rows if (r["persona"], r["probe"]) in info]
    for r in rows:
        p = info[(r["persona"], r["probe"])]
        rec = tuple(p["record"]) if p.get("record") else ()
        r["_group"] = group_of(rec)
        r["_type"] = str(rec[0]) if rec else "?"
        r["_kind"] = p["kind"]
        later = [sid for sid in ops.get((r["persona"], rec), []) if sid > p["from_session"]]
        r["_changed"] = "no log record" if (r["persona"], rec) not in ops and r["_group"] == "goal" else ("changed later" if later else "not changed later")
        f = order_of[r["persona"]].get(p["from_session"])
        r["_third"] = "?" if f is None else ["first third", "middle third", "last third"][min(2, int(3 * f))]
    print("record types: " + ", ".join(f"{t} {n}" for t, n in Counter(r["_type"] for r in rows).most_common()))
    print("check against E53 (all probes): " + ", ".join(f"{c} {pct(sum(r[c]['end'] for r in rows), len(rows))}" for c in COND))
    print()

    breakdown("1. BY RECORD GROUP", rows, lambda r: r["_group"], ["activity", "preference", "goal"])
    breakdown("2. BY RECORD TYPE", rows, lambda r: r["_type"])
    breakdown("3. BY PROBE KIND", rows, lambda r: r["_kind"], ["number", "date", "name", "title", "item"])
    breakdown("4. BY PERSONA", rows, lambda r: r["persona"], list(test_personas()))
    breakdown("5. BY WHETHER THE RECORD WAS UPDATED OR PARTLY DELETED AFTER THE PROBE WAS TOLD", rows, lambda r: r["_changed"],
              ["not changed later", "changed later", "no log record"])
    breakdown("6. BY WHEN IN THE WEEK THE PROBE WAS TOLD", rows, lambda r: r["_third"], ["first third", "middle third", "last third"])
