"""E60: What does a test persona's week look like, session by session? (descriptive, for the report's environment section)

Question: on the 7 test personas, how many sessions of each type and operation are there; how many answer-key rows
does a session contribute (by the session's operation, by status, by kind); how many details are told, changed,
finished or dropped over the week; and how many of the probes E53 grades (code-graded details true at the end) does
each session introduce, and when in the week? Per probe: how many update and delete sessions does its record have,
over the week and after the probe was told, and how many earlier values did its own field have?
Method: reads Memora's sessions (as E01) and the frozen answer key, results/probes/key_*.jsonl and key_split_*.jsonl
(scripts/build_answer_key.py), loaded and filtered exactly as E53 section 0 (records of sessions whose extraction
failed are left out), so section 5's total must equal E53's 1,449 probes. Records (assumption A10, common.record_key)
are counted from Memora's own add/update/delete log. No model calls; seconds.
Limits: descriptive counts only. Rows are the extractor's rows (before build_table), so a detail told twice is two
rows; "entries" in section 4 are build_table's view of what is true when. A probe "introduced" in a session is the
session its true-at-the-end entry starts from (an updated value starts at its update).
"""
import statistics
from collections import Counter, defaultdict

from common import flagged_turns, iter_sessions, record_key
from E53_stage1_fidelity import load_rows
from memrecon.memora import test_personas
from memrecon.probes import build_table, grading_view, true_at


def dist(xs):
    """n, mean, median, max and the share that are 0."""
    if not xs:
        return "n 0"
    return (f"n {len(xs):4}  mean {statistics.mean(xs):5.2f}  median {statistics.median(xs):4.1f}  max {max(xs):3}  "
            f"zero {sum(1 for x in xs if x == 0):4} ({100 * sum(1 for x in xs if x == 0) / len(xs):4.1f}%)")


def op_of(s):
    return f"{s.get('session_type')}/{s.get('operation') or '-'}"


if __name__ == "__main__":
    personas = test_personas()
    sessions_of, rows_of, entries_of, kept_rows_of, failed_of = {}, {}, {}, {}, {}
    for p in personas:
        sessions = [s for _, _, s in iter_sessions(p)]
        rows = load_rows("key", p) + load_rows("key_split", p)
        with_rows = {r.session for r in rows}
        failed = {s["session_id"] for s in sessions if s.get("operation") in ("add", "update", "delete") and flagged_turns(s)
                  and s["session_id"] not in with_rows}
        bad = {(record_key(s) or ("session", s["session_id"])) for s in sessions if s["session_id"] in failed}
        kept = [r for r in rows if r.record not in bad]
        sessions_of[p], rows_of[p], kept_rows_of[p], failed_of[p] = sessions, rows, kept, failed
        entries_of[p] = build_table(kept)

    all_sessions = [(p, s) for p in personas for s in sessions_of[p]]
    print(f"Test personas ({len(personas)}): {', '.join(personas)}")
    print()

    # -- 1 -------------------------------------------------------------------------------------------
    print("1. SESSIONS BY TYPE AND OPERATION (Memora's log; E01's view, test personas only)")
    c = Counter(op_of(s) for _, s in all_sessions)
    n = len(all_sessions)
    for k, v in c.most_common():
        print(f"  {k:24} {v:5}  {100 * v / n:5.1f}%")
    print(f"  {'total':24} {n:5}")
    per = [len(sessions_of[p]) for p in personas]
    print(f"  per persona: {', '.join(f'{p} {len(sessions_of[p])}' for p in personas)} (range {min(per)}-{max(per)})")
    flag = Counter()
    for _, s in all_sessions:
        flag[op_of(s)] += len(flagged_turns(s))
    print("  flagged user turns (share_memory) by session kind: " + ", ".join(f"{k} {v}" for k, v in flag.most_common() if v))
    print(f"  dates: {min(s['date'] for _, s in all_sessions)} to {max(s['date'] for _, s in all_sessions)}")
    print()

    # -- 2 -------------------------------------------------------------------------------------------
    print("2. ANSWER-KEY ROWS PER SESSION (all extracted rows, before E53's exclusion), by the session's kind")
    rows_in = Counter((p, r.session) for p in personas for r in rows_of[p])
    total_rows = sum(len(rows_of[p]) for p in personas)
    print(f"  rows {total_rows} over {n} sessions: {total_rows / n:.2f} per session on average; "
          f"per persona: {', '.join(f'{p} {len(rows_of[p])}' for p in personas)}")
    by_kind = defaultdict(list)
    for p, s in all_sessions:
        by_kind[op_of(s)].append(rows_in[(p, s["session_id"])])
    for k, xs in sorted(by_kind.items(), key=lambda kv: -len(kv[1])):
        print(f"  {k:24} {dist(xs)}")
    nonzero = [x for x in rows_in.values() if x]
    print(f"  sessions with at least one row: {dist(nonzero)}")
    hist = Counter(min(x, 10) for x in nonzero)
    print("  rows in a session that has any (10 = 10 or more): " + ", ".join(f"{k}: {hist[k]}" for k in sorted(hist)))
    excluded = sum(len(failed_of[p]) for p in personas)
    left_out = sum(len(rows_of[p]) - len(kept_rows_of[p]) for p in personas)
    print(f"  sessions whose extraction failed {excluded}; rows left out with their records {left_out} (as E53)")
    print()

    # -- 3 -------------------------------------------------------------------------------------------
    print("3. ROWS BY STATUS AND KIND (rows E53 uses)")
    kept_all = [r for p in personas for r in kept_rows_of[p]]
    op_by_session = {(p, s["session_id"]): op_of(s) for p, s in all_sessions}
    st = Counter(r.status for r in kept_all)
    print("  status: " + ", ".join(f"{k} {v}" for k, v in st.most_common()) + f"  (total {len(kept_all)})")
    print("  kind:   " + ", ".join(f"{k} {v}" for k, v in Counter(r.kind for r in kept_all).most_common()))
    print("  origin: " + ", ".join(f"{k} {v}" for k, v in Counter(r.origin for r in kept_all).most_common()))
    print("  status by the session's kind:")
    sx = defaultdict(Counter)
    for p in personas:
        for r in kept_rows_of[p]:
            sx[op_by_session.get((p, r.session), "?")][r.status] += 1
    for k in sorted(sx, key=lambda k: -sum(sx[k].values())):
        print(f"    {k:24} " + ", ".join(f"{a} {b}" for a, b in sx[k].most_common()))
    print()

    # -- 4 -------------------------------------------------------------------------------------------
    print("4. OVER THE WEEK: answer-key entries (build_table: what is true when)")
    ent = [e for p in personas for e in entries_of[p]]
    first = [e for e in ent if e["status"] in ("new", "added", "updated") and e["state"] == "true"]
    closed = [e for e in first if e["until_session"] is not None]
    print(f"  details told as true (new or updated): {len(first)}; closed before the end: {len(closed)} "
          f"({100 * len(closed) / max(1, len(first)):.1f}%); still true at the end: {len(first) - len(closed)}")
    how, closed_ids = Counter(), {id(e) for e in closed}
    for p in personas:
        for e in entries_of[p]:
            if id(e) in closed_ids:
                same = [x for x in entries_of[p] if x is not e and x["record"] == e["record"] and x["from_session"] == e["until_session"]]
                how[next((x["status"] for x in same if x["status"] in ("updated", "done", "no longer")), "removed (or replaced, no new entry)")] += 1
    print("  how they closed (an entry of the same record starting in the closing session): "
          + ", ".join(f"{k} {v}" for k, v in how.most_common()))
    end_state = Counter(e["state"] for p in personas for e in true_at(entries_of[p], sessions_of[p][-1]["session_id"]))
    print("  entries holding at the end, by state: " + ", ".join(f"{k} {v}" for k, v in end_state.most_common()))
    print()

    # -- 5 -------------------------------------------------------------------------------------------
    print("5. PROBES (E53's: code-graded, true at the end) BY THE SESSION THAT INTRODUCED THEM")
    probes = []
    for p in personas:
        last = sessions_of[p][-1]["session_id"]
        probes += [(p, q) for q in grading_view(true_at(entries_of[p], last)) if q["grade"] == "code" and q["state"] == "true"]
    print(f"  probes {len(probes)} (E53: 1,449; must match)")
    intro = Counter((p, q["from_session"]) for p, q in probes)
    by_kind2 = defaultdict(list)
    for p, s in all_sessions:
        by_kind2[op_of(s)].append(intro[(p, s["session_id"])])
    for k, xs in sorted(by_kind2.items(), key=lambda kv: -len(kv[1])):
        print(f"  {k:24} sessions {len(xs):4}; probes {sum(xs):5}; {dist(xs)}")
    nz = [x for x in intro.values() if x]
    print(f"  sessions introducing at least one probe: {len(nz)} of {n} ({100 * len(nz) / n:.1f}%); among them {dist(nz)}")
    print("  by kind: " + ", ".join(f"{k} {v}" for k, v in Counter(q["kind"] for _, q in probes).most_common()))
    third = Counter()
    for p, q in probes:
        ids = [s["session_id"] for s in sessions_of[p]]
        third[min(2, 3 * ids.index(q["from_session"]) // len(ids)) if q["from_session"] in ids else "?"] += 1
    print("  when in the week (by session position): " + ", ".join(
        f"{['first', 'middle', 'last'][k] if k != '?' else '?'} third {v}" for k, v in sorted(third.items(), key=lambda kv: str(kv[0]))))
    print()

    # -- 6 -------------------------------------------------------------------------------------------
    print("6. RECORDS (Memora's log, A10): how often each thing the user told about is changed")
    ops = defaultdict(Counter)
    for p, s in all_sessions:
        k = record_key(s)
        if k is not None and s.get("operation"):
            ops[(p, k)][s["operation"]] += 1
    added = [k for k in ops if ops[k]["add"]]
    print(f"  records {len(ops)}; with an add {len(added)}; updated at least once {sum(1 for k in ops if ops[k]['update'])}; "
          f"deleted {sum(1 for k in ops if ops[k]['delete'])}; never updated or deleted {sum(1 for k in ops if not ops[k]['update'] and not ops[k]['delete'])}")
    print("  updates per updated record: " + ", ".join(
        f"{u}: {v}" for u, v in sorted(Counter(ops[k]['update'] for k in ops if ops[k]['update']).items())))
    print("  by record type: " + ", ".join(f"{t} {v}" for t, v in Counter(k[1][0] for k in ops).most_common()))
    print()

    # -- 7 -------------------------------------------------------------------------------------------
    print("7. PER PROBE: changes to the probe's record (Memora's log) and to the probe's own field (answer key)")
    sess_ops = defaultdict(list)  # (persona, record) -> [(session_id, operation)]
    for p, s in all_sessions:
        k = record_key(s)
        if k is not None and s.get("operation"):
            sess_ops[(p, k)].append((s["session_id"], s["operation"]))
    found = [(p, q) for p, q in probes if (p, tuple(q["record"])) in sess_ops]
    print(f"  probes whose record is in Memora's log: {len(found)} of {len(probes)} (the rest are not counted below)")
    for label, after in (("whole week", False), ("after the probe was told", True)):
        for op in ("update", "delete"):
            xs = [sum(1 for sid, o in sess_ops[(p, tuple(q["record"]))] if o == op and (not after or sid > q["from_session"]))
                  for p, q in found]
            print(f"  {op:6} sessions on the probe's record, {label:24}: {dist(xs)}")
    xs = [sum(1 for sid, o in sess_ops[(p, tuple(q["record"]))] if o in ("update", "delete") and sid > q["from_session"]) for p, q in found]
    print("  update or delete sessions on the record after the probe was told (5 = 5 or more): "
          + ", ".join(f"{k}: {v}" for k, v in sorted(Counter(min(x, 5) for x in xs).items())))
    # the probe's own field: earlier values of the same record and field that closed before or when this one started
    earlier = []
    for p, q in probes:
        earlier.append(sum(1 for e in entries_of[p] if e["record"] == q["record"] and e["field"] == q["field"] and e is not q
                           and e["state"] == "true" and e["until_session"] is not None and e["until_session"] <= q["from_session"]))
    print(f"  probes that are an updated value (status updated): {sum(1 for _, q in probes if q['status'] == 'updated')}")
    print(f"  earlier values of the probe's own field, closed by the time it was told: {dist(earlier)}")
