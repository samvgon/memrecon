"""E64: real examples for the report's appendix: one probe per record type, one outdated value, one small-talk line.

Question: what does a probe look like for each kind of record the user talks about, in the user's own words?
Method: on the 7 test personas, the answer key exactly as E53 section 0 (same rows, records of failed sessions left
out). For each record type (the first part of the row's record), one code-graded probe current at the end, drawn at
random (seed 329) while covering every probe kind (number, date, name, title, item) at least once where possible;
printed with the persona, session, session type and operation, the field, the kind and the user's line it came from.
Then one outdated probe that an update replaced (a code-graded value of a record and field whose later value is also
in the key), with both lines; and one user line from a session with nothing to remember. Illustrative only; no
decision rests on it. No model calls.
"""
import random
from collections import defaultdict

from common import flagged_turns, iter_sessions, record_key
from E53_stage1_fidelity import load_rows
from memrecon.memora import test_personas
from memrecon.probes import build_table, grading_view, true_at

SEED = 329
KINDS = ("number", "date", "name", "title", "item")

if __name__ == "__main__":
    rng = random.Random(SEED)
    current, outdated, smalltalk = defaultdict(list), [], []
    for persona in test_personas():
        sessions = [s for _, _, s in iter_sessions(persona)]
        by_id = {s["session_id"]: s for s in sessions}
        rows = load_rows("key", persona) + load_rows("key_split", persona)
        with_rows = {r.session for r in rows}
        failed = {s["session_id"] for s in sessions if s.get("operation") in ("add", "update", "delete") and flagged_turns(s)
                  and s["session_id"] not in with_rows}
        bad = {(record_key(s) or ("session", s["session_id"])) for s in sessions if s["session_id"] in failed}
        rows = [r for r in rows if r.record not in bad]
        line_of = {r.row_id: r.line for r in rows}
        entries = build_table(rows)

        def said(sid, n):
            conv = by_id[sid].get("conversation", [])
            return conv[n - 1].get("message", "") if n and 0 < n <= len(conv) else "(line not found)"

        last = sessions[-1]["session_id"]
        for p in grading_view(true_at(entries, last)):
            if p["grade"] == "code" and p["state"] == "true":
                rec = tuple(p["record"]) if p.get("record") else ("?",)
                current[str(rec[0])].append((persona, p, said(p["from_session"], line_of.get(p.get("row_id")))))
        gone = [p for p in grading_view([e for e in entries if e["state"] == "true" and e["until_session"] is not None]) if p["grade"] == "code"]
        for p in gone:
            later = [e for e in entries if e["record"] == p["record"] and e["field"] == p["field"] and e["from_session"] == p["until_session"]
                     and e["state"] == "true" and e.get("status") == "updated"]
            if later:
                q = later[0]
                outdated.append((persona, p, said(p["from_session"], line_of.get(p.get("row_id"))), q, said(q["from_session"], line_of.get(q.get("row_id")))))
        for s in sessions:
            if s.get("session_type") == "no_memory":
                users = [t.get("message", "") for t in s.get("conversation", []) if t.get("speaker") == "user_agent"]
                if len(users) > 2:
                    smalltalk.append((persona, s["session_id"], users[len(users) // 2]))

    print("1. ONE CURRENT PROBE PER RECORD TYPE (seed 329; kinds covered greedily)")
    used_kinds = set()
    for rtype in sorted(current, key=lambda t: -len(current[t])):
        pool = current[rtype]
        rng.shuffle(pool)
        pick = next((x for x in pool if x[1]["kind"] not in used_kinds), pool[0])
        used_kinds.add(pick[1]["kind"])
        persona, p, line = pick
        print(f"  {rtype} (pool {len(pool)}): {persona}, session {p['from_session']}; field {p['field']!r}; kind {p['kind']}; "
              f"probe {p['detail']!r}")
        print(f"      user said: {line!r}")
    print(f"  kinds covered: {sorted(used_kinds)}")
    print()
    print(f"2. ONE OUTDATED PROBE AND THE VALUE THAT REPLACED IT (pool {len(outdated)})")
    if outdated:
        persona, p, line, q, qline = rng.choice(outdated)
        print(f"  {persona}; record {tuple(p['record'])!r}; field {p['field']!r}; kind {p['kind']}")
        print(f"      told (session {p['from_session']}): {p['detail']!r}; user said: {line!r}")
        print(f"      replaced (session {q['from_session']}): {q['detail']!r}; user said: {qline!r}")
    print()
    print(f"3. ONE LINE FROM A SESSION WITH NOTHING TO REMEMBER (pool {len(smalltalk)})")
    if smalltalk:
        persona, sid, line = rng.choice(smalltalk)
        print(f"  {persona}, session {sid}: {line!r}")
