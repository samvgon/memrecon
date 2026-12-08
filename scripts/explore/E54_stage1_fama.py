"""E54: Stage 1, Memora's questions: does the write policy change the answers? (D64 (9), (10))

Question: on the 7 test personas, answering Memora's 15 questions per persona from each condition's end-of-history
memory (answer_v1, top 50 memories, D60; judged by judge_v1, D61), how does FAMA under replace, keep and the log arm
compare with discard, paired per question? And what does each condition cost at answer time and in storage?
Method: reads results/stage1/<config>/answers/<persona>/<arm>_<policy>.jsonl (scripts/run_stage1_answers.py; the
set-aside overnight files are not read) and, when present, full_history.jsonl (full-history reading, D64 (9));
per question FAMA = max(0, MPA - lambda (1 - FAA)) from the judge's yes/no verdicts against Memora's expected answers
(src/memrecon/fama.py, as E46); table value = mean x 100 (Memora's Table 3 form). Paired against discard per
question: mean difference, 95% bootstrap interval over the 7 personas (10,000 draws, seed 329), and a two-sided sign
test on the questions whose FAMA differs. By category (remembering, reasoning, recommending), MPA and FAA.
Cost (D64 (10)), deviation: the call ledger cannot split calls by condition (it has no policy field, and the calls
the policies share were made once and then answered from the cache), so cost is reported from the saved records
instead: characters of the memories shown to the answer step (tokens are about characters / 4, E09), and the live
memories and their characters at the end of history.
Limits: one judge (Gemma 4, D61; agreement with Sam's labels in E42); Memora's FAMA in formula only (A8); 105
questions in all, so per-category cells are small.
"""
import json
import math
import random
from collections import defaultdict

from common import ROOT
from memrecon.fama import fama_score, table_cell
from memrecon.memora import test_personas
from memrecon.memory import MemoryStore
from memrecon.recall import REWRITE_PROMPT, SELECT_PROMPT

STAGE1 = ROOT / "results" / "stage1"
CONDITIONS = ["note_discard", "note_replace", "note_keep", "log_none"]
OPTIONAL = ["full_history"]
DRAWS, SEED = 10_000, 329


def stage1_config():
    for p in sorted(STAGE1.iterdir()):
        f = p / "config.json"
        if p.is_dir() and f.exists():
            c = json.loads(f.read_text())
            if not c.get("pilot") and not c.get("seed") and c.get("sessions") == "all" and c.get("rewrite_prompt") == REWRITE_PROMPT \
                    and c.get("select_prompt") == SELECT_PROMPT and (p / "report.md").exists():
                return p
    raise SystemExit("No finished full Stage 1 run with the current prompts.")


def score(row):
    subs, verdicts = row["sub_questions"], row["verdicts"]
    pres = [(s, v) for s, v in zip(subs, verdicts) if s["type"] == "memory_presence"]
    forg = [(s, v) for s, v in zip(subs, verdicts) if s["type"] != "memory_presence"]
    pc = sum(v == str(s["expected"]).lower() for s, v in pres)
    fc = sum(v == str(s["expected"]).lower() for s, v in forg)
    return {"fama": fama_score(pc, len(pres), fc, len(forg)), "mpa": pc / len(pres) if pres else None,
            "faa": fc / len(forg) if forg else None, "category": row["category"]}


def sign_test(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return 100 * sum(xs) / len(xs) if xs else float("nan")


if __name__ == "__main__":
    cfg = stage1_config()
    ans = cfg / "answers"
    print(f"Stage 1 run {cfg.name}; answers from {ans.relative_to(ROOT)} (answer_v1, top 50, D60; judge_v1, D61)")
    data = defaultdict(dict)  # cond -> (persona, qid) -> score
    rows_of = defaultdict(dict)
    conds = []
    for cond in CONDITIONS + OPTIONAL:
        files = [ans / p / f"{cond}.jsonl" for p in test_personas()]
        if not all(f.exists() for f in files):
            print(f"  {cond}: {sum(f.exists() for f in files)} of {len(files)} personas answered" + (", left out" if cond in OPTIONAL else ""))
            if cond in OPTIONAL:
                continue
            raise SystemExit("Not every persona is answered under every Stage 1 condition yet.")
        conds.append(cond)
        for f in files:
            for x in f.read_text(encoding="utf-8").splitlines():
                if x.strip():
                    r = json.loads(x)
                    k = (f.parent.name, r["question_id"])
                    rows_of[cond][k] = r
                    data[cond][k] = score(r) if r.get("answer") is not None and None not in r["verdicts"] else None
    keys = sorted(data["note_discard"])
    missing = {c: sum(data[c].get(k) is None for k in keys) for c in conds}
    print(f"  {len(keys)} questions; unanswered or unjudged (scored 0 FAMA, as Memora counts a failed answer): {missing}")
    print()

    print("1. FAMA, MPA, FAA (x100, mean over questions)")
    for c in conds:
        s = [data[c].get(k) for k in keys]
        print(f"  {c:13} FAMA {table_cell([x['fama'] if x else 0.0 for x in s]):5.1f}   MPA {mean([x['mpa'] for x in s if x]):5.1f}   "
              f"FAA {mean([x['faa'] for x in s if x]):5.1f}")
        for cat in ("remembering", "reasoning", "recommending"):
            ks = [k for k in keys if rows_of[c][k]["category"] == cat]
            print(f"        {cat:12} n={len(ks):3}  FAMA {table_cell([data[c][k]['fama'] if data[c].get(k) else 0.0 for k in ks]):5.1f}")
    print()

    print("2. PAIRED AGAINST DISCARD, per question (difference = condition minus discard, FAMA points)")
    rng = random.Random(SEED)
    for c in conds[1:]:
        diffs = {k: (data[c][k]["fama"] if data[c].get(k) else 0.0) - (data["note_discard"][k]["fama"] if data["note_discard"].get(k) else 0.0)
                 for k in keys}
        per = defaultdict(list)
        for k, d in diffs.items():
            per[k[0]].append(d)
        boots = []
        names = list(per)
        for _ in range(DRAWS):
            pick = [per[rng.choice(names)] for _ in names]
            n = sum(len(x) for x in pick)
            boots.append(sum(sum(x) for x in pick) / n)
        boots.sort()
        up, down = sum(d > 0 for d in diffs.values()), sum(d < 0 for d in diffs.values())
        print(f"  {c:13} mean {100 * sum(diffs.values()) / len(diffs):+5.1f}, 95% interval [{100 * boots[int(.025 * DRAWS)]:+.1f}, "
              f"{100 * boots[int(.975 * DRAWS) - 1]:+.1f}] (bootstrap over personas); higher on {up}, lower on {down}, "
              f"same on {len(diffs) - up - down} questions; sign test p = {sign_test(up, down):.3g}")
        print("        per persona: " + ", ".join(f"{p} {100 * sum(per[p]) / len(per[p]):+.1f}" for p in test_personas()))
    print()

    print("3. COST (D64 (10), from saved records; see the docstring for why not the ledger)")
    for c in conds:
        if c == "full_history":
            toks = [rows_of[c][k].get("history_tokens") or 0 for k in keys]
            print(f"  {c:13} whole history in context: mean {sum(toks) / len(toks):8.0f} tokens per question (counted by the agent's tokenizer)")
            continue
        shown = [sum(len(t) for t in rows_of[c][k].get("shown_text") or []) for k in keys]
        print(f"  {c:13} memories shown to the answer step: mean {sum(shown) / len(shown):8.0f} characters (about {sum(shown) / len(shown) / 4:6.0f} tokens) per question")
    for c in conds:
        if c in OPTIONAL:
            continue
        arm, pol = c.split("_")
        live, chars = [], []
        for p in test_personas():
            run = sorted((r for r in (cfg / p / arm / pol).glob("run_*") if (r / "summary.json").exists()), key=lambda r: int(r.name[4:]))[-1]
            snaps = [s for s in sorted((run / "snapshots").glob("session_*.json")) if not s.name.endswith(".summary.json")]
            st = MemoryStore.load(snaps[-1])
            live.append(len(st.active()))
            chars.append(sum(len(m.text) for m in st.active()))
        print(f"  {c:13} at the end of history: {sum(live) / len(live):6.1f} live memories, {sum(chars) / len(chars):8.0f} characters per persona (mean)")
