"""E63: Stage 1, Memora's questions by type: where does each condition's answer score differ from discard? (exploratory)

Question: E54 prints FAMA per question type (remembering, reasoning, recommending; 35 test questions each) but no
paired comparison. Within each type, how do replace, keep, the log arm and full-history reading differ from discard,
paired per question, and in which part of FAMA (current facts mentioned, MPA, or outdated facts avoided, FAA)?
Method: reads the same answers and verdicts as E54 and scores them with E54's own functions (stage1_config, score;
unanswered or unjudged questions count 0 FAMA, as E54). Per type and condition: mean FAMA, MPA and FAA; the mean
per-question difference from discard with a 95% bootstrap interval over the 7 personas (10,000 draws, seed 329, as
E54) and a two-sided sign test on the questions whose FAMA differs; Holm over all the sign tests (4 conditions x 3
types).
Limits: exploratory, not pre-registered; 35 questions per type (5 per persona), so intervals are wide; one judge.
"""
import random
from collections import defaultdict

from E54_stage1_fama import CONDITIONS, DRAWS, OPTIONAL, SEED, mean, score, sign_test, stage1_config
from common import ROOT
from memrecon.memora import test_personas

import json

TYPES = ("remembering", "reasoning", "recommending")


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [None] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


if __name__ == "__main__":
    cfg = stage1_config()
    ans = cfg / "answers"
    print(f"Stage 1 run {cfg.name}; answers from {ans.relative_to(ROOT)} (as E54)")
    data, cat_of, conds = defaultdict(dict), {}, []
    for cond in CONDITIONS + OPTIONAL:
        files = [ans / p / f"{cond}.jsonl" for p in test_personas()]
        if not all(f.exists() for f in files):
            if cond in OPTIONAL:
                print(f"  {cond}: not answered for every persona, left out")
                continue
            raise SystemExit("Not every persona is answered under every Stage 1 condition.")
        conds.append(cond)
        for f in files:
            for x in f.read_text(encoding="utf-8").splitlines():
                if x.strip():
                    r = json.loads(x)
                    k = (f.parent.name, r["question_id"])
                    cat_of.setdefault(k, r["category"])
                    data[cond][k] = score(r) if r.get("answer") is not None and None not in r["verdicts"] else None
    keys = sorted(data["note_discard"])
    print(f"  {len(keys)} questions: " + ", ".join(f"{t} {sum(cat_of[k] == t for k in keys)}" for t in TYPES))
    print()

    def fama(c, k):
        return data[c][k]["fama"] if data[c].get(k) else 0.0

    print("1. BY TYPE: FAMA, MPA, FAA (x100, mean over questions; unanswered count 0 FAMA, as E54)")
    for t in TYPES:
        ks = [k for k in keys if cat_of[k] == t]
        print(f"  {t} (n={len(ks)})")
        for c in conds:
            s = [data[c].get(k) for k in ks]
            print(f"    {c:13} FAMA {100 * sum(fama(c, k) for k in ks) / len(ks):5.1f}   MPA {mean([x['mpa'] for x in s if x]):5.1f}   "
                  f"FAA {mean([x['faa'] for x in s if x]):5.1f}")
    print()

    print("2. PAIRED AGAINST DISCARD WITHIN EACH TYPE (condition minus discard, FAMA points)")
    rng = random.Random(SEED)
    tests = []
    for t in TYPES:
        ks = [k for k in keys if cat_of[k] == t]
        for c in conds[1:]:
            diffs = {k: fama(c, k) - fama("note_discard", k) for k in ks}
            per = defaultdict(list)
            for k, d in diffs.items():
                per[k[0]].append(d)
            names = list(per)
            boots = []
            for _ in range(DRAWS):
                pick = [per[rng.choice(names)] for _ in names]
                boots.append(sum(sum(x) for x in pick) / sum(len(x) for x in pick))
            boots.sort()
            up, down = sum(d > 0 for d in diffs.values()), sum(d < 0 for d in diffs.values())
            p = sign_test(up, down)
            tests.append((t, c, 100 * sum(diffs.values()) / len(diffs), 100 * boots[int(.025 * DRAWS)], 100 * boots[int(.975 * DRAWS) - 1], up, down, p))
    adj = holm([x[7] for x in tests])
    for (t, c, d, lo, hi, up, down, p), a in zip(tests, adj):
        print(f"  {t:12} {c:13} {d:+6.1f}  95% interval [{lo:+.1f}, {hi:+.1f}]  higher on {up:2}, lower on {down:2}  "
              f"sign test p = {p:.3g}  Holm {a:.3g}")
