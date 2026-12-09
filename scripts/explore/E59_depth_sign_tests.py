"""E59: Stage 1, by depth: is each depth group's difference from discard larger than chance? (exploratory)

Question: E53 section 4 reports, per depth group, the share of probes held at the end under replace and keep and
under discard for the same probes, but no test. For each group, how many probes are held under only one of the two
conditions, and does a two-sided sign test on those find a difference?
Method: reads E53's per-probe file, results/stage1/E53_<config>_probes.jsonl (one line per probe, with each
condition's told / end / depth; written by E53 and not changed here). Groups exactly as E53 section 4: probes held
when told in the policy's own run, grouped by the depth of the probe's family at the end in that run (1, 2, 3, 4+),
groups under E53's MIN_GROUP merged into the one below (E53's merge_groups). For each group: held at the end under
the policy and under discard (checked against E53's printed rates), probes held only under discard and only under
the policy, and E53's sign_test on those two counts. Holm adjustment across the 8 tests (2 policies x 4 groups).
Limits: exploratory, not part of D64's pre-registered tests; depth groups are different probes, and depth counts the
user's own updates as well as the agent's rewrites (no since_user split here).
"""
import json
from collections import defaultdict

from common import ROOT
from E53_stage1_fidelity import depth_group, merge_groups, pct, sign_test, stage1_config

cfg = stage1_config()
path = ROOT / "results" / "stage1" / f"E53_{cfg.name}_probes.jsonl"
rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
print(f"Stage 1 run {cfg.name}; {len(rows)} probes from {path.name}")

tests = []
for pol in ("replace", "keep"):
    k = f"note/{pol}"
    told = [r for r in rows if r[k]["told"]]
    counts = defaultdict(int)
    for r in told:
        counts[depth_group(r[k]["depth"])] += 1
    mapping = merge_groups(counts)
    groups = defaultdict(list)
    for r in told:
        groups[mapping[depth_group(r[k]["depth"])]].append(r)
    print(f"\nnote/{pol}: probes held when told {len(told)}")
    for g in sorted(groups):
        rs = groups[g]
        n = len(rs)
        v = sum(r[k]["end"] for r in rs)
        base = sum(r["note/discard"]["end"] for r in rs)
        only_d = sum(r["note/discard"]["end"] and not r[k]["end"] for r in rs)
        only_p = sum(r[k]["end"] and not r["note/discard"]["end"] for r in rs)
        p = sign_test(only_d, only_p)
        tests.append((pol, g, p))
        name = f"{g}+" if g == 4 else str(g)
        print(f"  depth {name:<3} n={n:>4}  held {pol} {pct(v, n)}  discard {pct(base, n)}  difference {100 * (v - base) / n:+.1f} points;"
              f"  only discard {only_d}, only {pol} {only_p}, sign test p = {p:.3g}")

# Holm across all tests
order = sorted(range(len(tests)), key=lambda i: tests[i][2])
m = len(tests)
adj = [None] * m
running = 0.0
for rank, i in enumerate(order):
    running = max(running, min(1.0, (m - rank) * tests[i][2]))
    adj[i] = running
print(f"\nHolm-adjusted p ({m} tests):")
for (pol, g, p), a in zip(tests, adj):
    name = f"{g}+" if g == 4 else str(g)
    print(f"  {pol:<7} depth {name:<3} p = {p:.3g}  Holm {a:.3g}")
