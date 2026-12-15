"""E65: does Stage 1's result hold for other agent model families? (D69, D70, D71)

Question: with the agent model changed and everything else as in the main run (prompts, retrieval, ingestion,
write policies, the local Gemma judge, the answer key and grader), is a detail held at the end under replace, keep
and the log arm as often as under discard, and do the answers (FAMA) change, for each of DeepSeek V4 Flash,
Mistral Small 2603 and Claude Haiku 5.5, alongside the main run's Qwen3.6-35B-A3B?
Method: every finished full Stage 1 run with the current prompts (pilot false, no seed, all sessions, report.md),
one per agent model; for each, E53's analysis (fidelity, D64 (2)-(7)) and then E54's (answers and cost, D64 (9),
(10)) are run with their code unchanged: the source is executed as written, except that the one line choosing the
run (`cfg = stage1_config()`) is given this model's run instead. (Their own `stage1_config()` takes the first
finished full run, which is no longer unique once other models have runs.) The main run (Qwen) comes first, so its
sections can be checked against E53.txt and E54.txt. Then a summary across models from the per-probe files E53
writes (results/stage1/E53_<config>_probes.jsonl): share held at the end and the difference from discard, over all
probes and over the probes the condition rewrote, with E53's sign test. Bootstrap intervals are in each model's
own E53 section.
Limits: one development-persona pilot per model checked only that it runs (D69); hosted models are not the local
4-bit Qwen and differ in host and serving (DeepSeek pinned to DeepInfra, Mistral to Mistral, Haiku unpinned, D70);
each model is one run (no fresh-call repeat); the analysis is D64's, fixed for the main run, applied unchanged.
Models are reported side by side, never pooled.
"""
import json
from collections import defaultdict
from pathlib import Path

from common import ROOT
from memrecon.recall import REWRITE_PROMPT, SELECT_PROMPT

HERE = Path(__file__).parent
STAGE1 = ROOT / "results" / "stage1"
MAIN_AGENT = "qwen3.6-35b-a3b-ud-q4_k_m"
LINE = "    cfg = stage1_config()\n"


def full_runs():
    runs = defaultdict(list)
    for p in sorted(STAGE1.iterdir()):
        f = p / "config.json"
        if p.is_dir() and f.exists():
            c = json.loads(f.read_text())
            if not c.get("pilot") and not c.get("seed") and c.get("sessions") == "all" and c.get("rewrite_prompt") == REWRITE_PROMPT \
                    and c.get("select_prompt") == SELECT_PROMPT and (p / "report.md").exists():
                runs[c.get("agent")].append(p)
    for agent, ps in runs.items():
        if len(ps) != 1:
            raise SystemExit(f"{agent}: {len(ps)} finished full runs ({[p.name for p in ps]}); expected one")
    return {a: ps[0] for a, ps in sorted(runs.items(), key=lambda kv: (kv[0] != MAIN_AGENT, kv[0]))}


def run_unchanged(script, cfg):
    path = HERE / script
    src = path.read_text(encoding="utf-8")
    if src.count(LINE) != 1:
        raise SystemExit(f"{script}: expected the line {LINE.strip()!r} exactly once")
    code = compile(src.replace(LINE, "    cfg = __E65_CFG__\n"), str(path), "exec")
    exec(code, {"__name__": "__main__", "__file__": str(path), "__E65_CFG__": cfg})


def sign_test(b, c):
    from math import comb
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


runs = full_runs()
print("Finished full Stage 1 runs, one per agent model:")
for agent, cfg in runs.items():
    print(f"  {agent:32} {cfg.name}" + ("   (main run, D63)" if agent == MAIN_AGENT else ""))
print()

for agent, cfg in runs.items():
    print("=" * 110)
    print(f"AGENT {agent}  (run {cfg.name})")
    print("=" * 110)
    print("--- E53's analysis (fidelity) ---")
    run_unchanged("E53_stage1_fidelity.py", cfg)
    print()
    if (cfg / "answers").is_dir():
        print("--- E54's analysis (answers and cost) ---")
        run_unchanged("E54_stage1_fama.py", cfg)
    else:
        print("--- no answers for this run (scripts/run_stage1_answers.py not run) ---")
    print()

print("=" * 110)
print("SUMMARY ACROSS AGENT MODELS (from E53's per-probe files; points = condition minus discard)")
print("=" * 110)
conds = ["note/replace", "note/keep", "log/none"]
print(f"  {'agent':32} {'probes':>6} {'discard':>8}  " + "  ".join(f"{c:>26}" for c in conds) + "   rewritten only: replace / keep")
for agent, cfg in runs.items():
    rows = [json.loads(x) for x in (STAGE1 / f"E53_{cfg.name}_probes.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    n = len(rows)
    d = sum(r["note/discard"]["end"] for r in rows)
    cells = []
    for c in conds:
        only_d = sum(r["note/discard"]["end"] and not r[c]["end"] for r in rows)
        only_c = sum(r[c]["end"] and not r["note/discard"]["end"] for r in rows)
        cells.append(f"{100 * (sum(r[c]['end'] for r in rows) - d) / n:+6.1f} (p={sign_test(only_d, only_c):.2g})".rjust(26))
    rw = []
    for c in conds[:2]:
        ks = [r for r in rows if r[c]["rewritten"]]
        rw.append(f"{100 * (sum(r[c]['end'] for r in ks) - sum(r['note/discard']['end'] for r in ks)) / len(ks):+.1f} (n={len(ks)})" if ks else "none")
    print(f"  {agent:32} {n:>6} {100 * d / n:7.1f}%  " + "  ".join(cells) + "   " + " / ".join(rw))
