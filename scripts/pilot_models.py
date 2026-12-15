"""Second-family pilot report (D69): did each candidate agent model pass, on its development-persona pilot?

Reads the call ledger only (no model calls, free). For every agent model with calls tagged `stage1-pilot`
(ingestion and recall, scripts/run_stage1.py --pilot) or `stage1-pilot-answers` (scripts/run_stage1_answers.py
--pilot), reports calls, rejected calls by reason, cost and latency, projects the cost of the full test run
(the 7 test personas, every condition, answers included; full history excluded), and applies D69's pass rule,
fixed before any pilot ran:
  (1) at most 5% of the agent's calls rejected (unparseable, cut off, failed, or reasoning text);
  (2) thinking confirmed off: no call rejected for reasoning text;
  (3) projected full test run at most $40.
Every model that passes goes into the full run; fidelity on the pilot persona plays no part (D69).

Projection: ingestion and recall cost scale with sessions (pilot cost x test sessions / pilot sessions);
answering scales with questions (pilot answer cost x 7, one persona's conditions to seven). Rough by design:
a test persona is not the pilot persona.

Usage (any machine with the ledger; on the EVO-X2 after a pilot):
  uv run python scripts/pilot_models.py
  uv run python scripts/pilot_models.py --model deepseek/deepseek-v4-pro --cap 65   # one model; exit status 0 if it passes
D72 raised the cap for its batch to $65 per model (--cap); the other checks are unchanged.
"""
import argparse
import json
import sys
from collections import defaultdict

from memrecon.llm import read_ledger
from memrecon.memora import ROOT, sessions as load_sessions, test_personas

ap = argparse.ArgumentParser()
ap.add_argument("--model", help="report only this agent model (OpenRouter ID); exit status 0 if it passes, 1 if not")
ap.add_argument("--cap", type=float, default=40.0, help="projected full-run cap in USD (D69: 40; D72's batch: 65)")
args = ap.parse_args()
MAX_REJECTED, MAX_PROJECTED_USD = 0.05, args.cap
TAGS = {"stage1-pilot": "run", "stage1-pilot-answers": "answers"}

rows = [r for r in read_ledger() if r.get("role") == "agent" and r.get("tag") in TAGS and (not args.model or r.get("model") == args.model)]
if not rows:
    print(f"No pilot calls in the ledger{' for ' + args.model if args.model else ''} yet (tags stage1-pilot, stage1-pilot-answers).")
    sys.exit(1)


def pilot_sessions(model):
    """Sessions the model's pilot run replayed: from its finished pilot config(s) under results/stage1."""
    n = 0
    for cfg in sorted((ROOT / "results" / "stage1").glob("*/config.json")):
        c = json.loads(cfg.read_text())
        if c.get("pilot") and c.get("agent") == model:
            for persona_dir in (p for p in cfg.parent.iterdir() if p.is_dir() and p.name != "answers"):
                n = max(n, min(c["sessions"], len(load_sessions(persona_dir.name))))
    return n


test_sessions = sum(len(load_sessions(p)) for p in test_personas())
by_model = defaultdict(list)
for r in rows:
    by_model[r["model"]].append(r)

passed = {}
for model, rs in sorted(by_model.items()):
    calls = len(rs)
    reasons = defaultdict(int)
    for r in rs:
        if r.get("outcome") not in ("ok", "empty"):
            reasons[r.get("outcome") or "rejected"] += 1
    rejected = sum(reasons.values())
    cost = {part: sum(r.get("cost_usd") or 0.0 for r in rs if TAGS[r["tag"]] == part) for part in ("run", "answers")}
    unpriced = sum(r.get("cost_usd") is None for r in rs)
    served = sorted({r.get("served_by", "") for r in rs})
    latency = sum(r.get("latency_s") or 0 for r in rs) / calls
    n_sess = pilot_sessions(model)
    projected = (cost["run"] * test_sessions / n_sess if n_sess else float("nan")) + cost["answers"] * len(test_personas())
    checks = {
        f"rejected <= {MAX_REJECTED:.0%}": rejected / calls <= MAX_REJECTED,
        "thinking off (no reasoning rejections)": reasons.get("reasoning", 0) == 0,
        f"projected full run <= ${MAX_PROJECTED_USD:.0f}": projected <= MAX_PROJECTED_USD,
        "answers piloted": cost["answers"] > 0 or any(TAGS[r["tag"]] == "answers" for r in rs),
    }
    print(f"\n{model}  (served by {', '.join(served)})")
    print(f"  calls {calls}; rejected {rejected} ({rejected / calls:.1%})" + (f": {dict(reasons)}" if reasons else ""))
    print(f"  cost: run ${cost['run']:.4f} over {n_sess} sessions, answers ${cost['answers']:.4f}"
          + (f"; {unpriced} calls with no cost reported" if unpriced else "") + f"; mean latency {latency:.1f} s")
    print(f"  projected full test run ({test_sessions} sessions, {len(test_personas())} personas): ${projected:.2f}")
    for name, ok in checks.items():
        print(f"  [{'pass' if ok else 'FAIL'}] {name}")
    passed[model] = all(checks.values())
    print(f"  => {'PASSES: enters the full run' if passed[model] else 'does not pass'}")

if args.model:
    sys.exit(0 if passed.get(args.model) else 1)
