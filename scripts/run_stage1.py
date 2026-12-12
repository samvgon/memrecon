"""Stage 1 (Q1, D63): replay the held-out test personas under each write policy. See src/memrecon/stage1.py.

Conditions: the note arm under discard, replace and keep; the log arm (append-only reference, no recall).
For each persona the note policies run in that order (discard first, so the calls replace and keep share
with it come from the cache), then the log arm. A finished persona x arm x policy is skipped; an interrupted
one starts a fresh attempt, replaying from the cache.

Usage (on the EVO-X2, agent and embedding servers up; inside tmux for the full run):
  uv run python scripts/run_stage1.py                                         # all test personas, all conditions
  uv run python scripts/run_stage1.py --pilot 10 --personas financial_analyst # pilot: a development persona, first 10 sessions
Results: results/stage1/<config id>/<persona>/<arm>/<policy>/run_<n>/ (sessions/, snapshots/, events.jsonl,
summary.json) and report.md; progress in results/stage1/progress.log. A pilot goes to its own config id and
may only use development personas, so it never counts as, or peeks at, the test run.
"""
import argparse
import json
import sys
import time

from memrecon.embed import Embedder
from memrecon.llm import BudgetExceeded, client as model_client, endpoint
from memrecon.memora import ROOT, dev_personas, sessions as load_sessions, test_personas
from memrecon.monitor import wait_for_memory
from memrecon.recall import RECALL_K, RECALL_THRESHOLD, REWRITE_PROMPT, SELECT_PROMPT
from memrecon.stage0 import ARMS, config_id, finished, next_attempt
from memrecon.stage1 import POLICIES, policy_run

ap = argparse.ArgumentParser()
ap.add_argument("--personas", nargs="*", default=None, help="default: all test personas")
ap.add_argument("--arms", nargs="*", default=["note", "log"], choices=list(ARMS))
ap.add_argument("--policies", nargs="*", default=None, help="note-arm policies to run (default: discard replace keep)")
ap.add_argument("--pilot", type=int, default=0, help="pilot: only the first N sessions, development personas only")
ap.add_argument("--seed", type=int, default=0, help="0: the main run. N > 0: every agent call is sent with request seed N, so none comes "
                "from the cache (temperature stays 0; differences come from the server's nondeterminism, E37); its own config id")
args = ap.parse_args()

if args.pilot:
    personas = args.personas or dev_personas()[:1]
    if any(p not in dev_personas() for p in personas):
        sys.exit("A pilot runs on development personas only.")
else:
    personas = args.personas or test_personas()
    if any(p not in test_personas() for p in personas):
        sys.exit(f"The Stage 1 run uses the test personas only ({', '.join(test_personas())}).")
conditions = [(arm, pol) for arm in args.arms for pol in POLICIES[arm] if arm != "note" or args.policies is None or pol in args.policies]
config = {"stage": "1", "arms": {a: ARMS[a] for a in args.arms}, "select_prompt": SELECT_PROMPT, "rewrite_prompt": REWRITE_PROMPT,
          "recall_k": RECALL_K, "recall_threshold": RECALL_THRESHOLD, "agent": endpoint("agent").model,
          "sessions": args.pilot or "all", "pilot": bool(args.pilot)}
if args.seed:
    config["seed"] = args.seed  # only when set, so the main run's config id is unchanged
root = ROOT / "results" / "stage1" / config_id(config)
root.mkdir(parents=True, exist_ok=True)
(root / "config.json").write_text(json.dumps(config, indent=1, sort_keys=True))
log_path = ROOT / "results" / "stage1" / "progress.log"


def progress(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


class Seeded:
    """The agent client with a request seed on every call (a different cache key, so every call is made afresh)."""

    def __init__(self, inner, seed):
        self.inner, self.seed = inner, seed

    def chat(self, messages, **kw):
        kw.setdefault("seed", self.seed)
        return self.inner.chat(messages, **kw)


agent = model_client("agent") if not args.seed else Seeded(model_client("agent"), args.seed)
embedder = Embedder()
progress(f"Stage 1 config {root.name}: {len(personas)} personas, conditions {conditions}")
summaries = []
for persona in personas:
    sessions = load_sessions(persona)
    if args.pilot:
        sessions = sessions[:args.pilot]
    for arm, pol in conditions:
        unit = root / persona / arm / pol
        done = finished(unit)
        if done:
            progress(f"{persona} {arm}/{pol}: already finished ({done.parent.name}), skipped")
            summaries.append(json.loads(done.read_text()))
            continue
        out = next_attempt(unit)
        progress(f"{persona} {arm}/{pol}: {len(sessions)} sessions -> {out.relative_to(ROOT)}")
        try:
            summaries.append(policy_run(persona, sessions, arm, pol, agent, embedder, out, tag="stage1-pilot" if args.pilot else "stage1" if not args.seed else f"stage1-seed{args.seed}",
                                        progress=progress, guard=lambda: wait_for_memory(say=progress)))
        except BudgetExceeded as e:
            progress(f"STOPPED: {e}. {persona} {arm}/{pol} is not finished; after raising it, run the same command again "
                     "(finished conditions are skipped, and calls already made come from the cache).")
            sys.exit(3)

cols = ["sessions", "turns_with_recall", "found", "selected", "rewrites", "unchanged", "written", "failures", "ingest_failures",
        "live_memories_at_end", "memories_ever", "seconds"]
lines = [f"# Stage 1 runs (config {root.name})" + (" (PILOT)" if args.pilot else ""), "", f"Config: `{json.dumps(config, sort_keys=True)}`", "",
         "| Persona | Arm | Policy | " + " | ".join(c.replace("_", " ") for c in cols) + " |", "|---|---|---|" + "---|" * len(cols)]
for s in summaries:
    lines.append(f"| {s['persona']} | {s['arm']} | {s['policy']} | " + " | ".join(str(s.get(c, 0)) for c in cols) + " |")
(root / "report.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
