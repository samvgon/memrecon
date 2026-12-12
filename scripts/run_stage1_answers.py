"""Answer Memora's questions from the end-of-history memory of each Stage 1 condition, and judge them (D64 (9)).

For each test persona and condition (note/discard, note/replace, note/keep, log/none), loads the last snapshot
of the full Stage 1 run, answers the persona's 15 questions with `answer_v1` from the top ANSWER_K = 50 retrieved
memories (D60, as Stage 0), then has the judge answer every yes/no sub-question with `judge_v1` (D61). FAMA is
computed from these files, with no model calls, by scripts/explore/E54_stage1_fama.py.

Usage (on the EVO-X2, agent, judge and embedding servers up; inside tmux; roughly 1-2 hours):
  uv run python scripts/run_stage1_answers.py
  uv run python scripts/run_stage1_answers.py --pilot    # the finished pilot run on its development persona (D69)
The run answered is the one whose agent is the agent of the models file in use (MEMRECON_MODELS), so a run of
another agent model (D69) is never answered with, or mistaken for, the main run.
Results: results/stage1/<config>/answers/<persona>/<arm>_<policy>.jsonl, one line per question (question,
sub-questions, memories shown, answer, the judge's verdict per sub-question), written atomically when the unit
finishes; a finished unit is skipped, and calls are cached, so an interrupted run resumes cheaply.
"""
import argparse
import json
import os
import sys
import time

from memrecon.answer import ANSWER_K, ANSWER_PROMPT, Answerer, questions
from memrecon.embed import Embedder
from memrecon.judge import JUDGE_PROMPT, Judge
from memrecon.llm import client as model_client, endpoint
from memrecon.memora import ROOT, WEEKLY, dev_personas, test_personas
from memrecon.memory import MemoryStore
from memrecon.monitor import wait_for_memory
from memrecon.recall import REWRITE_PROMPT, SELECT_PROMPT
from memrecon.retrieval import Retriever

STAGE1 = ROOT / "results" / "stage1"
CONDITIONS = [("note", "discard"), ("note", "replace"), ("note", "keep"), ("log", "none")]
LOG = STAGE1 / "answers_progress.log"


def say(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


ap = argparse.ArgumentParser()
ap.add_argument("--pilot", action="store_true", help="answer the finished pilot run (development personas only, D69)")
args = ap.parse_args()
AGENT_MODEL = endpoint("agent").model


def stage1_config():
    """The finished run of this agent model with the current prompts: the full run, or with --pilot the pilot run."""
    found = []
    for p in sorted(STAGE1.iterdir()):
        f = p / "config.json"
        if p.is_dir() and f.exists():
            c = json.loads(f.read_text())
            full = not c.get("pilot") and c.get("sessions") == "all"
            if bool(c.get("pilot")) == args.pilot and (args.pilot or full) and not c.get("seed") and c.get("agent") == AGENT_MODEL \
                    and c.get("rewrite_prompt") == REWRITE_PROMPT and c.get("select_prompt") == SELECT_PROMPT and (p / "report.md").exists():
                found.append(p)
    if len(found) != 1:
        sys.exit(f"Expected one finished {'pilot' if args.pilot else 'full'} Stage 1 run of {AGENT_MODEL} with the current prompts, "
                 f"found {len(found)}: {[p.name for p in found]}")
    return found[0]


def last_snapshot(run):
    snaps = [s for s in sorted((run / "snapshots").glob("session_*.json")) if not s.name.endswith(".summary.json")]
    return snaps[-1]


cfg = stage1_config()
say(f"Stage 1 run {cfg.name}; answer prompt {ANSWER_PROMPT}, top {ANSWER_K} memories; judge prompt {JUDGE_PROMPT}")
agent, embedder = model_client("agent"), Embedder()
judge = Judge(model_client("judge"), tag="stage1-pilot-judge" if args.pilot else "stage1-judge")
personas = [p for p in dev_personas() if (cfg / p).is_dir()] if args.pilot else test_personas()
for persona in personas:
    qs = questions(json.loads((WEEKLY / persona / f"evaluation_questions_{persona}.json").read_text()))
    for arm, pol in CONDITIONS:
        out = cfg / "answers" / persona / f"{arm}_{pol}.jsonl"
        if out.exists():
            rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines() if x.strip()]
            if rows and all(r["answer"] is not None and None not in r["verdicts"] for r in rows):
                say(f"{persona} {arm}/{pol}: already answered, skipped")
                continue
            n = 1  # incomplete: keep it as an attempt (D30) and answer again
            while (old := out.with_name(f"{out.stem}.attempt{n}.jsonl")).exists():
                n += 1
            os.replace(out, old)
            say(f"{persona} {arm}/{pol}: earlier file had unanswered or unjudged items, kept as {old.name}; answering again")
        runs = sorted((r for r in (cfg / persona / arm / pol).glob("run_*") if (r / "summary.json").exists()), key=lambda r: int(r.name[4:]))
        snap = last_snapshot(runs[-1])
        store = MemoryStore.load(snap)
        answerer = Answerer(agent, store, Retriever(embedder), persona=persona, tag="stage1-pilot-answers" if args.pilot else "stage1-answers")
        t0 = time.monotonic()
        lines = []
        for n, q in enumerate(qs, start=1):
            wait_for_memory(say=say)
            a = answerer.answer(q, n)
            verdicts = [judge.judge(a.text, s["text"], {"persona": persona, "arm": arm, "policy": pol, "sub_id": s["id"]})
                        if a.text is not None else {"answer": None, "error": "no answer"} for s in q["sub_questions"]]
            lines.append(json.dumps({**q, "persona": persona, "arm": arm, "policy": pol, "run": runs[-1].name, "snapshot": snap.name,
                                     "active": len(store.active()), "shown": a.shown, "scores": a.scores,
                                     "shown_text": [store.get(m).text for m in a.shown], "shown_dates": [store.get(m).date for m in a.shown],
                                     "answer": a.text, "error": a.error, "attempts": a.attempts,
                                     "verdicts": [v.get("answer") for v in verdicts], "verdict_reasons": [v.get("reason", "") for v in verdicts],
                                     "verdict_errors": [v.get("error", "") for v in verdicts]}, ensure_ascii=False))
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(f".tmp{os.getpid()}")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, out)
        rows = [json.loads(x) for x in lines]
        say(f"{persona} {arm}/{pol}: {len(qs)} questions, {sum(r['answer'] is None for r in rows)} unanswered, "
            f"{sum(v is None for r in rows for v in r['verdicts'])} sub-questions unjudged, {time.monotonic() - t0:.0f} s")
say("done")
