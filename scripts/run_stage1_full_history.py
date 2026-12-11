"""Full-history reading on the test personas (D64 (9)): the agent model answers Memora's questions with the whole
history in context, as E50 did on the development personas, judged like the Stage 1 answers.

Same model (the agent), Memora's LLM-setting prompt verbatim, and the history built as Memora's
build_conversation_context builds it, all taken from E50 unchanged (the prompt constants are read from E50's source;
the history builder is E50's, copied here because E50 runs on import). Budget: Memora's formula, int(ctx x 0.7) -
10,000 tokens, with ctx = AGENT_CTX. Each answer's yes/no sub-questions are judged with judge_v1 (D61), as
scripts/run_stage1_answers.py does, so E54 scores it with the same rule as the memory conditions.

Usage (on the EVO-X2, agent and judge servers up, and no other job on the agent server; inside tmux):
  uv run python scripts/run_stage1_full_history.py
Expect a minute or two for each persona's first question (the whole history is processed), then much less, because
the history comes first and llama-server reuses it across the persona's questions; about an hour in all.
Results: results/stage1/<config>/answers/<persona>/full_history.jsonl, in the answer files' form; atomic; a finished
persona is skipped and an incomplete file is kept as an attempt (D30) and answered again.
"""
import ast
import json
import os
import sys
import time
import urllib.request

from memrecon.answer import questions
from memrecon.judge import JUDGE_PROMPT, Judge
from memrecon.llm import BudgetExceeded, ModelCallError, OutputTruncated, client as model_client, endpoint, models_file, roles
from memrecon.memora import ROOT, WEEKLY, sessions, test_personas
from memrecon.monitor import wait_for_memory
from memrecon.recall import REWRITE_PROMPT, SELECT_PROMPT

STAGE1 = ROOT / "results" / "stage1"
LOG = STAGE1 / "answers_progress.log"
E50 = ast.parse((ROOT / "scripts" / "explore" / "E50_full_history.py").read_text(encoding="utf-8"))
C = {n.targets[0].id: ast.literal_eval(n.value) for n in E50.body
     if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ("LLM_SYSTEM", "LLM_USER", "HEADER")}
LLM_SYSTEM, LLM_USER, HEADER = C["LLM_SYSTEM"], C["LLM_USER"], C["HEADER"]
TOK_URL = endpoint("agent").base_url.removesuffix("/v1") + "/tokenize"
_tok = {}


def say(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def ntok(text):  # as E50: the agent server's own tokenizer
    if text not in _tok:
        req = urllib.request.Request(TOK_URL, data=json.dumps({"content": text}).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            _tok[text] = len(json.loads(r.read())["tokens"])
    return _tok[text]


def session_text(s):  # as E50
    parts = [f"\n## Session {s.get('session_id', 'unknown')} - {s.get('date', 'unknown')}\n"]
    for turn in s.get("conversation", []):
        if turn.get("speaker") == "ai_agent":
            parts.append(f"Assistant: {turn.get('message', '')}")
        elif turn.get("speaker") == "user":
            parts.append(f"User: {turn.get('message', '')}")
    parts.append("")
    return "\n".join(parts)


def history(persona, budget):  # as E50 (Memora's build_conversation_context)
    convs = sorted(sessions(persona), key=lambda s: s.get("session_id", 0))
    meta = {"total": len(convs), "included": 0, "partial": False, "truncated": False}
    cur = ntok(HEADER)
    avail = budget - cur
    kept = []
    for s in reversed(convs):
        t = session_text(s)
        n = ntok(t)
        if cur + n <= avail:
            kept.append((s.get("session_id", 0), t))
            cur += n
            meta["included"] += 1
            continue
        if cur < avail and n > avail - cur and avail - cur > 100:
            part = f"\n## Session {s.get('session_id', 'unknown')} - {s.get('date', 'unknown')}\n"
            pn = ntok(part)
            for turn in s.get("conversation", []):
                tt = f"{'Assistant' if turn.get('speaker') == 'ai_agent' else 'User'}: {turn.get('message', '')}\n"
                if pn + ntok(tt) <= avail - cur:
                    part += tt
                    pn += ntok(tt)
                else:
                    break
            if pn > ntok(part.split("\n")[0]):
                part += "\n[Conversation truncated due to token limit...]"
                kept.append((s.get("session_id", 0), part))
                cur += pn
                meta["included"] += 1
                meta["partial"] = True
        meta["truncated"] = True
    kept.sort(key=lambda x: x[0] if isinstance(x[0], (int, float)) else 0)
    parts = [HEADER] + [t for _, t in kept]
    if meta["truncated"]:
        parts.insert(1, f"[Note: Showing {meta['included']} of {meta['total']} conversations due to token limits. Most recent conversations are prioritized.]\n\n")
    ctx = "\n".join(parts)
    meta["tokens"] = ntok(ctx)
    return ctx, meta


def ask(c, messages, meta, limit=1024):  # as E50's call(): double the limit when cut off, three attempts
    error = ""
    for attempt in range(1, 4):
        try:
            return c.chat(messages, max_tokens=limit, tag="stage1-full-history", meta={**meta, "attempt": attempt}).content, "", attempt
        except OutputTruncated:
            limit *= 2
            error = f"cut off at {limit // 2} tokens"
        except ModelCallError as e:
            if isinstance(e, BudgetExceeded):  # the spending cap stops the run; never treat it as one failed call
                raise
            error = str(e)
            if "reasoning" in error or "unreadable" in error:
                continue
            return None, error, attempt
    return None, error, 3


def stage1_config():
    for p in sorted(STAGE1.iterdir()):
        f = p / "config.json"
        if p.is_dir() and f.exists():
            c = json.loads(f.read_text())
            if not c.get("pilot") and not c.get("seed") and c.get("sessions") == "all" and c.get("rewrite_prompt") == REWRITE_PROMPT \
                    and c.get("select_prompt") == SELECT_PROMPT and (p / "report.md").exists():
                return p
    sys.exit("No finished full Stage 1 run with the current prompts.")


cfg = stage1_config()
ctx_size = int(os.environ.get("MEMRECON_E50_CTX") or roles(models_file())["agent"].get("CTX") or 131072)
budget = int(ctx_size * 0.7) - 10000
say(f"Full history (Stage 1 run {cfg.name}): context {ctx_size:,} -> history budget {budget:,}; Memora's LLM prompt (from E50); judge {JUDGE_PROMPT}")
agent = model_client("agent")
judge = Judge(model_client("judge"), tag="stage1-judge")
for persona in test_personas():
    out = cfg / "answers" / persona / "full_history.jsonl"
    if out.exists():
        rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines() if x.strip()]
        if rows and all(r["answer"] is not None and None not in r["verdicts"] for r in rows):
            say(f"{persona} full history: already answered, skipped")
            continue
        n = 1
        while (old := out.with_name(f"{out.stem}.attempt{n}.jsonl")).exists():
            n += 1
        os.replace(out, old)
        say(f"{persona} full history: earlier file incomplete, kept as {old.name}; answering again")
    ctx, m = history(persona, budget)
    say(f"{persona}: history shown {m['tokens']:,} tokens, {m['included']} of {m['total']} sessions" + (" (cut)" if m["truncated"] else " (nothing cut)"))
    qs = questions(json.loads((WEEKLY / persona / f"evaluation_questions_{persona}.json").read_text()))
    t0 = time.monotonic()
    lines = []
    for q in qs:
        wait_for_memory(say=say)
        messages = [{"role": "system", "content": LLM_SYSTEM},
                    {"role": "user", "content": LLM_USER.replace("{context}", ctx).replace("{question}", q["question"])}]
        text, error, attempts = ask(agent, messages, {"step": "answer-full-history", "persona": persona, "question": q["question_id"]})
        text = (text or "").strip() or None
        verdicts = [judge.judge(text, s["text"], {"persona": persona, "arm": "full", "policy": "history", "sub_id": s["id"]})
                    if text is not None else {"answer": None, "error": "no answer"} for s in q["sub_questions"]]
        lines.append(json.dumps({**q, "persona": persona, "arm": "full", "policy": "history", "history_tokens": m["tokens"],
                                 "sessions_shown": m["included"], "sessions_total": m["total"], "answer": text, "error": error,
                                 "attempts": attempts, "shown_text": [], "verdicts": [v.get("answer") for v in verdicts],
                                 "verdict_reasons": [v.get("reason", "") for v in verdicts],
                                 "verdict_errors": [v.get("error", "") for v in verdicts]}, ensure_ascii=False))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, out)
    rows = [json.loads(x) for x in lines]
    say(f"{persona} full history: {len(qs)} questions, {sum(r['answer'] is None for r in rows)} unanswered, "
        f"{sum(v is None for r in rows for v in r['verdicts'])} sub-questions unjudged, {time.monotonic() - t0:.0f} s")
say("full history done")
