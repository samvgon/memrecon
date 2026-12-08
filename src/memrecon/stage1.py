"""Stage 1 (Q1): does keeping the agent's unchecked rewrite cause more drift than discarding it? (D63)

One store per persona x arm x write policy replays every session in order. During each session every
user turn goes through the recall path (retrieve, count, select, rewrite each chosen memory, then the write
policy: discard, replace or keep; recall.py), and once the session ends it is ingested, exactly as store B
of Stage 0's control check (stage0.py). The **note** arm runs the three write policies; the **log** arm
(the user's own words) runs no recall at all, since write policies never run on it, and is the append-only
reference. The model is never told which policy runs, so its calls are the same under every policy until
the stores differ, and the call cache answers those shared calls once.

Durability (CLAUDE.md, D30): each session's counts are written atomically to their own file and the store
is snapshotted after every session, inside a fresh `run_<n>/` folder per attempt. A finished attempt (its
`summary.json` exists) is not run again; an interrupted one is left as it is and the next attempt replays
from the start, where the calls already made come from the cache.
"""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

from memrecon.ingest import Ingestor
from memrecon.memory import EventLog, MemoryStore
from memrecon.monitor import save_summary
from memrecon.recall import Recaller, policy
from memrecon.retrieval import Retriever
from memrecon.stage0 import ARMS, INGEST_K, write_json

POLICIES = {"note": ("discard", "replace", "keep"), "log": ("none",)}


def policy_run(persona: str, sessions: list[dict], arm: str, policy_name: str, agent, embedder, out_dir: Path,
               tag: str = "stage1", progress=None, guard=None) -> dict:
    """Replay `sessions` into one store under one write policy; returns the run's summary.
    `out_dir` is one attempt's folder (stage0.next_attempt)."""
    if policy_name not in POLICIES[arm]:
        raise ValueError(f"policy {policy_name!r} does not run on the {arm} arm (runs: {POLICIES[arm]})")
    spec = ARMS[arm]
    out_dir = Path(out_dir)
    store = MemoryStore(persona, mode=spec["mode"], events=EventLog(out_dir / "events.jsonl"))
    kwargs = {k: v for k, v in spec.items() if k not in ("mode", "method")}
    ingestor = Ingestor(agent, store, Retriever(embedder, k=INGEST_K), persona=persona, tag=tag, **kwargs)
    recaller = None if policy_name == "none" else Recaller(agent, store, Retriever(embedder), policy(policy_name),
                                                           persona=persona, tag=tag)
    totals = Counter()
    choices = Counter()
    for s in sessions:
        if guard:
            guard()  # the memory guard before each unit of work (D31)
        t0 = time.monotonic()
        sid = s["session_id"]
        turns = []
        if recaller is not None:
            rec = recaller.recall_session(s)
            turns = rec.turns
            totals.update(found=rec.found, selected=rec.selected, failures=rec.failures,
                          rewrites=sum(len(t.rewrites) for t in rec.turns),
                          unchanged=sum(len(t.unchanged) for t in rec.turns),
                          written=sum(len(t.written) for t in rec.turns), turns_with_recall=len(rec.turns))
        if store.active():
            ingestor.retriever.sync(store)
        out = getattr(ingestor, spec["method"])(s)
        totals.update(sessions=1, ingest_failures=int(not out.ok))
        snap = out_dir / "snapshots" / f"session_{sid:03d}.json"
        store.save(snap)
        save_summary(store, snap)  # for the monitor (D31)
        seconds = round(time.monotonic() - t0, 2)
        totals.update(seconds=seconds)
        write_json(out_dir / "sessions" / f"session_{sid:03d}.json", {
            "session": sid, "ingest_ok": out.ok, "live_memories": len(store.active()), "seconds": seconds,
            "turns": [{"turn": t.turn, "found": t.found, "shown": t.shown, "scores": [round(x, 4) for x in t.scores],
                       "selected": t.selected, "rewrites": t.rewrites, "unchanged": t.unchanged, "written": t.written,
                       "select_ok": t.select_ok, "rewrite_failed": t.rewrite_failed, "errors": t.errors} for t in turns]})
        if progress:
            progress(f"{persona} {arm}/{policy_name} session {sid}: live={len(store.active())} "
                     f"selected={sum(len(t.selected) for t in turns)} written={sum(len(t.written) for t in turns)} "
                     f"ingest_ok={out.ok} ({seconds:.1f} s)")
    summary = {"persona": persona, "arm": arm, "policy": policy_name, **{k: round(v, 1) if k == "seconds" else v for k, v in totals.items()},
               "live_memories_at_end": len(store.active()), "memories_ever": len(store)}
    write_json(out_dir / "summary.json", summary)
    return summary
