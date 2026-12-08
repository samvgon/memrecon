"""Tests for the Stage 1 runner (D63): each write policy leaves the trace it should; the log arm runs no recall."""
import json

import pytest

from memrecon.memory import MemoryStore
from memrecon.stage0 import finished, next_attempt
from memrecon.stage1 import policy_run

from test_recall import ToyEmbedder
from test_stage0 import FakeAgent, Reply, sessions


class FakeAgentWithLog(FakeAgent):
    """FakeAgent, plus the log arm's step: keep every user line whole."""

    def chat(self, messages, meta=None, **kw):
        if (meta or {}).get("step") == "ingest":
            keep = [{"line": int(x.split(".")[0]), "words": x.split("User: ", 1)[1]}
                    for x in messages[1]["content"].splitlines() if ". User: " in x]
            return Reply("<log>" + json.dumps({"keep": keep}) + "</log>")
        return super().chat(messages, meta, **kw)


def run(tmp_path, arm, pol):
    out = next_attempt(tmp_path / "p" / arm / pol)
    return out, policy_run("p", sessions(), arm, pol, FakeAgentWithLog(), ToyEmbedder(), out)


def final_store(out):
    return MemoryStore.load(out / "snapshots" / "session_003.json")


def test_discard_writes_nothing_back(tmp_path):
    out, s = run(tmp_path, "note", "discard")
    assert s["rewrites"] >= 2 and s["written"] == 0
    assert all(m.depth == 1 for m in final_store(out).memories.values())
    assert finished(tmp_path / "p" / "note" / "discard") == out / "summary.json"
    sess = json.loads((out / "sessions" / "session_002.json").read_text())
    assert sess["turns"] and sess["turns"][0]["rewrites"]


def test_replace_deepens_in_place_and_keep_adds(tmp_path):
    out_r, s_r = run(tmp_path, "note", "replace")
    out_k, s_k = run(tmp_path, "note", "keep")
    assert s_r["written"] >= 2 and s_k["written"] >= 2
    rep = final_store(out_r)
    assert max(m.depth for m in rep.memories.values()) >= 2 and len(rep.memories) == s_r["memories_ever"]
    keep = final_store(out_k)
    assert len(keep.memories) > len(final_store(run(tmp_path, "note", "discard")[0]).memories)
    assert any(m.parents and m.written_from == "memory" for m in keep.memories.values())


def test_log_arm_runs_no_recall_and_rejects_policies(tmp_path):
    out, s = run(tmp_path, "log", "none")
    assert s.get("found", 0) == 0 and s["sessions"] == 3
    with pytest.raises(ValueError):
        policy_run("p", sessions(), "log", "keep", FakeAgent(), ToyEmbedder(), tmp_path / "x")
