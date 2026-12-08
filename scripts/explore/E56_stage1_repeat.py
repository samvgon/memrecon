"""E56: does Stage 1's result hold up in the fresh-call repeat run (seed 1)?

Question: rerun with every agent call made afresh (`run_stage1.py --seed 1`: request seed 1 at temperature 0, so no
call comes from the cache and differences come from the server's nondeterminism, E37; D64 (1)), are E53's findings
the same: replace below discard, keep and discard alike, log above?
Method: E53's analysis, unchanged, on the seed 1 run instead of the main run (MEMRECON_STAGE1_SEED=1). Reported as
a repeat, not pooled with the main run: the main run is the pre-registered result (D64).
Limits: run after the agent server failure of Dec 8; the seed 1 run was redone from scratch on the restarted server
(notes/2026-12-08-agent-server-degenerate.md).
"""
import os
import runpy
from pathlib import Path

os.environ["MEMRECON_STAGE1_SEED"] = "1"
runpy.run_path(str(Path(__file__).with_name("E53_stage1_fidelity.py")), run_name="__main__")
