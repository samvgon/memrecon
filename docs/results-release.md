# memrecon: the final report's saved results

The saved outputs behind *Keep, Discard, or Verify: Write Policies for Recall-Time Memory Rewrites in LLM Agents* (Sam Goncalves, CS329Z, Stanford, Autumn 2026), released with the `final-report` tag of <https://github.com/samvgon/memrecon>. With them, every reported number can be recomputed in under a minute, with no model calls (README, "Reproducing Stage 1" and "Reproducing Stage 0").

## What is included

| Path | What it is | Used by |
|---|---|---|
| `results/stage1/c75993a3ed/` | Stage 1's main run on the 7 test personas: for each persona and condition (note arm under discard, replace and keep; the log arm), the memory store after every session, the event file of every memory operation, each session's record, and the answers to Memora's questions with the judge's verdicts (including the full-history baseline) | E53, E54, E55, E58, E59 |
| `results/stage1/042e22997d/` | The same run repeated with every agent call made afresh (request seed 1) | E56, E57 |
| `results/stage0/control/a0018ce663/` | Stage 0's control run on the 3 development personas (ingestion alone against recall with discard) | E38, E43 |
| `results/probes/` | The answer keys: details extracted by the judge model from the users' lines, for the development and test personas | E43, E53 and the scripts that read it |
| `results/RESULTS-README.md` | This file | |
| `results/MEMORA-LICENSE` | Memora's license (Apache 2.0) | |

Not included: the raw model calls and the call cache, which the analysis does not need.

## How to use it

From the root of a clone of the `final-report` tag, after `uv sync` and `scripts/download_data.sh`:

```bash
tar -xzf memrecon-results-final-report.tar.gz
scripts/reproduce_stage1.sh --analysis-only --with-repeat
scripts/reproduce_stage0.sh --analysis-only
git diff --stat notes/evidence/
```

The evidence files are rewritten from these results; `git diff` shows where they differ from the committed ones (only header lines recording the date and commit, and, for E43, its skipped section 3).

## Where the data comes from (notice)

These files are derived from the [Memora](https://github.com/geniesinc/Memora) benchmark (Uddin et al., 2026, "From Recall to Forgetting: Benchmarking Long-Term Memory for Personalized Agents"), weekly split, commit `a6493188`, which is licensed under the Apache License 2.0; a copy is included as `results/MEMORA-LICENSE`. They are modified: the memories were written by the agent model (Qwen3.6-35B-A3B) from Memora's simulated conversations under this project's ingestion, recall and write policies; the answer keys were extracted by the judge model (Gemma 4 26B-A4B) from the users' lines; the answers to Memora's questions were written by the agent and judged by the judge. The personas are simulated; no real person's data is included.
