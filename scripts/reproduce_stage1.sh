#!/usr/bin/env bash
# Reproduce the final report's Stage 1 results, in order (README, "Reproducing Stage 1").
#
#   scripts/reproduce_stage1.sh                   # everything: model runs, then the numbers (~8-9 h on the EVO-X2)
#   scripts/reproduce_stage1.sh --with-repeat     # also the fresh-call repeat run (seed 1, ~3.3 h) and E56, E57
#   scripts/reproduce_stage1.sh --analysis-only   # only the numbers, from results already in results/ (under a minute, no model calls)
#
# Needs the agent, judge and embedding servers up (README, Setup), except with --analysis-only.
# With the hosted models (Setup, option B) the model runs make many paid calls: set MEMRECON_BUDGET_USD to
# what you are willing to spend. Run it inside tmux. Every runner skips finished units and answers repeated
# calls from the cache, so after an interruption, run the same command again and it picks up where it stopped.
#
# The numbers are written to notes/evidence/E53.txt etc., replacing the committed ones, so afterwards
#   git diff notes/evidence/
# shows where your run differs from the report's (the header lines, date and commit, always differ).
# Everything printed is also appended to results/reproduce_stage1.log.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

usage() { awk 'NR > 1 && !/^#/ { exit } NR > 1 { sub(/^# ?/, ""); print }' "$0"; exit "${1:-0}"; }

analysis_only=0
repeat=0
for arg in "$@"; do
  case "$arg" in
    --analysis-only) analysis_only=1 ;;
    --with-repeat) repeat=1 ;;
    -h | --help) usage 0 ;;
    *) echo "unknown option: $arg" >&2; usage 2 ;;
  esac
done

mkdir -p results
LOG=results/reproduce_stage1.log

step() {  # step <description> <command...>: log a header, run the command, stop the script if it fails
  local what="$1"; shift
  printf '\n%s == %s\n   %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$what" "$*" | tee -a "$LOG"
  "$@" 2>&1 | tee -a "$LOG"
}

if [ "$analysis_only" -eq 0 ]; then
  step "check that the agent and judge answer" uv run python scripts/check_models.py
  step "1. answer key for the test personas (judge; ~1.5 h)" uv run python scripts/build_answer_key.py
  step "2. main run: 7 test personas, note arm (discard, replace, keep) + log arm (agent, embed; ~4.3 h)" uv run python scripts/run_stage1.py
  step "3. answers to Memora's questions from each condition's memory, judged (agent, judge, embed; ~1-2 h)" uv run python scripts/run_stage1_answers.py
  step "4. full-history baseline (agent, judge; ~1 h)" uv run python scripts/run_stage1_full_history.py
  if [ "$repeat" -eq 1 ]; then
    step "repeat run with fresh calls, request seed 1 (agent, embed; ~3.3 h)" uv run python scripts/run_stage1.py --seed 1
  fi
fi

step "5a. E53: fidelity, paired against discard, by kind and depth" uv run python scripts/explore/run.py E53
step "5b. E54: FAMA on Memora's questions, and cost" uv run python scripts/explore/run.py E54
step "5c. E59: sign tests per depth group (exploratory)" uv run python scripts/explore/run.py E59
step "5d. E58: what keep's extra storage holds (exploratory)" uv run python scripts/explore/run.py E58
step "5e. E55: the error-analysis sample" uv run python scripts/explore/run.py E55
if [ "$repeat" -eq 1 ]; then
  step "5f. E56: E53's analysis on the repeat run" uv run python scripts/explore/run.py E56
  step "5g. E57: where the repeat run differs from the main run" uv run python scripts/explore/run.py E57
fi

printf '\nDone. To compare with the report'"'"'s numbers:  git diff notes/evidence/\n' | tee -a "$LOG"
