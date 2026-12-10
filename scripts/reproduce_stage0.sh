#!/usr/bin/env bash
# Reproduce Stage 0, the measurement checks on the development personas, in order (README, "Reproducing Stage 0").
#
#   scripts/reproduce_stage0.sh                   # everything: model runs, then the checks
#   scripts/reproduce_stage0.sh --analysis-only   # only the steps without model calls: the code-grader checks
#                                                 # (E40, E42) and the reported numbers (E43, without its fresh re-ingestion),
#                                                 # from the Stage 0 control run already in results/
#
# Needs the agent, judge and embedding servers up (README, Setup), except with --analysis-only.
# Run it inside tmux. The runners skip finished work and answer repeated calls from the cache, so after an
# interruption, run the same command again and it picks up where it stopped.
#
# Each check is written to its file in notes/evidence/ (E30-E34, E38-E40, E42, E43), replacing the committed one,
# so afterwards
#   git diff notes/evidence/
# shows where your run differs from the report's. Lines recording the date, commit or seconds taken always differ.
# With --analysis-only, E43's section 3 (determinism) says "skipped", so it differs there by design.
# Everything printed is also appended to results/reproduce_stage0.log.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

usage() { awk 'NR > 1 && !/^#/ { exit } NR > 1 { sub(/^# ?/, ""); print }' "$0"; exit "${1:-0}"; }

analysis_only=0
for arg in "$@"; do
  case "$arg" in
    --analysis-only) analysis_only=1 ;;
    -h | --help) usage 0 ;;
    *) echo "unknown option: $arg" >&2; usage 2 ;;
  esac
done

mkdir -p results
LOG=results/reproduce_stage0.log
CONTROL_CONFIG=a0018ce663   # the frozen Stage 0 configuration (README, "What's frozen"; D19, D26)

step() {  # step <description> <command...>: log a header, run the command, stop the script if it fails
  local what="$1"; shift
  printf '\n%s == %s\n   %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$what" "$*" | tee -a "$LOG"
  "$@" 2>&1 | tee -a "$LOG"
}

evidence() {  # evidence <file> <description> <command...>: as step, and the command's output becomes notes/evidence/<file>
  local out="notes/evidence/$1"; shift
  local what="$1"; shift
  printf '\n%s == %s\n   %s > %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$what" "$*" "$out" | tee -a "$LOG"
  "$@" 2>&1 | tee "$out.tmp" | tee -a "$LOG"
  mv "$out.tmp" "$out"
}

if [ "$analysis_only" -eq 0 ]; then
  step "check that the agent and judge answer" uv run python scripts/check_models.py
  step "1a. E30: the answer key's extractor on the development personas (judge)" uv run python scripts/explore/run.py E30
  step "1b. E31: the answer key's split pass (judge)" uv run python scripts/explore/run.py E31
  step "2a. E32: the ingestion comparison that froze the note arm's ingestion (D52)" uv run python scripts/explore/run.py E32
  step "2b. E33: where ingestion loses details" uv run python scripts/explore/run.py E33
  step "2c. E34: the candidate threshold for ingestion" uv run python scripts/explore/run.py E34
  step "3. control: recall + discard leaves memory identical to ingestion alone (agent, embed; ~30 min fresh)" uv run python scripts/run_stage0_control.py
  step "   E38 is the control run's report" cp "results/stage0/control/$CONTROL_CONFIG/report.md" notes/evidence/E38.txt
  step "4a. answers to Memora's questions from the control run's memory (agent, embed)" uv run python scripts/run_stage0_answers.py
  evidence E39.txt "4b. E39: the judge against the hand labels, check set (judge)" uv run python scripts/run_stage0_judge_check.py --set check
fi

evidence E40.txt "5a. E40: the code grader against the hand labels (no model calls)" uv run python scripts/run_stage0_grader_check.py
evidence E42.txt "5b. E42: the code grader on held-out items after D62's fixes (no model calls)" \
  uv run python scripts/run_stage0_grader_check.py --sample 2026-11-08-grader-sample-v3.jsonl --labels 2026-11-08-grader-labels-v3-resolved.jsonl
if [ "$analysis_only" -eq 1 ]; then
  step "6. E43: Stage 0's reported numbers, without the fresh re-ingestion (no model calls)" env MEMRECON_E43_FRESH=0 uv run python scripts/explore/run.py E43
else
  step "6. E43: Stage 0's reported numbers, with the fresh re-ingestion (agent, embed)" uv run python scripts/explore/run.py E43
fi

printf '\nDone. To compare with the report'"'"'s numbers:  git diff notes/evidence/\n' | tee -a "$LOG"
