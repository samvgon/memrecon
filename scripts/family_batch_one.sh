#!/usr/bin/env bash
# One model of the second-family batch (D72). Run by scripts/family_batch.sh inside its own tmux session.
#
#   scripts/family_batch_one.sh <slug> new      # pilot on the development persona, D69's gate (cap $65, D72), then
#                                               # the full test run and its answers; stops if the gate fails
#   scripts/family_batch_one.sh <slug> repeat   # fresh-call repeat of the full test run (--seed 1), fidelity only (as E56)
#
# <slug> names config/models.<slug>.env. Paid calls are allowed for this process only, with a cap on total
# recorded spend (MEMRECON_BUDGET_USD, default 140). Output also goes to results/batch/<slug>-<mode>.log.
set -uo pipefail
slug=$1; mode=$2
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
cfg="config/models.$slug.env"
[ -f "$cfg" ] || { echo "no $cfg"; exit 1; }
model=$(sed -n 's/^AGENT_NAME=//p' "$cfg")
export MEMRECON_MODELS="$cfg" MEMRECON_ALLOW_PAID=1 MEMRECON_BUDGET_USD="${MEMRECON_BUDGET_USD:-140}"
mkdir -p results/batch
log="results/batch/$slug-$mode.log"
say() { echo "$(date '+%F %T') [$slug $mode] $*" | tee -a "$log"; }
step() { say "start: $*"; "$@" 2>&1 | tee -a "$log"; local s=${PIPESTATUS[0]}; say "end ($s): $*"; return $s; }

say "model $model, cap on total spend \$$MEMRECON_BUDGET_USD"
case $mode in
  new)
    step uv run python scripts/run_stage1.py --pilot 1000 --personas financial_analyst || { say "STOPPED: pilot run failed"; exit 1; }
    step uv run python scripts/run_stage1_answers.py --pilot || { say "STOPPED: pilot answers failed"; exit 1; }
    if step uv run python scripts/pilot_models.py --model "$model" --cap 65; then
      say "gate PASSED: full test run"
      step uv run python scripts/run_stage1.py || { say "STOPPED: full run failed"; exit 1; }
      step uv run python scripts/run_stage1_answers.py || { say "STOPPED: answers failed"; exit 1; }
      say "DONE"
    else
      say "gate FAILED: no full run (D69/D72)"
    fi ;;
  repeat)
    step uv run python scripts/run_stage1.py --seed 1 || { say "STOPPED: repeat run failed"; exit 1; }
    say "DONE" ;;
  *) echo "mode must be new or repeat"; exit 1 ;;
esac
