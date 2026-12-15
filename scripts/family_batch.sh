#!/usr/bin/env bash
# Second-family batch (D72): starts one tmux session per model, each running scripts/family_batch_one.sh.
#
#   scripts/family_batch.sh                                   # the batch as decided in D72
#   scripts/family_batch.sh claude-sonnet-5.5 gpt-6.1-sol     # plus more new models (same gate, $65 cap each)
#
# Sessions are named fam-<slug> (dots become underscores). Watch with: tail -f results/batch/*.log
# or results/stage1/progress.log; tmux ls shows what is still running.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPEAT=(deepseek-v4-flash mistral-small-2603 claude-haiku-5.5)
NEW=(deepseek-v4-pro mistral-large-2512 gpt-6-luna "$@")
start() {
  local name="fam-${1//./_}-$2"
  if tmux has-session -t "$name" 2>/dev/null; then echo "$name already running; skipped"; return; fi
  tmux new -d -s "$name"
  tmux send-keys -t "$name" "cd $REPO && scripts/family_batch_one.sh $1 $2" Enter
  echo "started $name"
}
for s in "${REPEAT[@]}"; do start "$s" repeat; done
for s in "${NEW[@]}"; do start "$s" new; done
