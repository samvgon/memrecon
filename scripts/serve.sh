#!/usr/bin/env bash
# Start, stop or check the local model servers.
#
#   scripts/serve.sh agent        # start one role (agent, judge, embed, agent-small, ...)
#   scripts/serve.sh status       # which servers are up
#   scripts/serve.sh stop agent
#
# Which model serves each role is set in config/models.env (D18), or the file
# MEMRECON_MODELS names in .env, the same file the Python client reads. This script only starts local
# llama.cpp servers; hosted roles (config/models.openrouter.env, D22) need none. Each server runs in its own detached tmux
# session named after the role and appends its output to ~/logs/<role>.log.
# Models are loaded by path, so nothing is downloaded, and each gets a fixed
# --alias: the model name the client sends and every saved call records.
# --metrics turns on each server's /metrics page, which scripts/monitor.py reads (D31).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# The models file, as the Python client chooses it (src/memrecon/llm.py): MEMRECON_MODELS from the
# environment or .env, relative to the repo or absolute; otherwise config/models.env. With the hosted
# file, only the embed role is local, and status shows the others as hosted.
MODELS="${MEMRECON_MODELS:-}"
if [ -z "$MODELS" ] && [ -f "$REPO/.env" ]; then
  MODELS="$(sed -n 's/^[[:space:]]*MEMRECON_MODELS=[[:space:]]*//p' "$REPO/.env" | tail -n 1)"
fi
case "$MODELS" in
  "") CONFIG="$REPO/config/models.env" ;;
  /* | "~"*) CONFIG="${MODELS/#\~/$HOME}" ;;
  *) CONFIG="$REPO/$MODELS" ;;
esac
LLAMA_SERVER="${LLAMA_SERVER:-$HOME/llama.cpp/build/bin/llama-server}"
LOGS="$HOME/logs"
CHAT_FLAGS=(-np 1 -ngl 99 --jinja --no-mmproj --no-reasoning-preserve --metrics)

[ -f "$CONFIG" ] || { echo "missing $CONFIG" >&2; exit 1; }
# shellcheck source=/dev/null
source "$CONFIG"

roles() {  # role names from the config, e.g. AGENT_SMALL_NAME -> agent-small
  sed -n 's/^\([A-Z_]*\)_NAME=.*/\1/p' "$CONFIG" | tr 'A-Z_' 'a-z-'
}

setting() {  # setting <role> <FIELD>: the value of e.g. AGENT_SMALL_PORT
  local var
  var="$(printf '%s' "$1" | tr 'a-z-' 'A-Z_')_$2"
  printf '%s' "${!var:-}"
}

usage() {
  echo "usage: scripts/serve.sh <role>|status|stop <role>   (roles: $(roles | tr '\n' ' '))" >&2
  exit 2
}

case "${1:-}" in
  "" | -h | --help) usage ;;
  status)
    for r in $(roles); do
      prov="$(setting "$r" PROVIDER)"
      if [ -n "$prov" ] && [ "$prov" != llamacpp ]; then
        printf '%-12s hosted (%s), nothing to start\n' "$r" "$prov"
        continue
      fi
      p="$(setting "$r" PORT)"
      if tmux has-session -t "$r" 2>/dev/null; then s="tmux session running"; else s="no tmux session"; fi
      if curl -sf "http://localhost:$p/health" >/dev/null 2>&1; then h="healthy"; else h="not answering"; fi
      printf '%-12s port %s: %s, %s\n' "$r" "$p" "$s" "$h"
    done
    exit 0
    ;;
  stop)
    target="${2:-}"
    [ -n "$target" ] || usage
    tmux kill-session -t "$target" && echo "stopped $target"
    exit 0
    ;;
esac

role="$1"
roles | grep -qx "$role" || { echo "unknown role '$role'" >&2; usage; }
PROVIDER="$(setting "$role" PROVIDER)"
if [ -n "$PROVIDER" ] && [ "$PROVIDER" != llamacpp ]; then
  echo "role '$role' is hosted ($PROVIDER); there is no local server to start" >&2
  exit 1
fi
KIND="$(setting "$role" KIND)"
MODEL="$(setting "$role" FILE)"
ALIAS="$(setting "$role" NAME)"
PORT="$(setting "$role" PORT)"
CTX="$(setting "$role" CTX)"
for v in KIND MODEL ALIAS PORT CTX; do
  [ -n "${!v}" ] || { echo "$CONFIG is missing a setting for $role ($v)" >&2; exit 1; }
done
case "$KIND" in
  chat) FLAGS=(-c "$CTX" "${CHAT_FLAGS[@]}") ;;
  embed) FLAGS=(--embedding -c "$CTX" -b "$CTX" -ub "$CTX" -np 1 -ngl 99 --metrics) ;;  # embeddings need each input to fit in one batch
  *) echo "unknown KIND '$KIND' for $role (expected chat or embed)" >&2; exit 1 ;;
esac

[ -x "$LLAMA_SERVER" ] || { echo "llama-server not found at $LLAMA_SERVER" >&2; exit 1; }
[ -f "$MODEL" ] || { echo "model file not found: $MODEL" >&2; exit 1; }
wait_ready() {  # wait until the server answers /health (✔), or stops while loading, or 10 minutes pass
  printf 'loading'
  for _ in $(seq 1 300); do   # every 2 s, up to 10 minutes
    if curl -sf "http://localhost:$PORT/health" >/dev/null 2>&1; then
      printf '\n\033[1;32m✔ %s is ready (port %s)\033[0m\n' "$role" "$PORT"
      exit 0
    fi
    if ! tmux has-session -t "$role" 2>/dev/null; then
      printf '\n\033[1;31m✘ %s stopped while loading.\033[0m The end of its log (%s):\n' "$role" "$LOGS/$role.log"
      tail -n 20 "$LOGS/$role.log"
      exit 1
    fi
    printf '.'
    sleep 2
  done
  printf '\n\033[1;31m✘ %s did not answer within 10 minutes.\033[0m Check scripts/serve.sh status and its log, %s\n' "$role" "$LOGS/$role.log"
  exit 1
}

if tmux has-session -t "$role" 2>/dev/null; then
  echo "$role is already running in tmux session '$role' (to restart it: scripts/serve.sh stop $role, then start it again)"
  wait_ready
fi

# Warn if the GPU's dedicated memory looks too small for this model file (the
# server also needs room for its KV cache, so this is only a lower bound).
need=$(stat -c %s "$MODEL" 2>/dev/null || stat -f %z "$MODEL")
for dev in /sys/class/drm/card*/device; do
  if [ -r "$dev/mem_info_vram_total" ] && [ -r "$dev/mem_info_vram_used" ]; then
    free=$(( $(cat "$dev/mem_info_vram_total") - $(cat "$dev/mem_info_vram_used") ))
    if [ "$free" -lt "$need" ]; then
      awk -v card="$(basename "$(dirname "$dev")")" -v f="$free" -v n="$need" 'BEGIN {
        printf "warning: %s has %.1f GB of GPU memory free, but the model file alone is %.1f GB\n", card, f / 2^30, n / 2^30 }' >&2
    fi
  fi
done

mkdir -p "$LOGS"
cmd=("$LLAMA_SERVER" -m "$MODEL" --alias "$ALIAS" --port "$PORT" "${FLAGS[@]}")
{
  echo
  echo "=== $(date -Iseconds) starting $role: $("$LLAMA_SERVER" --version 2>&1 | head -1)"
  echo "=== ${cmd[*]}"
} >> "$LOGS/$role.log"

tmux new-session -d -s "$role" "$(printf '%q ' "${cmd[@]}") 2>&1 | tee -a $(printf '%q' "$LOGS/$role.log")"
echo "started $role in tmux session '$role' (port $PORT); log: $LOGS/$role.log"

# Wait until the server answers, so the next command can use it (loading takes from seconds to a few minutes).
wait_ready
