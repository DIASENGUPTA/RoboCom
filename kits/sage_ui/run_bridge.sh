#!/usr/bin/env bash
set -uo pipefail

KITS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAAC_ROOT="${ISAAC_ROOT:-/home/kathakoli/isaacsim}"
CONDA_SH="${CONDA_SH:-/home/kathakoli/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-isaacsim}"
DATA_DIR="${DATA_DIR:-$KITS/data}"

PORT="${PORT:-8777}"
HOST="${HOST:-127.0.0.1}"
AUTONOMY="${AUTONOMY:-proposed}"
RECORD="${RECORD:-}"
BASE_MODULE="${BASE_MODULE:-scene_7_7}"
ALLOW_REMOVE="${ALLOW_REMOVE:-0}"
HEADLESS="${HEADLESS:-0}"
VIEW="${VIEW:-top}"
CHASE_BACK="${CHASE_BACK:-}"
CHASE_HEIGHT="${CHASE_HEIGHT:-}"
CHASE_PITCH="${CHASE_PITCH:-}"
TOPDOWN_HEIGHT="${TOPDOWN_HEIGHT:-}"
SPAWN="${SPAWN:-}"

if [[ -z "${LLM_API_KEY:-}" && -r "$HOME/.sage_hf_key" ]]; then
  LLM_API_KEY="$(cat "$HOME/.sage_hf_key")"
fi
export LLM_API_KEY="${LLM_API_KEY:-}"
export LLM_API_BASE="${LLM_API_BASE:-https://router.huggingface.co/v1}"
export LLM_MODEL="${LLM_MODEL:-huggingface/Qwen/Qwen2.5-VL-72B-Instruct}"

if (( $# > 0 )); then
  ROOMS=("$@")
else
  mapfile -t ROOMS < <(find "$DATA_DIR" -mindepth 2 -maxdepth 2 \
                        -name 'layout_*.json' | sort | head -3)
fi
if (( ${#ROOMS[@]} == 0 )); then
  echo "ERROR: no layout json found under $DATA_DIR" >&2
  exit 1
fi

echo "rooms     : ${#ROOMS[@]}"
for r in "${ROOMS[@]}"; do echo "            $(basename "$r")"; done
echo "autonomy  : $AUTONOMY"
echo "scene     : $BASE_MODULE"
echo "model     : $LLM_MODEL"
[[ -n "$RECORD" ]] && echo "recording : $RECORD"
[[ -n "$SPAWN" ]] && echo "spawn     : $SPAWN"
echo

set +u
source "$CONDA_SH"
conda activate "$CONDA_ENV" || { echo "conda env '$CONDA_ENV' missing" >&2; exit 1; }
source "$ISAAC_ROOT/_build/linux-x86_64/release/setup_conda_env.sh" || {
  echo "setup_conda_env.sh failed (is ISAAC_ROOT right?)" >&2; exit 1; }
set -u

ARGS=(--host "$HOST" --port "$PORT" --autonomy "$AUTONOMY"
      --base-module "$BASE_MODULE")
[[ -n "$RECORD" ]] && ARGS+=(--record "$RECORD")
[[ "$ALLOW_REMOVE" == "1" ]] && ARGS+=(--allow-remove)
[[ "$HEADLESS" == "1" ]] && ARGS+=(--headless)
[[ -n "$TOPDOWN_HEIGHT" ]] && ARGS+=(--topdown-height "$TOPDOWN_HEIGHT")
[[ -n "$SPAWN" ]] && ARGS+=(--spawn "$SPAWN")
[[ -n "$VIEW" ]] && ARGS+=(--view "$VIEW")
[[ -n "$CHASE_BACK" ]] && ARGS+=(--chase-back "$CHASE_BACK")
[[ -n "$CHASE_HEIGHT" ]] && ARGS+=(--chase-height "$CHASE_HEIGHT")
[[ -n "$CHASE_PITCH" ]] && ARGS+=(--chase-pitch "$CHASE_PITCH")

cd "$KITS"
exec python -u sage_ui/bridge.py "${ROOMS[@]}" "${ARGS[@]}"
