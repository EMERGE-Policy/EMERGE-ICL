#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${EMERGE_ICL_CONFIG:-$ROOT/runtime.env}"
OUTPUT="${1:?Usage: run_emerge_icl.sh OUTPUT_DIR [evaluation options]}"
shift
export EMERGE_ROOT="$ROOT" ROBODOJO_ROOT ROBODOJO_PYTHON
export PYTHONPATH="${EMERGE_TEST_HOOKS:+$EMERGE_TEST_HOOKS:}$ROOT"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$ROOT/tmp/runtime" TMP="$ROOT/tmp/runtime" TEMP="$ROOT/tmp/runtime"
mkdir -p "$TMPDIR"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$ROOT/tmp/runtime-cache/openpi}"
export PI05_CKPT="${PI05_CKPT:-RoboDojo-sim-arx_x5-joint-0}"
exec "$EMERGE_ICL_AGENT_ENV/bin/python" "$ROOT/scripts/RoboDojo_eval/eval_robodojo_agent.py" \
  --cases "$ROOT/scripts/RoboDojo_eval/cases_panel50.json" --output-dir "$OUTPUT" \
  --agent-config "${GATEWAY_CONFIG:-$HOME/.Emerge/config.json}" \
  --agent-overrides "$ROOT/configs/robodojo/agent.json" --driver-config "$ROOT/configs/robodojo/driver.json" \
  --model gpt-6-astra --reasoning-effort xhigh --pi05-per-episode --pi05-port-base 19760 \
  --sim-gpus "${SIM_GPUS:-0}" --robodojo-root "$ROBODOJO_ROOT" \
  --agent-python "$EMERGE_ICL_AGENT_ENV/bin/python" --watchdog-python "$ROBODOJO_PYTHON" \
  --conda-base "${CONDA_BASE:-/opt/conda}" "$@"
