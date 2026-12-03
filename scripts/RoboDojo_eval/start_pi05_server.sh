#!/usr/bin/env bash
# Start the official, unchanged XPolicyLab Pi_05 server for RoboDojo ARX X5 (joint).
# The server is stateless across episodes (the prompt arrives with each observation),
# so one instance serves every task of an evaluation.
#
# Usage: ROBODOJO_ROOT=... PI05_GPU=0 PI05_PORT=18830 bash scripts/RoboDojo_eval/start_pi05_server.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ROBODOJO_ROOT="${ROBODOJO_ROOT:-$ROOT/third_party/RoboDojo}"
PI05_GPU="${PI05_GPU:-0}"
PI05_PORT="${PI05_PORT:-18830}"
PI05_CKPT="${PI05_CKPT:-RoboDojo-sim-arx_x5-joint-0}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$ROOT/tmp/runtime-cache/openpi}"
cd "$ROBODOJO_ROOT/XPolicyLab/policy/Pi_05"
# Arguments: bench task ckpt env_cfg action_type seed gpu uv_env port host. The explicit
# uv env path avoids the launcher's PyYAML lookup with the conda base interpreter.
exec bash setup_eval_policy_server.sh RoboDojo robodojo "$PI05_CKPT" arx_x5 joint 0 \
    "$PI05_GPU" "$ROBODOJO_ROOT/XPolicyLab/policy/Pi_05/openpi" "$PI05_PORT" localhost
