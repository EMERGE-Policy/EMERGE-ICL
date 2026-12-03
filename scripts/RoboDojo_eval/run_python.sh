#!/usr/bin/env bash
# Run Python inside the RoboDojo Isaac Sim env with Emerge importable.
# Usage: run_python.sh <python args...>     (cwd is preserved)
# Env: ROBODOJO_ROOT, ROBODOJO_PYTHON, SIM_GPU, EMERGE_ROOT.
set -euo pipefail
EMERGE_ROOT="${EMERGE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ROBODOJO_ROOT="${ROBODOJO_ROOT:-$ROOT/third_party/RoboDojo}"
ROBODOJO_PYTHON="${ROBODOJO_PYTHON:-$ROOT/envs/robodojo/bin/python}"
cache_root="$EMERGE_ROOT/tmp/runtime-cache"
mkdir -p "$cache_root/tmp"
export TMPDIR="$cache_root/tmp" TMP="$cache_root/tmp" TEMP="$cache_root/tmp"

# Same process-local settings as the RoboDojo env activation for this image.
export CUDA_VISIBLE_DEVICES="${SIM_GPU:-0}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
# RoboDojo first-party packages (utils, env, task) must precede XPolicyLab/utils.
export PYTHONPATH="$ROBODOJO_ROOT:$ROBODOJO_ROOT/XPolicyLab:$EMERGE_ROOT"
export XDG_CACHE_HOME="$cache_root/robodojo" HF_HOME="$cache_root/huggingface"
export TORCH_EXTENSIONS_DIR="$cache_root/robodojo/torch_extensions"
export LD_PRELOAD="$(dirname "$(dirname "$ROBODOJO_PYTHON")")/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
if [[ -z "${VK_ICD_FILENAMES:-}" && -f /etc/vulkan/icd.d/nvidia_icd.json ]]; then
    export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
fi
export OMNI_KIT_ACCEPT_EULA=YES
[[ $(id -u) == 0 ]] && export OMNI_KIT_ALLOW_ROOT=1
exec "$ROBODOJO_PYTHON" "$@"
