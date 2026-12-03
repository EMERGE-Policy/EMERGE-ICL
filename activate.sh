# Source this file to add the configured Agent environment to PATH.
if [[ -n "${ZSH_VERSION:-}" ]]; then
    source "${${(%):-%x}:A:h}/runtime.env"
else
    source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/runtime.env"
fi
export PATH="$EMERGE_ICL_AGENT_ENV/bin:$PATH"
export PYTHONPATH="$EMERGE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
