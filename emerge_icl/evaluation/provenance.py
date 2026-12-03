"""Public run identity; credentials remain in the runner's private config."""

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def record_run(
    output_dir, *, source, cases, agent_config, driver_config, episode_timeout_s, condition=None
):
    output = Path(output_dir)
    root = output.parent if (output.parent / "experiment.json").exists() else output
    target = root / "experiment.json"
    if target.exists():
        if condition is not None and json.loads(target.read_text()).get("condition") != condition:
            raise ValueError("Use a separate output directory for a different experiment condition")
        return root

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(source), *args], capture_output=True, text=True
        ).stdout.strip()

    defaults = agent_config.get("agents", {}).get("defaults", {})
    keys = (
        "model",
        "provider",
        "reasoningEffort",
        "maxTokens",
        "maxToolIterations",
        "contextView",
        "skills",
        "contextFiles",
    )
    revision = git("rev-parse", "HEAD") or None
    manifest = dict(
        run_id=root.name,
        condition=condition,
        created_at=datetime.now(timezone.utc).isoformat(),
        source_commit=revision,
        source_dirty=bool(git("status", "--porcelain", "--untracked-files=normal"))
        if revision
        else None,
        model=defaults.get("model"),
        reasoning_effort=defaults.get("reasoningEffort"),
        cases=len(cases),
        case_list_sha256=hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest(),
        settings={k: defaults[k] for k in keys if k in defaults},
        driver=driver_config,
        episode_timeout_s=episode_timeout_s,
    )
    root.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return root
