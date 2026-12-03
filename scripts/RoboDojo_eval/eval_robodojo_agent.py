#!/usr/bin/env python3
"""Evaluate RoboDojo cases with Emerge supervising the pi0.5 VLA.

Per case: start robot.controller with the robodojo driver in the RoboDojo Isaac
env (one native episode on the case layout), then run the Emerge headless agent
until the native episode terminates. The pi0.5 server is long-lived and shared
(scripts/RoboDojo_eval/start_pi05_server.sh).
"""

from __future__ import annotations

import argparse
import atexit
import concurrent.futures as futures
import copy
import json
import os
import queue
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
# The official RoboDojo pi0.5 checkpoint was trained before RoboDojo's September
# get_obs frame fix, so episodes run on the release it was trained and reported
# with: images lag proprioception by one control step there, as in its data.
ROBODOJO_COMMIT = "ee67a14"
DEFAULT_ROBODOJO_ROOT = Path(os.environ.get("ROBODOJO_ROOT", REPO_ROOT / "third_party/RoboDojo"))
sys.path.insert(0, str(REPO_ROOT))

from Emerge.utils.action_queue import normalize_action_document, parse_action_markdown  # noqa: E402
from Emerge.utils.helpers import sync_workspace_templates  # noqa: E402
from robot.mujoco_simulation.scene_io import default_robot_state_doc, save_robot_state_doc  # noqa: E402

_ACTIVE_PROCESSES: set[subprocess.Popen] = set()
_ACTIVE_PROCESSES_LOCK = threading.RLock()
_SHUTDOWN_SIGNAL: int | None = None
_SHUTDOWN_HANDLERS_INSTALLED = False


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _terminate_process(process: subprocess.Popen | None, *, grace_s: float = 15.0) -> None:
    if process is None or process.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGINT)
        else:
            process.send_signal(signal.SIGINT)
        process.wait(timeout=grace_s)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5.0)


def _track_process(process: subprocess.Popen) -> None:
    with _ACTIVE_PROCESSES_LOCK:
        _ACTIVE_PROCESSES.add(process)
        shutting_down = _SHUTDOWN_SIGNAL is not None
    if shutting_down:
        _terminate_process(process)


def _untrack_process(process: subprocess.Popen | None) -> None:
    if process is None:
        return
    with _ACTIVE_PROCESSES_LOCK:
        _ACTIVE_PROCESSES.discard(process)


def _terminate_tracked_process(process: subprocess.Popen | None) -> None:
    try:
        _terminate_process(process)
    finally:
        _untrack_process(process)


def _terminate_active_processes() -> None:
    with _ACTIVE_PROCESSES_LOCK:
        processes = tuple(_ACTIVE_PROCESSES)
    for process in processes:
        _terminate_tracked_process(process)


def _evaluation_signal_handler(signum: int, _frame: Any) -> None:
    global _SHUTDOWN_SIGNAL
    with _ACTIVE_PROCESSES_LOCK:
        if _SHUTDOWN_SIGNAL is None:
            _SHUTDOWN_SIGNAL = signum
    _terminate_active_processes()
    if signum == signal.SIGINT:
        raise KeyboardInterrupt
    raise SystemExit(128 + signum)


def _install_evaluation_shutdown_handlers() -> None:
    global _SHUTDOWN_HANDLERS_INSTALLED
    if _SHUTDOWN_HANDLERS_INSTALLED or threading.current_thread() is not threading.main_thread():
        return
    for signal_name in ("SIGINT", "SIGTERM", "SIGHUP"):
        signum = getattr(signal, signal_name, None)
        if signum is not None:
            signal.signal(signum, _evaluation_signal_handler)
    atexit.register(_terminate_active_processes)
    _SHUTDOWN_HANDLERS_INSTALLED = True


def _action_metrics(action_path: Path) -> dict[str, Any]:
    try:
        payload = parse_action_markdown(action_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        payload = None
    document = normalize_action_document(payload) if payload else None
    actions = document.get("actions", []) if document else []
    by_type: dict[str, int] = {}
    by_status: dict[str, int] = {}
    for action in actions:
        action_type = str(action.get("action_type", "unknown"))
        status = str(action.get("status", "unknown"))
        by_type[action_type] = by_type.get(action_type, 0) + 1
        by_status[status] = by_status.get(status, 0) + 1
    return {
        "action_count": len(actions),
        "actions_by_type": by_type,
        "actions_by_status": by_status,
    }


def _read_agent_result(process) -> dict:
    from Emerge.runtime.protocol import RunResult

    result = RunResult.model_validate(_load_json(process.emerge_result_path))
    if (
        result.run_id != process.emerge_run_id
        or result.session_id != process.emerge_session_id
        or result.exit_code != process.returncode
    ):
        raise ValueError("Agent result does not match its execution")
    return result.model_dump()


def _start_agent(
    *,
    args: argparse.Namespace,
    message: str,
    session_id: str,
    workspace: Path,
    runtime_env: dict[str, str],
    agent_log: Any,
) -> subprocess.Popen:
    run_id = uuid.uuid4().hex
    run_dir = workspace.parent / "agent_runs" / run_id
    request_path = workspace.parent / "agent_requests" / f"{run_id}.json"
    _atomic_write_json(
        request_path,
        {
            "schema_version": "Emerge.run_request.v1",
            "run_id": run_id,
            "message": message,
            "session_id": session_id,
            "workspace": str(workspace),
            "config": str(args.agent_config) if args.agent_config else None,
            "restrict_to_workspace": True,
            "stream": False,
        },
    )
    command = [
        args.agent_python,
        "-m",
        "Emerge.cli.headless",
        "--request",
        str(request_path),
        "--output-dir",
        str(run_dir),
    ]
    process = subprocess.Popen(
        command,
        cwd=REPO_ROOT,
        env=runtime_env,
        stdout=agent_log,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    process.emerge_result_path = run_dir / "result.json"
    process.emerge_run_id = run_id
    process.emerge_session_id = session_id
    _track_process(process)
    return process

HERE = Path(__file__).resolve().parent
DEFAULT_CASES = HERE / "cases_panel50.json"
STATUS_SCHEMA = "Emerge.robodojo_evaluation_status.v1"
INFRASTRUCTURE = ("infrastructure_error", "reset_error", "controller_error", "invalid_native_layout")
EVALUATION_INSTRUCTIONS = """

## RoboDojo Evaluation Rules

You are the policy for one native RoboDojo evaluation episode.

- Control the robot only through `execute_robot_action`, following the `vla-supervision` and `vla-correction` skills.
- Keep working notes in `NOTES.md` and scratch work in `scratch/`; recorded observations under `artifacts/` are evidence.
- `episode.done` and `episode.success` in each observation are the authoritative outcome.
- Do not stop while `episode.done` is false; the benchmark ends the episode itself.
- Inspect only this workspace; never open another simulator or policy connection.
""".strip()


def _deep_merge(base: dict, override: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_status(path: Path) -> dict[str, Any]:
    status = _load_json(path)
    return status if status.get("schema_version") == STATUS_SCHEMA else {}


def _agent_prompt(instruction: str, method=None) -> str:
    return (
        "Act as the autonomous policy for this RoboDojo episode together with the VLA.\n\n"
        f"Task instruction: {instruction}\n\n"
        "Use your file, image, shell/Python and notes tools as useful alongside execute_robot_action. "
        "Start with execute_robot_action(action_type=\"observe\", parameters={}, reasoning=...), "
        "then follow the observation supervision flag: prepare a candidate without moving, review it, and issue the final action until episode.done is true."
    )


def _feedback_prompt(status: dict[str, Any]) -> str:
    return (
        "The RoboDojo episode is still running "
        f"(step {status.get('action_steps', 0)}/{status.get('max_action_steps')}, success=false). "
        "Continue the same episode: call observe, review the scene, and keep commanding "
        "until episode.done is true. Low odds of success are not a reason to stop."
    )


def _network_prompt(status: dict[str, Any]) -> str:
    return (
        "Continue the same RoboDojo episode. The previous turn ended because of a network error. "
        "The simulator and executed actions are unchanged; do not reset or repeat executed actions. "
        f"Current step {status.get('action_steps', 0)}/{status.get('max_action_steps')}. "
        "Call observe and continue from the latest observation until episode.done is true."
    )


def _prepare_workspace(workspace: Path, case: dict[str, Any]) -> None:
    workspace.mkdir(parents=True, exist_ok=True)
    sync_workspace_templates(workspace, silent=True)
    agents = workspace / "AGENTS.md"
    existing = agents.read_text(encoding="utf-8") if agents.exists() else ""
    agents.write_text(existing.rstrip() + "\n\n" + EVALUATION_INSTRUCTIONS + "\n", encoding="utf-8")
    state = default_robot_state_doc()
    state["task"] = {"benchmark": "RoboDojo", "task": case["runtime_task"], "case_id": case["case_id"]}
    save_robot_state_doc(workspace / "ROBOT_STATE.md", state)
    (workspace / "ACTION.md").write_text("", encoding="utf-8")
    (workspace / "scratch").mkdir(exist_ok=True)
    (workspace / "NOTES.md").write_text(
        "# Episode working memory\n\nNo observations yet. Keep confirmed progress, the current objective, "
        "geometry estimates, tracking errors and corrections here as useful.\n", encoding="utf-8")


def _episode_driver_config(base_config: dict[str, Any], case: dict[str, Any], *, episode_dir: Path) -> Path:
    config = copy.deepcopy(base_config)
    config["workspace"] = str((episode_dir / "workspace").resolve())
    config["robodojo"] = dict(config.get("robodojo") or {}, task=case["runtime_task"],
                              layout_id=case["layout_id"], eval_seed=case["eval_seed"])
    config["evaluation"] = dict(config.get("evaluation") or {},
                                status_path=str((episode_dir / "status.json").resolve()),
                                metadata=dict(case_id=case["case_id"], layout_sha256=case["layout_sha256"]))
    path = episode_dir / "driver_config.json"
    _atomic_write_json(path, config)
    return path


def _start_policy_server(args: argparse.Namespace, *, gpu: str, port: int, log_path: Path) -> subprocess.Popen:
    """A fresh official pi0.5 server for one episode, so its sampling starts from the same seed."""
    env = dict(os.environ, PI05_GPU=str(gpu), PI05_PORT=str(port), ROBODOJO_ROOT=str(args.robodojo_root))
    env["PATH"] = f"{Path(args.conda_base) / 'bin'}:{env.get('PATH', '')}"
    server = subprocess.Popen(["bash", str(HERE / "start_pi05_server.sh")], env=env,
                              stdout=log_path.open("w", encoding="utf-8"), stderr=subprocess.STDOUT,
                              start_new_session=True)
    _track_process(server)
    deadline = time.monotonic() + args.startup_timeout_s
    while True:
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                return server
        if server.poll() is not None:
            raise RuntimeError(f"pi0.5 server exited during startup (code {server.returncode}); see {log_path}")
        if time.monotonic() > deadline:
            raise TimeoutError("pi0.5 server startup timed out")
        time.sleep(3)


def _stop_policy_server(server: subprocess.Popen | None) -> None:
    if server is None:
        return
    try:
        os.killpg(server.pid, signal.SIGKILL)  # JAX servers ignore polite shutdown; nothing to save
    except ProcessLookupError:
        pass
    server.wait(timeout=30)
    _untrack_process(server)


def _episode_usage(attempt: Path) -> dict[str, int]:
    usage = {}
    for path in (attempt / 'agent_runs').glob('*/events.jsonl'):
        for line in path.read_text().splitlines():
            event = json.loads(line)
            if event['type'] == 'llm.completed':
                for key, value in (event['data'].get('usage') or {}).items():
                    usage[key] = usage.get(key, 0) + value
    return usage


def _run_case(case: dict[str, Any], *, args: argparse.Namespace, sim_gpu: str,
              agent_config: dict[str, Any], driver_config: dict[str, Any],
              policy_port: int | None = None) -> dict[str, Any]:
    attempt = args.output_dir / case["case_id"] / datetime.now().strftime("attempt_%Y%m%d_%H%M%S_%f")
    workspace = attempt / "workspace"
    attempt.mkdir(parents=True)
    _prepare_workspace(workspace, case)
    config_path = attempt / "agent_config.json"
    _atomic_write_json(config_path, _deep_merge(agent_config, {"agents": {"defaults": {"workspace": str(workspace)}}}))
    config_path.chmod(0o600)  # contains the provider key
    status_path = attempt / "status.json"
    args.agent_config = config_path  # read by _start_agent
    policy_server = None
    if policy_port is not None:
        driver_config = _deep_merge(driver_config, {"vla": {"server_url": f"ws://localhost:{policy_port}"}})

    env = dict(os.environ, SIM_GPU=str(sim_gpu), ROBODOJO_ROOT=str(args.robodojo_root),
               ROBODOJO_PYTHON=args.watchdog_python,
               ROBODOJO_RUN_ID=f"emerge-{case['case_id']}", NO_COLOR="1")
    native_runtime = attempt / "native_runtime"
    native_runtime.mkdir()
    started_at, started = _utc_now(), time.monotonic()
    controller = agent = None
    rounds, network_rounds, usage, reason, status = 0, 0, {}, "unknown", {}
    controller_log = (attempt / "controller.log").open("w", encoding="utf-8")
    agent_log = (attempt / "agent.log").open("w", encoding="utf-8")
    try:
        if policy_port is not None:
            policy_server = _start_policy_server(args, gpu=sim_gpu, port=policy_port,
                                                 log_path=attempt / "policy_server.log")
        driver_path = _episode_driver_config(driver_config, case, episode_dir=attempt)
        controller = subprocess.Popen(
            ["bash", str(HERE / "run_python.sh"), "-m", "robot.controller", "--driver", "robodojo_isaac",
             "--workspace", str(workspace), "--driver-config", str(driver_path), "--interval", "0.2"],
            cwd=native_runtime, env=env, stdout=controller_log, stderr=subprocess.STDOUT, text=True,
            start_new_session=True)
        _track_process(controller)
        deadline = time.monotonic() + args.startup_timeout_s
        while not (status := _read_status(status_path)).get("ready"):
            if controller.poll() is not None:
                raise RuntimeError(f"controller exited during startup (code {controller.returncode})")
            if time.monotonic() > deadline:
                raise TimeoutError("controller startup timed out")
            time.sleep(2)
        if status.get("done") and not status.get("unstable"):
            raise RuntimeError(f"episode ended during startup: {status.get('termination_reason')}")

        session_id = f"cli:robodojo-{case['case_id']}"
        agent_env = dict(os.environ, NO_COLOR="1", TERM="dumb")
        if not status.get("unstable"):
            agent = _start_agent(args=args, message=_agent_prompt(status["instruction"], driver_config.get("method")), session_id=session_id,
                                 workspace=workspace, runtime_env=agent_env, agent_log=agent_log)
        deadline = time.monotonic() + args.episode_timeout_s
        while True:
            status = _read_status(status_path)
            if status.get("unstable"):
                reason = "invalid_native_sample"
                break
            if status.get("done"):
                reason = status.get("termination_reason") or "native_terminated"
                break
            if controller.poll() is not None:
                reason = f"infrastructure_error:controller_exit_{controller.returncode}"
                break
            if time.monotonic() > deadline:
                reason = "episode_timeout"
                break
            if agent.poll() is None:
                time.sleep(2)
                continue
            _untrack_process(agent)
            try:
                run = _read_agent_result(agent)
            except ValueError:
                run = {"finish_reason": "invalid_run_result"}
            time.sleep(1)
            status = _read_status(status_path)
            if status.get("unstable"):
                reason = "invalid_native_sample"
                break
            if status.get("done"):
                reason = status.get("termination_reason") or "native_terminated"
                break
            if run.get("finish_reason") in {"runtime_error", "invalid_request", "invalid_response", "invalid_run_result"}:
                reason = f"infrastructure_error:agent:{run.get('finish_reason')}"
                break
            if run.get("finish_reason") == "error":
                # The model call failed after retries; the episode itself is intact.
                if network_rounds >= args.max_network_continuations:
                    reason = "infrastructure_error:agent:network"
                    break
                network_rounds += 1
                agent_log.write(f"\n=== network continuation {network_rounds} ===\n")
                agent_log.flush()
                agent = _start_agent(args=args, message=_network_prompt(status), session_id=session_id,
                                     workspace=workspace, runtime_env=agent_env, agent_log=agent_log)
                continue
            if rounds >= args.max_agent_feedback_rounds:
                reason = f"agent_stopped:{run.get('finish_reason')}"
                break
            rounds += 1
            agent_log.write(f"\n=== evaluator continuation {rounds}: native episode not terminated ===\n")
            agent_log.flush()
            agent = _start_agent(args=args, message=_feedback_prompt(status), session_id=session_id,
                                 workspace=workspace, runtime_env=agent_env, agent_log=agent_log)
        if not status.get("unstable") and agent is not None and agent.poll() is None:
            # Native termination ends the episode; let the agent write its short final report.
            try:
                agent.wait(timeout=args.final_report_timeout_s)
            except subprocess.TimeoutExpired:
                pass
    except Exception as exc:
        reason = f"infrastructure_error:{type(exc).__name__}:{exc}"
    finally:
        _terminate_tracked_process(agent)
        _terminate_tracked_process(controller)
        _stop_policy_server(policy_server)
        controller_log.close()
        agent_log.close()
    usage = _episode_usage(attempt)
    status = _read_status(status_path) or status
    sources = status.get("steps_by_source") or {}
    controlled = sum(sources.values())
    manifest_path = Path(os.environ.get("EMERGE_ICL_MANIFEST", REPO_ROOT / "runtime.json"))
    manifest = _load_json(manifest_path)
    revision = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    result = dict(
        artifact_version=manifest.get("artifact_version"), code_revision=revision or None,
        run_id=attempt.name, supervision=True, method=driver_config.get("method"),
        schema_version="Emerge.robodojo_episode_result.v1", case_id=case["case_id"], task=case["task"],
        runtime_task=case["runtime_task"], layout_id=case["layout_id"], eval_seed=case["eval_seed"],
        instruction=status.get("instruction"),
        success=bool(status.get("success")) and status.get("termination_reason") == "success" and not status.get("unstable"),
        score=status.get("score"), unstable=bool(status.get("unstable")),
        complete=bool(status.get("done")) and not status.get("unstable") and not str(reason).startswith(INFRASTRUCTURE),
        termination_reason=reason, action_steps=status.get("action_steps", 0),
        max_action_steps=status.get("max_action_steps"), steps_by_source=sources,
        corrected_step_ratio=(1 - sources.get("vla", 0) / controlled) if controlled else None,
        agent_feedback_rounds=rounds, network_continuations=network_rounds, usage=usage,
        robodojo_commit=args.robodojo_commit,
        duration_s=round(time.monotonic() - started, 1), started_at=started_at, finished_at=_utc_now(),
        attempt_dir=str(attempt), **_action_metrics(workspace / "ACTION.md"))
    _atomic_write_json(attempt / "result.json", result)
    return result


def _summarize(output_dir: Path, results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    tasks: dict[str, dict[str, Any]] = {}
    for item in results.values():
        if not item["complete"] or item.get("unstable"):
            continue
        task = tasks.setdefault(item["task"], dict(n=0, success=0, score=0.0))
        task["n"] += 1
        task["success"] += int(item["success"])
        task["score"] += float(item.get("score") or 0.0)
    rows = {name: dict(n=t["n"], success_rate=t["success"] / t["n"], mean_score=100 * t["score"] / t["n"])
            for name, t in sorted(tasks.items())}
    n = sum(t["n"] for t in tasks.values())
    summary = dict(
        schema_version="Emerge.robodojo_evaluation_summary.v1", updated_at=_utc_now(), episodes=n,
        robodojo_commits=sorted({str(r.get("robodojo_commit")) for r in results.values()}),
        incomplete=sum(not r["complete"] and not r.get("unstable") for r in results.values()),
        invalid=sum(bool(r.get("unstable")) for r in results.values()),
        success_rate=sum(t["success"] for t in tasks.values()) / n if n else 0.0,
        mean_score=100 * sum(t["score"] for t in tasks.values()) / n if n else 0.0,
        tasks=rows)
    _atomic_write_json(output_dir / "summary.json", summary)
    lines = ["| task | valid n | success | score |", "|---|---:|---:|---:|"]
    lines += [f"| {k} | {v['n']} | {v['success_rate']:.0%} | {v['mean_score']:.1f} |" for k, v in rows.items()]
    lines.append(f"| **all** | {n} | {summary['success_rate']:.0%} | {summary['mean_score']:.1f} |")
    lines.append(f"\nInvalid native samples: {summary['invalid']}; infrastructure incomplete: {summary['incomplete']}.")
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--only", default="", help="Comma-separated tasks or case ids")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--agent-config", type=Path,
                        default=Path(os.environ.get("EMERGE_CONFIG", "~/.Emerge/config.json")).expanduser(),
                        help="Emerge config whose providers section supplies credentials")
    parser.add_argument("--agent-overrides", type=Path, default=REPO_ROOT / "configs/robodojo/agent.json")
    parser.add_argument("--driver-config", type=Path, default=REPO_ROOT / "configs/robodojo/driver.json")
    parser.add_argument("--model", default=None, help="Override the agent model")
    parser.add_argument("--reasoning-effort", default=None)
    parser.add_argument("--policy-server-url", default=None, help="Override vla.server_url")
    parser.add_argument("--pi05-per-episode", action="store_true",
                        help="Start a fresh pi0.5 server on each episode's GPU (same sampling seed per episode)")
    parser.add_argument("--pi05-port-base", type=int, default=18900)
    parser.add_argument("--conda-base", default="/opt/conda", help="Conda used by the official Pi_05 launcher")
    parser.add_argument("--sim-gpus", default=os.environ.get("SIM_GPUS", "0"), help="Comma-separated GPUs; one concurrent episode per GPU")
    parser.add_argument("--robodojo-root", type=Path, default=DEFAULT_ROBODOJO_ROOT,
                        help=f"RoboDojo checkout; the official pi0.5 checkpoint expects commit {ROBODOJO_COMMIT}")
    parser.add_argument("--agent-python", default=sys.executable)
    parser.add_argument("--watchdog-python",
                        default=os.environ.get("ROBODOJO_PYTHON", str(REPO_ROOT / "envs/robodojo/bin/python")),
                        help="Python of the RoboDojo Isaac Sim env that runs robot.controller")
    parser.add_argument("--max-agent-feedback-rounds", type=int, default=3)
    parser.add_argument("--max-network-continuations", type=int, default=20,
                        help="Continuations after failed model calls; they do not count as feedback rounds")
    parser.add_argument("--startup-timeout-s", type=float, default=1200)
    parser.add_argument("--episode-timeout-s", type=float, default=12 * 3600)
    parser.add_argument("--final-report-timeout-s", type=float, default=180)
    parser.add_argument("--rerun", action="store_true", help="Rerun cases already in results.jsonl")
    return parser


def _robodojo_commit(root: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(root), "rev-parse", "--short=7", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


BLOCKING_API_ERRORS = {"infrastructure_error:agent:invalid_response",
                       "infrastructure_error:agent:invalid_request"}


def _case_results(cases, run, workers):
    """Dispatch only active slots; a broken shared API leaves queued cases unstarted."""
    remaining = iter(cases)
    blocked = False
    with futures.ThreadPoolExecutor(max_workers=workers) as pool:
        pending = set()
        for _ in range(workers):
            case = next(remaining, None)
            if case is not None:
                pending.add(pool.submit(run, case))
        while pending:
            done, pending = futures.wait(pending, return_when=futures.FIRST_COMPLETED)
            results = [future.result() for future in done]
            blocked |= any(r.get("termination_reason") in BLOCKING_API_ERRORS for r in results)
            yield from results
            if not blocked:
                for _ in done:
                    case = next(remaining, None)
                    if case is not None:
                        pending.add(pool.submit(run, case))


def _select_cases(cases, only):
    if not only:
        return list(cases)
    wanted = {item.strip() for item in only.split(",") if item.strip()}
    return [case for case in cases
            if any(case.get(key) in wanted for key in ("task", "runtime_task", "case_id"))]


def _load_case_plan(args):
    root = args.output_dir.parent if (args.output_dir.parent / "experiment.json").exists() else args.output_dir
    saved = root / "cases.json"
    if saved.exists():
        return json.loads(saved.read_text(encoding="utf-8"))["cases"]
    source = json.loads(args.cases.read_text(encoding="utf-8"))["cases"]
    plan = _select_cases(source, args.only)
    _atomic_write_json(saved, {"cases": plan})
    return plan


def main() -> int:
    args = _build_parser().parse_args()
    args.robodojo_commit = _robodojo_commit(args.robodojo_root)
    if args.robodojo_commit != ROBODOJO_COMMIT:
        print(f"[warning] RoboDojo at {args.robodojo_root} is {args.robodojo_commit}, not {ROBODOJO_COMMIT}; "
              "results are not comparable with the official pi0.5 checkpoint's setting", flush=True)
    args.output_dir = args.output_dir.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _install_evaluation_shutdown_handlers()
    planned_cases = _load_case_plan(args)
    cases = _select_cases(planned_cases, args.only)
    results_path = args.output_dir / "results.jsonl"
    results = {}
    if results_path.exists():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            results[item["case_id"]] = item
    if not args.rerun:
        finished = {key for key, value in results.items() if value.get("complete") or value.get("unstable")}
        cases = [c for c in cases if c["case_id"] not in finished]
    if args.limit:
        cases = cases[:args.limit]

    # Only provider credentials come from the user's config; everything else is the profile.
    base = json.loads(args.agent_config.read_text(encoding="utf-8"))
    agent_config = _deep_merge({"providers": base["providers"]},
                               json.loads(args.agent_overrides.read_text(encoding="utf-8")))
    defaults = agent_config.setdefault("agents", {}).setdefault("defaults", {})
    if args.model:
        defaults["model"] = args.model
    if args.reasoning_effort:
        defaults["reasoningEffort"] = args.reasoning_effort
    if cases and defaults.get("provider") == "custom":
        custom = (agent_config.get("providers") or {}).get("custom") or {}
        api_key = str(custom.get("apiKey") or custom.get("api_key") or "").strip()
        api_base = str(custom.get("apiBase") or custom.get("api_base") or "").strip()
        if not api_key or api_key.startswith("REPLACE_WITH_") or not api_base:
            raise ValueError(
                f"Provider 'custom' requires non-empty apiKey and apiBase in {args.agent_config}. "
                "See configs/robodojo/agent.example.json."
            )
    driver_config = json.loads(args.driver_config.read_text(encoding="utf-8"))
    driver_config["supervision"] = True
    if args.policy_server_url:
        driver_config.setdefault("vla", {})["server_url"] = args.policy_server_url

    from emerge_icl.evaluation.provenance import record_run
    record_run(args.output_dir, source=REPO_ROOT, cases=planned_cases, agent_config=agent_config,
               driver_config=driver_config, episode_timeout_s=args.episode_timeout_s, condition=None)

    # One slot per concurrent episode; with a per-episode pi0.5 server each slot owns a port.
    slots: queue.Queue[tuple[str, int | None]] = queue.Queue()
    for index, gpu in enumerate(args.sim_gpus.split(",")):
        slots.put((gpu.strip(), args.pi05_port_base + index if args.pi05_per_episode else None))

    def run(case: dict[str, Any]) -> dict[str, Any]:
        gpu, port = slots.get()
        try:
            print(f"[start] {case['case_id']} on GPU {gpu}" + (f", pi0.5 :{port}" if port else ""), flush=True)
            return _run_case(case, args=copy.copy(args), sim_gpu=gpu, agent_config=agent_config,
                             driver_config=driver_config, policy_port=port)
        finally:
            slots.put((gpu, port))

    blocked = False
    for result in _case_results(cases, run, slots.qsize()):
        with results_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
        results[result["case_id"]] = result
        print(f"[done] {result['case_id']}: success={result['success']} score={result['score']} "
              f"steps={result['action_steps']} reason={result['termination_reason']}", flush=True)
        summary = _summarize(args.output_dir, results)
        from emerge_icl.evaluation.report import write_report
        report_root = args.output_dir.parent if (args.output_dir.parent / "experiment.json").exists() else args.output_dir
        write_report([report_root], report_root / "report")
        print(f"[summary] {summary['episodes']} valid complete: success={summary['success_rate']:.0%} "
              f"score={summary['mean_score']:.1f}; invalid={summary['invalid']}, incomplete={summary['incomplete']}", flush=True)
        if result.get("termination_reason") in BLOCKING_API_ERRORS:
            blocked = True
            print("[blocked] API protocol/configuration error; queued cases will not start", flush=True)
    return 2 if blocked else 0


if __name__ == "__main__":
    raise SystemExit(main())
