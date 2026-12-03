"""No-LLM check of the robodojo_isaac driver: reset, VLA chunks, every action form and rejections.

Run inside the RoboDojo env, e.g.
  SIM_GPU=0 bash scripts/RoboDojo_eval/run_python.sh scripts/RoboDojo_eval/smoke_driver.py --output tmp/rd-smoke
"""
import argparse
import json
import time
from pathlib import Path

from robot.drivers.isaac_driver import RoboDojoIsaacDriver


def review(step: int, failed: bool = False) -> dict:
    return dict(progress=dict(done=[], current="driver check", todo=["task"]),
                last_chunk="not_started" if step == 0 else ("failed" if failed else "progressing"),
                last_chunk_evidence="driver check", needed_next="driver check", action_next="driver check",
                action_fit="on_track", action_fit_evidence="driver check")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="put_bottles_into_dustbin")
    parser.add_argument("--layout-id", type=int, default=0)
    parser.add_argument("--policy-server-url", default="ws://localhost:18830")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    workspace = args.output / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    driver = RoboDojoIsaacDriver(
        workspace=workspace, robodojo=dict(task=args.task, layout_id=args.layout_id),
        vla=dict(server_url=args.policy_server_url), evaluation=dict(status_path=str(args.output / "status.json")))
    with driver:
        driver.load_scene({})
        print(f"reset + first chunk {time.monotonic() - started:.1f}s", flush=True)

        def run(action_type, failed=False, prepare=True, **params):
            observation = json.loads(driver.execute_action("observe", {}).split("\n", 1)[1])
            if action_type != "observe":
                if prepare:
                    prep_params = {k: v for k, v in params.items() if k not in {"step", "steps"}}
                    prep_params.update(observation_id=observation["observation_id"], prepare_only=True)
                    prep_text = driver.execute_action(action_type, prep_params)
                    if prep_text.startswith("Failed:"):
                        return prep_text, observation
                params.update(observation_id=observation["observation_id"],
                              review=review(observation["step"], failed))
            tick = time.monotonic()
            text = driver.execute_action(action_type, params)
            print(f"[{action_type} {time.monotonic() - tick:.1f}s, {len(text)} chars] {text.splitlines()[0][:220]}",
                  flush=True)
            return text, observation

        _, first = run("observe")
        print("instruction:", first.get("instruction"))
        run("vla_execute", step=15)
        run("vla_execute", step=4, adjust=dict(right=dict(delta_m=[0, 0, 0.02])), failed=True)
        _, before = run("observe")
        run("move_linear", steps=5, right=dict(delta_m=[0, 0, 0.03]), failed=True)
        _, after = run("observe")
        rise = after["arms"]["right"]["position_m"][2] - before["arms"]["right"]["position_m"][2]
        drift = max(abs(a - b) for a, b in zip(after["arms"]["left"]["position_m"], before["arms"]["left"]["position_m"]))
        print(f"move_linear right rise {rise:.4f} m (target 0.03), left drift {drift:.5f} m")
        left = after["arms"]["left"]
        run("move_to_pose", steps=3, failed=True,
            left=dict(position_m=left["position_m"], orientation_euler=left["orientation_euler"], gripper="open"))
        run("set_gripper", steps=2, right="close", failed=True)
        text, _ = run("move_linear", steps=2, left=dict(delta_m=[0.06, 0, 0]), failed=True)
        assert text.startswith("Failed: action rejected"), text
        text, _ = run("move_linear", steps=2, left=dict(delta_m=[0, 0, 0.01]))  # no failure in review
        assert text.startswith("Failed: action rejected"), text
        print(json.dumps(json.loads((args.output / "status.json").read_text())["steps_by_source"]))
        print((workspace / "artifacts/observations/observation.json").read_text()[:300])


if __name__ == "__main__":
    main()
