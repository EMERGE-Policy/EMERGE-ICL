"""Offline checks for the RoboDojo actions, VLA executor, kinematics and embodied context helpers.

The Isaac environment is replaced by a fake with the same interface, so the
action controller and the VLA executor run unchanged.
"""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from Emerge.agent.context import ContextBuilder
from Emerge.agent.tools.embodied import EmbodiedActionTool
from emerge_icl.backends.robodojo.environment import candidate_overlay
from emerge_icl.control.robodojo import RoboDojoActionController as IsaacActionController
from emerge_icl.policies.robodojo import RoboDojoVLAExecutor as IsaacVLAExecutor
from emerge_icl.policies.robodojo import adjusted_targets
from emerge_icl.preview.kinematics import ArmChain, DualArmKinematics, MotionLimits

URDF = Path(os.environ.get("ROBODOJO_ROOT", str(Path(__file__).resolve().parents[2] / "third_party/RoboDojo"))) / "Assets/Robots/x5/X5A.urdf"


class FakeClient:
    def __init__(self):
        self.inferences = 0

    def call(self, func_name, obs=None):
        if func_name == "get_action":
            self.inferences += 1
            rows = np.zeros((50, 14), np.float32)
            rows[:, 6] = np.linspace(1.0, 0.0, 50)
            return [dict(left_arm_joint_state=row[0:6], left_ee_joint_state=row[6:7],
                         right_arm_joint_state=row[7:13], right_ee_joint_state=row[13:14]) for row in rows]


class FakeKinematics:
    robots = {a: SimpleNamespace(gripper_bias=.145) for a in ("left", "right")}
    grasp_center = DualArmKinematics.grasp_center

    def chunk_poses(self, chunk):
        poses = [{arm: dict(position_m=[0.1, 0.2, 0.9 - 0.001 * t], orientation_quat=[0, 0, 0, 1.0],
                           gripper=float(chunk[t, 6 if arm == "left" else 13])) for arm in ("left", "right")}
                for t in range(len(chunk))]
        for pose in poses:
            for arm in pose: pose[arm]["grasp_center_m"] = self.grasp_center(arm, pose[arm])
        return poses


class FakeEnv:
    def __init__(self, tmp_path, step_limit=40):
        self.task, self.workspace, self.max_steps = "build_tower", tmp_path, step_limit
        self.limits, self.kinematics, self.policy_client = MotionLimits(), FakeKinematics(), FakeClient()
        self.step_id, self.done, self.success, self.sources, self.targets = 0, False, False, [], []
        self.control_freq, self.steps_by_source, self._executed = 25.0, {}, []
        self._gripper = np.ones(2)
        self._observe()

    def _observe(self):
        self.obs = dict(raw={}, instruction="build the tower", joints=np.zeros(14),
                        images={c: np.zeros((4, 4, 3), np.uint8) for c in ("cam_high", "cam_left_wrist", "cam_right_wrist")},
                        arms={arm: dict(position_m=np.array([0.1, 0.2, 0.9]), orientation_quat=np.array([0, 0, 0, 1.0]),
                                        gripper=float(self._gripper[i])) for i, arm in enumerate(("left", "right"))})

        for arm, pose in self.obs["arms"].items():
            pose["grasp_center_m"] = self.kinematics.grasp_center(arm, pose)

    def publish_candidate(self, poses, *, kind):
        image, keyframes = candidate_overlay(np.zeros((360,480,3), np.uint8), self.obs["arms"], poses,
                                             np.array([[200,0,240],[0,200,180],[0,0,1]]), np.eye(4))
        path = self.observation_dir/"candidate.jpg"; image.save(path)
        return dict(grasp_center_keyframes=keyframes,
                    image=dict(camera="cam_high",path=str(path),preview_size=list(image.size)))

    def step(self, row, *, source):
        self.step_id += 1
        self.sources.append(source)
        self.steps_by_source[source] = self.steps_by_source.get(source, 0) + 1
        row = np.r_[np.zeros(6), self._gripper[0], np.zeros(6), self._gripper[1]] if row is None else np.asarray(row)
        self._gripper = row[[6, 13]].copy()
        self._executed.append(row.copy())
        self.done = self.success = self.step_id >= self.max_steps
        self._observe()

    def step_toward(self, targets, *, source):
        self.targets.append(targets)
        self.step(np.r_[np.zeros(6), targets["left"]["gripper"], np.zeros(6), targets["right"]["gripper"]], source=source)
        return {"left": {"position_m": 0.0}}

    def score(self):
        return (1.0 if self.success else 0.0) if self.done else None

    def drain_executed(self):
        rows = np.asarray(self._executed, np.float32).reshape(-1, 14)
        self._executed = []
        return rows, rows.copy()

    def publish_observation(self):
        self.observation_dir = self.workspace / f"obs{self.step_id}"
        self.observation_dir.mkdir(exist_ok=True)
        return [dict(name=c, image_path=f"{c}.png", preview_path=f"{c}.jpg") for c in self.obs["images"]]

    def write_evaluation_status(self):
        pass


def review(last_chunk="progressing", fit="on_track"):
    return dict(progress=dict(done=[], current="grasp", todo=["place"]), last_chunk=last_chunk,
                last_chunk_evidence="e", needed_next="grasp", action_next="grasp", action_fit=fit, action_fit_evidence="e")


@pytest.fixture
def controller(tmp_path):
    env = FakeEnv(tmp_path)
    actions = IsaacActionController(env, vla_executor=IsaacVLAExecutor(env))
    actions.start()
    return env, actions


def act(actions, env, action_type, **params):
    if action_type != "observe":
        actions.execute("vla_execute", {"prepare_only": True, "observation_id": actions.observation_id})
    params.setdefault("review", review("not_started" if env.step_id == 0 else "progressing"))
    return actions.execute(action_type, dict(params, observation_id=actions.observation_id))


def test_first_observation_then_requested_preview(controller):
    env, actions = controller
    observation = json.loads(actions.execute("observe", {}).split("\n", 1)[1])
    assert observation["instruction"] == "build the tower" and observation["vla_preview"] is None
    assert observation["task_context"]["requires_arm_return"] is True
    prepared = json.loads(actions.execute("vla_execute", {"prepare_only":True, "observation_id":actions.observation_id}).split("\n",1)[1])
    assert len(prepared["vla_preview"]["rows"]) == 50
    assert len(prepared["vla_preview"]["rows"][0]["left"]) == 11
    assert "images" not in prepared and env.step_id == 0


def test_last_action_reports_executed_gripper_and_previous(controller):
    env, actions = controller
    observation = json.loads(act(actions, env, "vla_execute", step=3).split("\n", 1)[1])
    assert observation["last_action"]["executed_gripper_closed"]["left"] == [False, False, False]
    assert observation["previous_observation"]["step"] == 0 and observation["steps_by_source"] == {"vla": 3}


def test_vla_prefix_and_rejections(controller):
    env, actions = controller
    assert act(actions, env, "vla_execute", step=5).startswith("VLA execution finished: step_completed, steps=5.")
    assert env.sources == ["vla"] * 5
    assert "1..15" in act(actions, env, "vla_execute", step=16)
    assert "instruction" in act(actions, env, "vla_execute", step=2, instruction="grasp")
    stale = actions.execute("vla_execute", dict(step=2, observation_id="old", review=review()))
    assert stale.startswith("Failed: action rejected") and "observation_id" in stale
    assert "not_started" in act(actions, env, "vla_execute", step=2, review=review("not_started"))


def test_override_needs_failure_or_off_track(controller):
    env, actions = controller
    act(actions, env, "vla_execute", step=1)
    assert "requires" in act(actions, env, "move_linear", steps=2, left=dict(delta_m=[0, 0, 0.01]),
                              review=review("unclear", "unclear"))
    text = act(actions, env, "move_linear", steps=2, left=dict(delta_m=[0, 0, 0.01], gripper="close"),
               review=review(fit="off_track"))
    assert text.startswith("Arms moved toward targets over 2 step(s)")
    target = env.targets[-1]
    assert np.allclose(target["left"]["position_m"], [0.1, 0.2, 0.91]) and target["left"]["gripper"] == 0.0
    assert np.allclose(target["right"]["position_m"], [0.1, 0.2, 0.9])  # omitted arm holds
    assert act(actions, env, "set_gripper", steps=1, right="close", review=review("failed")).startswith("Set gripper")
    assert env.targets[-1]["right"]["gripper"] == 0.0 and env.sources[-1] == "correction"


def test_motion_bounds(controller):
    env, actions = controller
    act(actions, env, "vla_execute", step=1)
    assert "0.05 m" in act(actions, env, "move_to_pose", steps=1, right=dict(position_m=[0.1, 0.2, 0.96]),
                           review=review("failed"))
    assert "rad" in act(actions, env, "move_linear", steps=1, right=dict(delta_axis_angle=[0, 0, 0.4]),
                        review=review("failed"))
    act(actions, env, "move_to_pose", steps=1, right=dict(position_m=[0.1, 0.2, 0.93], orientation_euler=[0, 0, 0.3]),
        review=review("failed"))
    assert np.isclose(Rotation.from_quat(env.targets[-1]["right"]["orientation_quat"]).magnitude(), 0.3)


def test_adjust_ramps_offset_and_keeps_vla_gripper(controller):
    env, actions = controller
    act(actions, env, "vla_execute", step=1)
    assert "1..5" in act(actions, env, "vla_execute", step=8, adjust=dict(left=dict(delta_m=[0, 0, 0.04])),
                         review=review("failed"))
    act(actions, env, "vla_execute", step=4, adjust=dict(left=dict(delta_m=[0, 0, 0.04])), review=review("failed"))
    assert env.sources[-4:] == ["vla_adjust"] * 4
    poses = [dict(left=dict(position_m=[0, 0, 1.0], orientation_quat=[0, 0, 0, 1], gripper=0.3),
                  right=dict(position_m=[0, 0, 1.0], orientation_quat=[0, 0, 0, 1], gripper=0.7))] * 4
    offsets = {arm: dict(delta_m=np.array([0, 0, 0.04 if arm == "left" else 0.0]), delta_axis_angle=np.zeros(3),
                         gripper="keep") for arm in ("left", "right")}
    targets = adjusted_targets(poses, 4, offsets)
    assert np.allclose([t["left"]["position_m"][2] for t in targets], [1.01, 1.02, 1.03, 1.04])
    assert [t["left"]["gripper"] for t in targets] == [0.3] * 4


def test_chunk_uses_one_atomic_infer_request(tmp_path):
    class Response:
        def __init__(self, actions):
            self.payload = {"actions": actions}

    class Inner:
        def __init__(self):
            self.observations = []

        async def infer(self, observation, **_ids):
            self.observations.append(observation)
            return Response(FakeClient().call("get_action"))

    class AtomicClient:
        trial_id, action_case_id, repeat_index, _step = "t", "c", None, 0

        def __init__(self):
            self._client = Inner()

        def _run(self, coroutine):
            import asyncio
            return asyncio.run(coroutine)

        def call(self, *args, **kwargs):
            raise AssertionError("split update_obs/get_action calls must not be used")

    env = FakeEnv(tmp_path)
    env.policy_client = AtomicClient()
    executor = IsaacVLAExecutor(env)
    executor.propose()
    assert executor.chunk.shape == (50, 14) and len(env.policy_client._client.observations) == 1
    assert env.policy_client._step == 1


def test_episode_end(tmp_path):
    env = FakeEnv(tmp_path, step_limit=3)
    actions = IsaacActionController(env, vla_executor=IsaacVLAExecutor(env))
    actions.start()
    text = act(actions, env, "vla_execute", step=10)
    assert text.startswith("VLA execution finished: goal_reached, steps=3.")
    assert json.loads(text.split("\n", 1)[1])["vla_preview"] is None
    assert act(actions, env, "vla_execute", step=1).startswith("Failed: the RoboDojo episode has ended")


@pytest.mark.skipif(not URDF.exists(), reason="RoboDojo assets not available")
def test_geometric_jacobian_matches_finite_differences():
    chain = ArmChain(str(URDF), [f"joint{i}" for i in range(1, 7)], "base_link", "link6")
    q = np.array([0.2, 0.5, -0.4, 0.3, -0.2, 0.1])
    tip, jacobian = chain.forward(q)
    for i in range(6):
        shifted = q.copy()
        shifted[i] += 1e-6
        moved = chain.forward(shifted)[0]
        assert np.allclose((moved[:3, 3] - tip[:3, 3]) / 1e-6, jacobian[:3, i], atol=1e-4)
        rotation = Rotation.from_matrix(moved[:3, :3] @ tip[:3, :3].T).as_rotvec() / 1e-6
        assert np.allclose(rotation, jacobian[3:, i], atol=1e-4)


def test_compaction_keeps_latest_images_and_results():
    messages = []
    for i in range(4):
        messages.append({"role": "tool", "name": "execute_robot_action", "content": f"summary {i}\n{{}}"})
        messages.append({"role": "user", "content": [{"type": "text", "text": ContextBuilder.OBSERVATION_TAG},
                                                     {"type": "image_url", "image_url": {"url": "x"}}]})
    ContextBuilder.compact_history(messages, max_image_turns=2, full_action_results=1)
    images = [m for m in messages if ContextBuilder.is_observation_message(m)]
    assert len(images) == 2 and messages[-1] is images[-1]
    tools = [m["content"] for m in messages if m["role"] == "tool"]
    assert tools[-1] == "summary 3\n{}" and tools[0].startswith("summary 0 [older")


def test_attach_images_from_observation(tmp_path):
    image = tmp_path / "cam_high_preview.jpg"
    image.write_bytes(b"\xff\xd8jpeg")
    text = "summary line\n" + json.dumps({"images": [{"camera": "cam_high", "path": str(image)}]})
    parts = EmbodiedActionTool._attach_images(text)
    assert parts[0]["text"] == text and parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert EmbodiedActionTool._attach_images("Failed: rejected") == "Failed: rejected"


def test_read_file_returns_image_and_region_crop(tmp_path):
    import asyncio

    from PIL import Image

    from Emerge.agent.tools.filesystem import ReadFileTool

    Image.new("RGB", (640, 480), (10, 20, 30)).save(tmp_path / "cam.png")
    tool = ReadFileTool(workspace=tmp_path)
    full = asyncio.run(tool.execute(path="cam.png"))
    assert full[0]["text"].startswith("Image cam.png: 640x480") and full[1]["type"] == "image_url"
    crop = asyncio.run(tool.execute(path="cam.png", region=[100, 100, 200, 180]))
    assert "region [100, 100, 200, 180]" in crop[0]["text"] and "enlarged" in crop[0]["text"]
    assert asyncio.run(tool.execute(path="cam.png", region=[5, 5, 5, 9])).startswith("Error")
    text, images = ContextBuilder.split_tool_result(crop)
    assert len(images) == 1 and "region" in text


def test_responses_input_replays_reasoning_with_unique_ids():
    from Emerge.providers.custom_provider import _responses_input

    reasoning = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc"}
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [{"type": "text", "text": "go"}, {"type": "image_url", "image_url": {"url": "data:x"}}]},
        {"role": "assistant", "content": None, "thinking_blocks": [reasoning],
         "tool_calls": [{"id": "call_a|fc_a", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_a|fc_a", "name": "f", "content": "ok"},
        {"role": "assistant", "content": "done", "tool_calls": [
            {"id": "call_b", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
    ]
    instructions, items = _responses_input(messages)
    assert instructions == "sys"
    assert [i.get("type", "message") for i in items] == ["message", "reasoning", "function_call", "function_call_output",
                                          "message", "function_call"]
    assert items[1]["encrypted_content"] == "enc" and items[0]["content"][1]["type"] == "input_image"
    assert items[2]["id"] == "fc_a" and items[3]["call_id"] == "call_a" and items[5]["id"] == "fc_4_0"


def test_token_budget_compacts_oldest_first_to_target():
    messages = [{"role": "system", "content": "s" * 4000}]
    for i in range(10):
        messages.append({"role": "tool", "name": "execute_robot_action", "content": f"summary {i}\n" + "x" * 40000})
        messages.append({"role": "user", "content": [{"type": "text", "text": ContextBuilder.OBSERVATION_TAG},
                                                     *[{"type": "image_url", "image_url": {"url": "u"}}] * 3]})
    assert ContextBuilder.estimate_tokens(messages) > 100_000
    ContextBuilder.compact_history(messages, max_image_turns=None, full_action_results=None, token_budget=100_000)
    assert ContextBuilder.estimate_tokens(messages) <= 70_000
    assert ContextBuilder.is_observation_message(messages[-1]) and "\n" in messages[-2]["content"]
    assert not ContextBuilder.is_observation_message(messages[2]) and "[older details omitted]" in messages[1]["content"]
    before = [m["content"] for m in messages]
    ContextBuilder.compact_history(messages, max_image_turns=None, full_action_results=None, token_budget=100_000)
    assert [m["content"] for m in messages] == before  # under budget: unchanged, prefix stays stable


def test_image_budget_drops_oldest_in_one_batch():
    messages = []
    for i in range(17):
        messages.append({"role": "tool", "name": "execute_robot_action", "content": f"summary {i}\n{{}}"})
        messages.append({"role": "user", "content": [{"type": "text", "text": ContextBuilder.OBSERVATION_TAG},
                                                     *[{"type": "image_url", "image_url": {"url": "u"}}] * 3]})
    count = lambda: sum(1 for m in messages if isinstance(m["content"], list)
                        for p in m["content"] if p.get("type") == "image_url")
    ContextBuilder.compact_history(messages, max_image_turns=None, full_action_results=None, image_budget=45)
    assert 18 <= count() <= 22 and ContextBuilder.is_observation_message(messages[-1])
    before = [m["content"] for m in messages]
    messages.append({"role": "user", "content": [{"type": "text", "text": ContextBuilder.OBSERVATION_TAG},
                                                 *[{"type": "image_url", "image_url": {"url": "u"}}] * 3]})
    ContextBuilder.compact_history(messages, max_image_turns=None, full_action_results=None, image_budget=45)
    assert [m["content"] for m in messages[:-1]] == before  # under budget: prefix unchanged


def test_request_body_is_reencoded_only_above_limit(monkeypatch):
    import base64
    from io import BytesIO

    from PIL import Image

    import Emerge.providers.custom_provider as provider

    buffer = BytesIO()
    Image.effect_noise((64, 64), 80).convert("RGB").save(buffer, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    items = [{"role": "user", "content": [{"type": "input_image", "image_url": url}] * 4}]
    assert provider._fit_request_body(items) is items
    monkeypatch.setattr(provider, "_MAX_REQUEST_BYTES", len(url) * 2)
    fitted = provider._fit_request_body(items)
    assert all(part["image_url"].startswith("data:image/jpeg") for part in fitted[0]["content"])


def test_grasp_center_rotates_with_measured_link6():
    k = FakeKinematics()
    pose = dict(position_m=[.3, -.2, .8], orientation_quat=Rotation.from_euler('z', 90, degrees=True).as_quat())
    assert np.allclose(k.grasp_center('left', pose), [.3, -.055, .8])
    pose['orientation_quat'] = Rotation.from_euler('y', 90, degrees=True).as_quat()
    assert np.allclose(k.grasp_center('right', pose), [.3, -.2, .655])


def test_overlay_projects_grasp_center_and_marks_first_row_closure():
    # Camera center at x=1 in the environment. The grasp point is on its optical axis.
    image = np.zeros((360, 480, 3), np.uint8)
    current = {a: dict(grasp_center_m=[1, 0, 2], gripper=1.) for a in ('left', 'right')}
    poses = [{a: dict(grasp_center_m=[1+i*.01, 0, 2], gripper=0.) for a in current} for i in range(1,51)]
    view = np.eye(4); view[0,3] = -1
    canvas, marks = candidate_overlay(image, current, poses, np.array([[200,0,240],[0,200,180],[0,0,1]]), view)
    pixels = np.asarray(canvas)
    assert pixels[180,240].any() and pixels[180,255].any()
    assert canvas.size == (480,360) and not image.any()
    assert marks['left'][1]['event'] == 'C' and marks['left'][1]['step'] == 1
    assert marks['left'][-1]['center_m'] == [1.5,0.,2.]
