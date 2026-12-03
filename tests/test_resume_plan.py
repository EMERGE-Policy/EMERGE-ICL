"""Resuming a subset must keep the experiment's original case denominator."""

import json

from scripts.RoboDojo_eval import eval_robodojo_agent as evaluator


def test_resume_only_filters_dispatch_without_replacing_saved_plan(tmp_path, monkeypatch):
    cases = [{"case_id": name, "task": name, "runtime_task": name} for name in ["a", "b"]]
    source = tmp_path / "source-cases.json"
    source.write_text(json.dumps({"cases": cases}))
    output = tmp_path / "run"
    output.mkdir()
    saved = output / "cases.json"
    saved.write_text(json.dumps({"cases": cases}))
    original = saved.read_bytes()
    (output / "experiment.json").write_text(json.dumps({"run_id": "run", "cases": 2}))
    config = tmp_path / "private.json"
    config.write_text(json.dumps({"providers": {}}))
    profile = tmp_path / "agent.json"
    profile.write_text(json.dumps({"agents": {"defaults": {}}}))
    driver = tmp_path / "driver.json"
    driver.write_text("{}")
    args = evaluator._build_parser().parse_args(
        [
            "--cases",
            str(source),
            "--output-dir",
            str(output),
            "--only",
            "b",
            "--agent-config",
            str(config),
            "--agent-overrides",
            str(profile),
            "--driver-config",
            str(driver),
        ]
    )
    monkeypatch.setattr(
        evaluator, "_build_parser", lambda: type("Parser", (), {"parse_args": lambda self: args})()
    )
    monkeypatch.setattr(evaluator, "_robodojo_commit", lambda root: evaluator.ROBODOJO_COMMIT)
    monkeypatch.setattr(evaluator, "_install_evaluation_shutdown_handlers", lambda: None)
    dispatched = []

    def no_execution(cases, run, workers):
        dispatched.extend(case["case_id"] for case in cases)
        return iter(())

    monkeypatch.setattr(evaluator, "_case_results", no_execution)
    assert evaluator.main() == 0
    assert dispatched == ["b"]
    assert json.loads(saved.read_text())["cases"] == cases
    assert saved.read_bytes() == original
    assert json.loads((output / "experiment.json").read_text())["cases"] == 2
