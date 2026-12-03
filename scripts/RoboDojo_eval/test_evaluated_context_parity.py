"""The request renderer is compared against the completed RoboDojo source."""

import types
from copy import deepcopy
from pathlib import Path

from Emerge.agent.context import ContextBuilder
from scripts.RoboDojo_eval.test_bounded_context import exchange, execute, observation, prepare


def baseline():
    root = Path(__file__).resolve().parents[2]
    source = (root / "tests/fixtures/evaluated_robodojo/context.py").read_text(encoding="utf-8")
    module = types.ModuleType("evaluated_context")
    exec(compile(source, "evaluated_context.py", "exec"), module.__dict__)
    return module.ContextBuilder


def test_native_messages_images_and_reasoning_match_evaluated_renderer(tmp_path):
    options = {"enabled": True, "compact_at": 9000, "token_target": 7000, "token_limit": 18000}
    old = baseline()(tmp_path, context_view=options)
    new = ContextBuilder(tmp_path, context_view=options)
    messages = [{"role": "system", "content": "rules"}, {"role": "user", "content": "task"}]
    exchange(messages, "observe", {}, observation(0), images=True)

    def compare():
        original = deepcopy(messages)
        assert new.build_model_input(messages, tools=[]) == old.request_view(messages, tools=[])
        assert messages == original

    compare()
    for step in range(0, 180, 15):
        prepare(messages, step)
        compare()
        execute(messages, step)
        compare()
        for i in range(5):
            exchange(messages, "read_file", {"path": "NOTES.md"}, "notes " + str(i))
            compare()
