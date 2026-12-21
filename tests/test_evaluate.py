import json
from pathlib import Path
import queue
from types import SimpleNamespace
from unittest.mock import Mock

from scripts import evaluate


def test_relative_output_is_shared_by_serve_and_harness(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = SimpleNamespace(output=Path("runs"), levels=Path("levels"), python="python", model="test",
                           harness="codex", effort="medium", budgets={"basic": 10})
    (args.output / "logs").mkdir(parents=True)
    slots = queue.Queue()
    slots.put((0, 9000))
    episode = tmp_path / "runs" / "basic" / "test-r1"

    def start_serve(command, *, cwd, stdout, **kwargs):
        output = cwd / command[command.index("--output") + 1]
        assert output == episode
        output.mkdir(parents=True)
        verdict = {"solved": True, "tool_calls": 3, "sim_time_s": 1.5}
        (output / "verdict.json").write_text(json.dumps(verdict))
        print("ROBOT_API_READY", file=stdout, flush=True)
        return Mock()

    def run_harness(command, *, cwd, **kwargs):
        output = cwd / command[command.index("--output") + 1]
        assert output == episode
        (output / "metrics.json").write_text("{}")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(evaluate.subprocess, "Popen", start_serve)
    monkeypatch.setattr(evaluate.subprocess, "run", run_harness)
    record = evaluate.play(args, "basic", 1, slots)
    assert record["solved"] and record["tool_calls"] == 3
    assert slots.get_nowait() == (0, 9000)
