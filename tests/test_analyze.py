import json
import sys

from scripts import analyze

HALL = """
rooms: [R1, R2, outside]
layout: {R1: [0, 0], R2: [0, 1], outside: [0, 2]}
connections:
  - {from: R1, to: R2, via: null}
  - {from: R2, to: outside, via: null}
objects: {}
instances: []
initial: [[in, robot, R1]]
goal: [in, robot, outside]
"""


def test_partial_runs_keep_scores_and_other_models_costs(tmp_path, monkeypatch, capsys):
    # Use the same two-step walk in each tier to isolate the cost selection.
    for tier in analyze.TIERS:
        folder = tmp_path / "levels" / tier
        folder.mkdir(parents=True)
        (folder / f"{tier}.yaml").write_text(f"id: {tier}\n{HALL}")

    def attempt(model, tier, calls, tokens, solved=True):
        episode = tmp_path / "runs" / tier / f"{model}-r1"
        episode.mkdir(parents=True)
        facts = [["in", "robot", "outside" if solved else "R2"]]
        verdict = {"solved": solved, "tool_calls": calls, "symbolic": facts}
        usage = {"output_tokens": tokens}
        metrics = {"shell_calls": calls + 1, "result": {"usage": usage}}
        (episode / "verdict.json").write_text(json.dumps(verdict))
        (episode / "metrics.json").write_text(json.dumps(metrics))

    attempt("partial", "easy", 7, 6000, solved=False)
    attempt("with-basic", "basic", 3, 8000)
    attempt("with-basic", "easy", 12, 4000)
    attempt("with-full-set", "basic", 90, 50000)
    costs = [(2, 11000), (4, 4000), (6, 1000), (12, 20000)]
    for tier, (calls, tokens) in zip(analyze.TIERS[1:], costs, strict=True):
        attempt("with-full-set", tier, calls, tokens)

    args = ["analyze", str(tmp_path), "--runs", str(tmp_path / "runs")]
    monkeypatch.setattr(sys, "argv", args)
    analyze.main()
    lines = capsys.readouterr().out.splitlines()[2:]
    partial, mixed, full = [line.strip("| ").split(" | ") for line in lines]
    assert partial[:3] == ["partial", "--", "0 (50), n=1"]
    assert partial[6:] == ["0 (50), n=1", "--", "--", "--"]
    assert mixed[-3:] == ["3", "4", "8K"]  # Basic only
    assert full[-3:] == ["5", "6", "9K"]  # All four multi-room tiers, excluding Basic
