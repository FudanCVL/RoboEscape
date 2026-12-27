"""Score evaluation attempts and print the paper's main table (escape rate and mean progress per tier, median robot
and shell calls, mean output tokens).

    python -m scripts.analyze data            # the released attempts (huggingface.co/FudanCVL/RoboEscape)
    python -m scripts.analyze data --runs runs/basic-gpt   # attempts from scripts.evaluate, on the released levels

<data> holds levels/<tier>/<level>.yaml and, for the released attempts, episodes/index.jsonl with the attempts under
episodes/<tier>/<level>/<model>/. An attempt's progress is 1 for an escape, 0 when no escape remains from its final
symbolic state, and otherwise 1 minus the shortest remaining escape over the reference plan's length, in actions.
"""

import argparse
from collections import deque
import json
from pathlib import Path
import statistics

from roboescape.tasks.check import ATOMS
from roboescape.tasks.schema import load_atoms, load_level
from roboescape.tasks.solver import World, solve

TIERS = ("basic", "easy", "medium", "hard", "pro")


def shortest(world, start, limit=3_000_000):
    """Shortest action sequence from ``start`` to the goal; None when unreachable."""
    parent, queue = {start: None}, deque([start])
    while queue:
        state = queue.popleft()
        if world.holds(state, world.level.goal):
            path = []
            while parent[state]:
                state, action = parent[state]
                path.append(action)
            return path[::-1]
        for action, new in world.successors(state):
            if new not in parent:
                assert len(parent) < limit, "search limit"
                parent[new] = (state, action)
                queue.append(new)
    return None


def progress(level, plan, verdict):
    if verdict["solved"]:
        return 1.0
    # A lockable the robot unlocked but whose leaf swung shut drops its open fact, and the solver has no action to
    # reopen an unlocked leaf; physically the robot pushes or pulls it open again, so count it open.
    facts = {tuple(f) for f in verdict["symbolic"]}
    facts |= {("open", n) for n, o in level.objects.items() if o["type"] == "lockable" and ("locked", n) not in facts}
    reachable = World(level, knowledge=False)
    if shortest(reachable, reachable.settle(frozenset(facts))) is None:
        return 0.0
    # the distance follows the planner's rule that a code is typed only once exposed; a clue whose display lapsed and
    # cannot show again counts as read
    world = World(level)
    left = shortest(world, world.settle(frozenset(facts)))
    if left is None:
        codes = {f for i in level.instances for f in i.add if f[0] == "exposed"}
        left = shortest(world, world.settle(frozenset(facts) | codes))
    return max(0.0, 1 - len(left) / len(plan))


def output_tokens(episode, metrics):
    if "token_usage" in metrics:      # Codex: the thread's running total
        return metrics["token_usage"]["total"]["outputTokens"]
    if "agy_exit_code" in metrics:    # Antigravity: one result event per agy process
        return sum(json.loads(line)["result"]["usage"]["output_tokens"] for line in (episode / "agy-stream.jsonl").open()
                   if json.loads(line)["event"] == "result")
    return metrics["result"]["usage"]["output_tokens"]   # Claude Code


def attempts(args):
    if args.runs:
        for verdict in sorted(args.runs.glob("*/*-r*/verdict.json")):
            episode = verdict.parent
            yield episode, episode.parent.name, episode.name.rsplit("-r", 1)[0]
    else:
        for line in (args.data / "episodes/index.jsonl").open():
            row = json.loads(line)
            yield args.data / row["path"], row["level"], row["model"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path, help="released data directory")
    parser.add_argument("--runs", type=Path, help="score these scripts.evaluate outputs instead of the released attempts")
    args = parser.parse_args()
    atoms = load_atoms(ATOMS)
    tiers = {p.stem: p.parent.name for p in (args.data / "levels").glob("*/*.yaml")}
    levels, plans, rows = {}, {}, []
    for episode, name, model in attempts(args):
        if name not in levels:
            levels[name] = load_level(args.data / "levels" / tiers[name] / f"{name}.yaml", atoms)
            plans[name] = solve(levels[name]).plan
        verdict = json.loads((episode / "verdict.json").read_text())
        metrics = json.loads((episode / "metrics.json").read_text())
        rows.append({"model": model, "tier": tiers[name], "escaped": verdict["solved"],
                     "progress": progress(levels[name], plans[name], verdict), "robot_calls": verdict["tool_calls"],
                     "shell_calls": metrics["shell_calls"], "output_tokens": output_tokens(episode, metrics)})
    print("| Model | " + " | ".join(t.capitalize() for t in TIERS) + " | Multi-room | Robot calls | Shell calls | Output tokens |")
    print("|---" * (len(TIERS) + 5) + "|")
    for model in sorted({r["model"] for r in rows}):
        mine = [r for r in rows if r["model"] == model]
        cells = []
        for group in [[r for r in mine if r["tier"] == t] for t in TIERS] + [[r for r in mine if r["tier"] != "basic"]]:
            cells.append(f"{100 * statistics.mean(r['escaped'] for r in group):.0f} "
                         f"({100 * statistics.mean(r['progress'] for r in group):.0f}), n={len(group)}" if group else "--")
        # the cost columns cover the multi-room levels when the model played all four multi-room tiers, else Basic
        main = [r for r in mine if r["tier"] != "basic"]
        group = main if {r["tier"] for r in main} == set(TIERS[1:]) else [r for r in mine if r["tier"] == "basic"]
        cells += [f"{statistics.median(r['robot_calls'] for r in group):.0f}",
                  f"{statistics.median(r['shell_calls'] for r in group):.0f}",
                  f"{statistics.mean(r['output_tokens'] for r in group) / 1000:.0f}K"] if group else ["--"] * 3
        print(f"| {model} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
