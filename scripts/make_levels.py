"""Level pipeline: generate symbolic levels, keep those that build as Isaac scenes, replay in text, pass an LLM review
and are solved by the reference controller in Isaac.

    OPENAI_API_KEY=... python -m scripts.make_levels --output runs/batch-a --gpus 0 1 2 3 \
        --count 40 --rooms 6 --loops 1 --spread 2 --seed 41

Stages, each writing under <output>:
1. generate/       roboescape.tasks.generate with the given knobs (default atoms: every atom with a physical template,
                   i.e. not marked unsupported); with --levels DIR the levels there (e.g. designed ones) instead;
2. capacity        every part has a template, each room has enough far-wall slots for its parts, and the plan never
                   carries more than the basket holds;
3. text replay     the solver's plan replayed through the text interface must reach the goal;
4. review/         scripts.review_levels (gpt-6.2-astra) judges clue sufficiency and coherence; passed levels go to reviewed/;
5. staging/        scripts.stage_levels (gpt-6.2-astra) stages every room; staging/levels/ holds the levels whose staging
                   builds (props and dressing included) on an in-memory USD stage;
6. verify/         scripts.verify_levels runs the reference controller in Isaac Sim, one process per GPU;
7. levels/         the levels solved there; summary.json lists every level with the stage it stopped at and the
                   wall time of each stage.
"""

import argparse
from itertools import permutations
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from roboescape.scenes.procedural import (CONTROLS, SLOTS, LayoutError, anchor_requests, beside_door, door_sides, far_doors,
                                          slot_errors)
from roboescape.tasks.check import ATOMS
from roboescape.tasks.schema import load_atoms, load_level
from roboescape.tasks.solver import World, solve
from roboescape.tasks.textenv import TextEnv

CARRY = 3   # the basket holds three items, 11 cm apart (oracles.procedural.free_slot)
PHYSICAL = ",".join(name for name, atom in load_atoms(ATOMS).items() if atom.physical)   # unsupported atoms are left out


def replays(level, atoms):
    """Whether the solver's plan, typed as text commands, escapes."""
    env = TextEnv(level, atoms)
    for step in solve(level).plan:
        if not env.step(env.command(step)).startswith("成功"):
            return False
    return env.done()


def check_capacity(level):
    """The level can be staged: every bar's door is in its room's far wall, each room's parts have some far-wall
    slot assignment that keeps the rules (the staging model only picks among those), and the plan fits the basket."""
    beside = beside_door(level, door_sides(level))
    for inst in level.instances:
        if inst.atom in CONTROLS and CONTROLS[inst.atom][0] == "bar" and not beside.get(dict(inst.bind)[CONTROLS[inst.atom][1]]):
            raise LayoutError(f"{inst.id}: a bar needs its door in its room's far wall")
    far = far_doors(level)
    for room, requests in anchor_requests(level).items():
        names = [name for name, _, _ in requests]
        if not any(not slot_errors(room, requests, dict(zip(names, p)), far) for p in permutations(SLOTS, len(names))):
            raise LayoutError(f"room {room}: no far-wall slot assignment fits its parts {names}")
    world, state = World(level), level.initial
    for action in solve(level).plan:
        state = next(new for a, new in world.successors(state) if a == action)
        if sum(lit[0] == "holding" for lit in state) > CARRY:
            raise LayoutError(f"the plan carries more than {CARRY} items at once")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument("--levels", type=Path, help="directory of ready levels to take instead of generating")
    parser.add_argument("--atoms", default=PHYSICAL)
    parser.add_argument("--reviewer", default="gpt-6.2-astra")
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0], help="GPUs for the physical verification")
    parser.add_argument("--python", default="python", help="Python interpreter with Isaac Sim 5.1")
    args, knobs = parser.parse_known_args()   # the rest goes to roboescape.tasks.generate
    args.output.mkdir(parents=True, exist_ok=False)
    seconds, start = {}, time.monotonic()
    if args.levels:
        sources = args.levels
    else:
        generated = args.output / "generate"
        subprocess.run([sys.executable, "-m", "roboescape.tasks.generate", "--output", str(generated), "--atoms", args.atoms,
                        *knobs], check=True)
        sources = generated / "levels"
    seconds["generate"], start = time.monotonic() - start, time.monotonic()
    atoms = load_atoms(ATOMS)
    staged, results = args.output / "staged", {}
    staged.mkdir()
    for path in sorted(sources.glob("*.yaml")):
        level = load_level(path, atoms)
        try:
            check_capacity(level)
        except LayoutError as error:
            results[level.id] = {"stage": "capacity", "reason": str(error)}
            continue
        if not replays(level, atoms):
            results[level.id] = {"stage": "replay"}
            continue
        shutil.copy(path, staged / path.name)
        results[level.id] = {"stage": "review"}
    seconds["capacity_replay"], start = time.monotonic() - start, time.monotonic()
    review = args.output / "review"
    subprocess.run([sys.executable, "-m", "scripts.review_levels", str(staged), "--model", args.reviewer,
                    "--output", str(review), "--jobs", str(args.jobs)], check=True)
    seconds["review"], start = time.monotonic() - start, time.monotonic()
    reviewed = args.output / "reviewed"
    reviewed.mkdir()
    for verdict in json.loads((review / "summary.json").read_text())["results"]:
        if verdict["passed"]:
            shutil.copy(staged / f"{verdict['level']}.yaml", reviewed / f"{verdict['level']}.yaml")
            results[verdict["level"]] = {"stage": "verify", "difficulty": verdict["difficulty"], "fun": verdict["fun"]}
        else:
            results[verdict["level"]] |= {"difficulty": verdict["difficulty"], "issues": verdict["issues"]}
    staging = args.output / "staging"
    subprocess.run([sys.executable, "-m", "scripts.stage_levels", str(reviewed), "--model", args.reviewer,
                    "--output", str(staging), "--jobs", str(args.jobs)], check=True)
    seconds["staging"], start = time.monotonic() - start, time.monotonic()
    for level, error in json.loads((staging / "summary.json").read_text())["failed"].items():
        results[level] = {"stage": "staging", "reason": error}
    subprocess.run([sys.executable, "-m", "scripts.verify_levels", str(staging / "levels"), "--output", str(args.output / "verify"),
                    "--python", args.python, "--gpus", *map(str, args.gpus)], check=True)
    seconds["verify"] = time.monotonic() - start
    verified = json.loads((args.output / "verify" / "summary.json").read_text())
    accepted = args.output / "levels"
    accepted.mkdir()
    for level in verified["solved"]:
        shutil.copy(staging / "levels" / f"{level}.yaml", accepted / f"{level}.yaml")
        results[level]["stage"] = "accepted"
    for level, failure in verified["failed"].items():
        results[level]["oracle"] = failure
    stages = [r["stage"] for r in results.values()]
    summary = {"knobs": knobs, "atoms": args.atoms.split(","), "reviewer": args.reviewer, "seconds": {k: round(v, 1) for k, v in seconds.items()},
               "counts": {s: stages.count(s) for s in ("capacity", "replay", "review", "staging", "verify", "accepted")}, "levels": results}
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary["counts"]))


if __name__ == "__main__":
    main()
