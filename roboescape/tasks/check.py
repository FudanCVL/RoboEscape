"""Check symbolic levels: solvability, reference plan and structure metrics.

    python -m roboescape.tasks.check data/levels/easy/<level>.yaml --output runs/check
"""

import argparse
import json
from pathlib import Path

from roboescape.tasks import information, metrics
from roboescape.tasks.schema import load_atoms, load_level
from roboescape.tasks.solver import World, solve

ATOMS = Path(__file__).with_name("atoms")


def describe(world, action, room):
    if action[0] == "move":
        return f"move   {action[1]} -> {action[2]}"
    if action[0] == "pick":
        return f"pick   {action[1]:<16} ({room})"
    return f"atom   {action[1]:<16} ({room})"


def check(path, atoms, limit):
    level = load_level(path, atoms)
    world = World(level)
    result = solve(level, limit)
    report = {"level": level.id, "file": str(path), "status": result.status, "explored": result.explored}
    print(f"{level.id}: {result.status}（搜索 {result.explored} 个状态）")
    if result.status != "solvable":
        report["explanation"] = result.explanation
        print("\n".join("  " + line for line in result.explanation))
        return report
    steps = metrics.replay(world, result.plan)
    m = metrics.compute(world, result.plan)
    report["plan"] = [{"action": list(s["action"]), "room": s["room"]} for s in steps]
    report["metrics"] = m
    report["information"] = info = information.compute(level, atoms)
    report["public"] = stuck = information.public(level, atoms, result.plan)
    print(f"参考解（{len(steps)} 步）：")
    for k, s in enumerate(steps, 1):
        print(f"  {k:>2} {describe(world, s['action'], s['room'])}")
    print("指标：" + "  ".join(f"{k}={m[k]}" for k in "LDWRHMEX") + f"  A={info['A']}  T={info['T']}")
    print("公开接口回放：" + ("通过" if stuck is None else f"卡在 {stuck}"))
    print("障碍候选数：" + "  ".join(f"{n}({info['hints'][n]})={c}" for n, c in info["candidates"].items()))
    if m["unused"]:
        print("参考解未用的实例：" + ", ".join(m["unused"]))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("levels", nargs="+", type=Path)
    parser.add_argument("--atoms", type=Path, default=ATOMS)
    parser.add_argument("--output", type=Path, help="new directory for JSON reports")
    parser.add_argument("--limit", type=int, default=500_000, help="maximum states to explore")
    args = parser.parse_args()
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    atoms = load_atoms(args.atoms)
    for path in args.levels:
        try:
            report = check(path, atoms, args.limit)
        except ValueError as error:
            report = {"file": str(path), "status": "invalid", "error": str(error)}
            print(f"{path}: invalid\n  {error}")
        print()
        if args.output:
            (args.output / f"{path.stem}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
