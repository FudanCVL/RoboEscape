"""Run the reference controller on procedurally built levels in Isaac and judge them with the bridge.

Each level is solved symbolically, its plan executed by roboescape.oracles.procedural on
the mobile Panda, and judged solved when the bridge's symbolic state satisfies the goal.
Writes <output>/<level>.json (step log, failure with its step and skill) and, for a
shard, <output>/verdict-<shard>.json; with --video also <output>/<level>.mp4 (overview beside the
robot's left, right and wrist cameras).

OMNI_KIT_ACCEPT_EULA=YES python -m scripts.procedural_oracle data/levels/basic --output runs/oracle01 --shard 0/8
"""

import argparse
import json
from pathlib import Path

from roboescape import FRANKA, gpu_slot


def run_level(path, atoms, args):
    from isaacsim.core.utils.stage import create_new_stage

    from roboescape.oracles.procedural import ProceduralOracle
    from roboescape.procedural_room import ProceduralRoom
    from roboescape.robots.common import IKFailure
    from roboescape.scenes.procedural import LayoutError
    from isaacsim.core.api import World
    from roboescape.tasks.schema import load_level
    from roboescape.tasks.solver import solve

    create_new_stage()
    level = load_level(path, atoms)
    plan = solve(level).plan
    try:
        room = ProceduralRoom(args.asset, level, atoms)
    except LayoutError as failure:   # a generator-side rejection, reported apart from oracle failures
        World.clear_instance()
        return {"level": level.id, "solved": False, "unbuildable": str(failure), "sim_time_s": 0.0,
                "plan_steps": len(plan), "steps_done": 0, "failed_atom": None, "phase": "layout", "error": str(failure)}
    oracle = ProceduralOracle(room, plan)
    plan = oracle.plan
    if args.video:
        from roboescape.recording import Recorder
        recorder = Recorder(room, args.output / f"{level.id}.mp4")
    state = room.state()
    log, trace, error, solved_at, last = [], [], None, None, None
    try:
        while not oracle.finished and state["time_s"] < args.seconds:
            state = room.step(*oracle.action(state))
            if args.video:
                recorder.frame()
            if solved_at is None and room.bridge.solved(state["symbolic"]):
                solved_at = state["time_s"]
            mark = (oracle.step_index, oracle.phase)
            if len(trace) * 1.0 <= state["time_s"]:
                trace.append([round(v, 3) for v in state["base_position"][:2] + [state["base_yaw_rad"]] + state["eef_position"]])
            if mark != last:
                log.append({"time_s": round(state["time_s"], 2), "step": oracle.step_index,
                            "action": list(plan[oracle.step_index]), "phase": oracle.phase,
                            "base": [round(v, 3) for v in state["base_position"][:2]],
                            "eef": [round(v, 3) for v in state["eef_position"]],
                            "items": {n: [round(float(v), 3) for v in room.body(n)[0]] for n in room.portables},
                            "joints": {j.rsplit("/", 1)[1]: round(v, 3) for j, v in state["joints"].items() if "Key" not in j}})
                last = mark
    except (RuntimeError, IKFailure) as failure:
        error = f"{type(failure).__name__}: {failure}"
    failed_step = None if solved_at is not None else oracle.step_index
    result = {"level": level.id, "robot": "PandaOmron", "base_control": "planar_xy_yaw",
              "camera_order": [camera[0] for camera in room.robot.cameras],
              "solved": solved_at is not None, "solved_at_s": solved_at,
              "sim_time_s": state["time_s"], "plan_steps": len(plan), "steps_done": oracle.step_index,
              "failed_step": failed_step, "failed_action": list(plan[failed_step]) if failed_step is not None else None,
              "failed_atom": (oracle.instances[plan[failed_step][1]].atom
                              if failed_step is not None and plan[failed_step][0] == "atom" else
                              plan[failed_step][0] if failed_step is not None else None),
              "phase": oracle.phase, "error": error, "fired": state["fired"], "turns": state["turns"],
              "entries": room.bridge.entries,
              "plan": [list(s) for s in plan], "log": log,
              "trace": trace}  # per second: base x, y, yaw, fingertip x, y, z
    if args.video:
        recorder.close()
    room.world.clear_instance()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("levels", type=Path, help="directory of level YAML files")
    parser.add_argument("--asset", type=Path, default=FRANKA, help="Franka Panda USD")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard", default="0/1", help="i/n: run every n-th level starting at i")
    parser.add_argument("--only", nargs="*", default=[], help="level ids to run")
    parser.add_argument("--seconds", type=float, default=1500.0, help="simulated time limit per level")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--video", action="store_true", help="render <level>.mp4 (several times slower)")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    index, count = map(int, args.shard.split("/"))
    paths = sorted(args.levels.glob("*.yaml"))
    if args.only:
        paths = [p for p in paths if p.stem in args.only]
    paths = paths[index::count]
    from isaacsim import SimulationApp

    gpu_slot.hold(args.gpu)
    app = SimulationApp({"headless": True, "multi_gpu": False, "active_gpu": args.gpu, "physics_gpu": args.gpu,
                         "renderer": "RaytracedLighting", "limit_cpu_threads": 16})
    from roboescape.tasks.check import ATOMS
    from roboescape.tasks.schema import load_atoms

    atoms = load_atoms(ATOMS)
    rows = []
    for path in paths:
        result = run_level(path, atoms, args)
        (args.output / f"{result['level']}.json").write_text(json.dumps(result, indent=1))
        print(("SOLVED " if result["solved"] else "FAILED ") + result["level"],
              result["failed_atom"], result["phase"], result["error"], flush=True)
        rows.append({k: result[k] for k in ("level", "solved", "sim_time_s", "plan_steps", "steps_done",
                                             "failed_atom", "phase", "error")})
    (args.output / f"verdict-{index}.json").write_text(json.dumps({"levels": rows}, indent=1))
    app.close()


if __name__ == "__main__":
    main()
