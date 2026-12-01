"""Isaac settle check of procedurally built levels: build each level, let physics run, check nothing moved.

Every portable object must stay within 2 cm of its spawn pose and every hinged/sliding part
must stay closed (locked doors and cabinets cannot be knocked open by contact). Optionally
renders a top-down overview. Writes <output>/<level>.json and <output>/verdict.json.

OMNI_KIT_ACCEPT_EULA=YES python -m scripts.procedural_settle data/levels/basic --output runs/settle01
"""

import argparse
import json
from pathlib import Path

from roboescape import gpu_slot

DRIFT = 0.02
ANGLE = 3.0


def check_level(path, atoms, args):
    import numpy as np
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleRigidPrim
    from isaacsim.core.utils.stage import create_new_stage
    from pxr import PhysxSchema, UsdGeom, UsdLux

    from roboescape.scenes.procedural import ROOM_X, ROOM_Y, WALL, build
    from roboescape.tasks.schema import load_level

    create_new_stage()
    world = World(physics_dt=1 / 240, rendering_dt=1 / 60, stage_units_in_meters=1.0)
    context = world.get_physics_context()
    context.enable_gpu_dynamics(False)
    context.set_solver_type("TGS")
    PhysxSchema.PhysxSceneAPI(context.get_current_physics_scene_prim()).CreateEnableCCDAttr(True)
    UsdGeom.SetStageUpAxis(world.stage, UsdGeom.Tokens.z)
    level = load_level(path, atoms)
    scene = build(world.stage, level, atoms)
    UsdLux.DomeLight.Define(world.stage, "/World/Light").CreateIntensityAttr(1200.0)
    world.reset()
    moving = {name: part for name, part in scene.parts.items() if part.kind != "fixture" and part.kind != "keypad"
              and part.kind != "socket"}
    prims = {name: SingleRigidPrim(part.root) for name, part in moving.items()}
    for prim in prims.values():
        prim.initialize()
    start = {name: prim.get_world_pose() for name, prim in prims.items()}
    for _ in range(int(args.seconds * 240)):
        world.step(render=False)
    rows = []
    for name, prim in prims.items():
        p, q = prim.get_world_pose()
        drift = float(np.linalg.norm(p - start[name][0]))
        angle = float(np.degrees(2 * np.arccos(min(1.0, abs(float(np.dot(q, start[name][1])))))))
        ok = drift < DRIFT and angle < ANGLE
        rows.append({"part": name, "kind": moving[name].kind, "drift_m": drift, "rotation_deg": angle, "passed": ok})
    result = {"level": level.id, "parts": len(rows), "passed": all(r["passed"] for r in rows),
              "failures": [r for r in rows if not r["passed"]], "rows": rows}
    if level.id in args.render:
        from isaacsim.sensors.camera import Camera
        from isaacsim.core.utils.rotations import euler_angles_to_quat
        from PIL import Image
        import omni.replicator.core as rep

        length = len(level.rooms) * (ROOM_Y + WALL)
        camera = Camera("/World/Overview", resolution=(640, 960))
        camera.initialize()
        camera.set_world_pose(position=np.array([ROOM_X / 2, length / 2, length * 1.1]),
                              orientation=euler_angles_to_quat(np.array([0.0, 90.0, 90.0]), degrees=True),
                              camera_axes="world")
        for _ in range(30):
            world.step(render=True)
        rep.orchestrator.step(rt_subframes=8)
        Image.fromarray(camera.get_rgba()[:, :, :3]).save(args.output / f"{level.id}.png")
    world.clear_instance()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("levels", type=Path, help="directory of level YAML files")
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--render", nargs="*", default=[], help="level ids to render top-down")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    from isaacsim import SimulationApp

    gpu_slot.hold(args.gpu)
    app = SimulationApp({"headless": True, "multi_gpu": False, "active_gpu": args.gpu, "physics_gpu": args.gpu,
                         "renderer": "RaytracedLighting", "limit_cpu_threads": 16})
    try:
        from roboescape.tasks.check import ATOMS
        from roboescape.tasks.schema import load_atoms

        atoms = load_atoms(ATOMS)
        results = []
        for path in sorted(args.levels.glob("*.yaml")):
            result = check_level(path, atoms, args)
            (args.output / f"{result['level']}.json").write_text(json.dumps(result, indent=1))
            print(("PASS " if result["passed"] else "FAIL ") + result["level"], len(result["failures"]), flush=True)
            results.append({k: result[k] for k in ("level", "parts", "passed", "failures")})
        verdict = {"passed": all(r["passed"] for r in results), "levels": results}
        (args.output / "verdict.json").write_text(json.dumps(verdict, indent=1))
        print("verdict:", "PASS" if verdict["passed"] else "FAIL", flush=True)
    finally:
        app.close()


if __name__ == "__main__":
    main()
