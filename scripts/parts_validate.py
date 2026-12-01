"""Physical acceptance of the procedural part templates (roboescape/mechanisms/parts.py), without a robot.

Each check builds one template in an empty Isaac stage, actuates it through its joint
drive or by dropping objects on it, and compares the measured joint state with the
fact the template reports. Writes <output>/verdict.json.

OMNI_KIT_ACCEPT_EULA=YES python -m scripts.parts_validate --output runs/parts-validate01
"""

import argparse
import json
import math
from pathlib import Path

from roboescape import gpu_slot


def run(args):
    import numpy as np
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleRigidPrim
    from pxr import PhysxSchema, UsdGeom, UsdPhysics

    from roboescape.mechanisms import parts as P
    from roboescape.mechanisms import plug as G
    from roboescape.scenes.procedural import COLORS
    from roboescape.sim.primitives import box, material

    world = World(physics_dt=1 / 240, rendering_dt=1 / 60, stage_units_in_meters=1.0)
    context = world.get_physics_context()
    context.enable_gpu_dynamics(False)
    context.set_solver_type("TGS")
    PhysxSchema.PhysxSceneAPI(context.get_current_physics_scene_prim()).CreateEnableCCDAttr(True)
    stage = world.stage
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    mats = {name: material(stage, name, color) for name, color in COLORS.items()}
    box(stage, "/World/Floor", [0, 0, -0.05], [30, 30, 0.1], mats["floor"])

    # One instance of every template, spread along X.
    drawer = P.drawer(stage, "Drawer", (0, 0, 0), mats)
    cabinet = P.hinged(stage, "Cabinet", (2, 0, 0), mats, True)
    door = P.hinged(stage, "Door", (4, 0, 0), mats, True, (0.96, 0.0, 2.1), "door")
    plate = P.plate(stage, "Plate", (6, 0, 0), mats, ("Light", "Weight"))
    socket = P.socket(stage, "Socket", (8, 0, 0), mats, ("Battery",), "yellow", 0.08)
    flip = P.flip_panel(stage, "Flip", (10, 0, 1.0), mats, "123")
    crank = P.crank(stage, "Crank", (12, 0, 1.0), mats)
    button = P.button(stage, "Button", (14, 0, 1.0), mats)
    lever = P.lever(stage, "Lever", (16, 0, 1.0), mats)
    dial = P.dial(stage, "Dial", (18, 0, 1.0), mats, "123")
    gearbox = P.gearbox(stage, "Gearbox", (20, 0, 0), mats)
    gear = P.portable(stage, "Gear", (20, 0, 0.7), mats, (0.06, 0.06, 0.06), 0.3, "green")
    weight = P.portable(stage, "Weight", (6.8, 0, 0.1), mats, (0.05, 0.05, 0.08), 1.0, "red")
    light = P.portable(stage, "Light", (6, 0, 0.2), mats, (0.05, 0.05, 0.08), 0.3, "blue")
    battery = P.portable(stage, "Battery", (8, 0, 0.75), mats, (0.05, 0.05, 0.08), 0.3, "blue")
    stowed = P.portable(stage, "Stowed", drawer.seat[:2] + (drawer.seat[2] + 0.052,), mats)
    latch = P.latch_lever(stage, "Latch", (22, 0, 1.0), mats)
    outlet = G.outlet(stage, "Outlet", (24, 0, 1.0), mats, "Plug", (0.06, 0.06, 0.06))
    plug = P.portable(stage, "Plug", (24, -0.5, 0.03), mats,
                      (0.06, 0.06, 0.06), 0.3, "blue", G.PRONG)
    world.reset()

    rigid = {p.root: SingleRigidPrim(p.root) for p in
             (drawer, cabinet, door, plate, flip, crank, button, lever, dial, weight, light, battery, stowed, gear, latch, plug)}
    rigid[latch.root + "Gate"] = SingleRigidPrim(latch.root + "Gate")
    for prim in rigid.values():
        prim.initialize()
    start = {path: prim.get_world_pose() for path, prim in rigid.items()}
    axes = {drawer.root: (0, 1, 0), plate.root: (0, 0, 1), button.root: (0, 1, 0),
            cabinet.root: (0, 0, 1), door.root: (0, 0, 1), flip.root: (1, 0, 0), crank.root: (0, 1, 0), lever.root: (1, 0, 0),
            dial.root: (0, 1, 0), latch.root: (1, 0, 0), latch.root + "Gate": (0, 1, 0)}
    turns = {"last": 0.0, "total": 0.0}

    def position(part, root=None):
        root = root or part.root
        p, q = rigid[root].get_world_pose()
        p0, q0 = start[root]
        axis = np.array(axes[root])
        if part.kind in ("drawer", "plate", "button"):
            return float(np.dot(p - p0, axis))
        w0, v0 = q0[0], -np.array(q0[1:])
        w, v = q[0], np.array(q[1:])
        rel_w = w * w0 - np.dot(v, v0)
        rel_v = w * v0 + w0 * v + np.cross(v, v0)
        return math.degrees(2 * math.atan2(float(np.dot(rel_v, axis)), rel_w))

    def target(part, value, stiffness=400.0, kind=None, joint=None):
        api = UsdPhysics.DriveAPI.Apply(stage.GetPrimAtPath(joint or part.joint), kind or ("linear" if part.kind in ("drawer", "plate", "button") else "angular"))
        api.GetStiffnessAttr().Set(stiffness)
        api.GetDampingAttr().Set(stiffness / 10)
        api.GetMaxForceAttr().Set(200.0)
        api.GetTargetPositionAttr().Set(value)

    def settle(seconds, on_step=None):
        for _ in range(int(seconds * 240)):
            world.step(render=False)
            if on_step:
                on_step()

    def sample():
        joints = {p.joint: position(p) for p in (drawer, cabinet, door, plate, flip, button, lever, dial)}
        bodies = {p.root: tuple(rigid[p.root].get_world_pose()[0].tolist()) for p in (weight, light, battery, stowed, gear)}
        pressed = {button.root} if position(button) >= 0.007 else set()
        return {"joints": joints, "bodies": bodies, "pressed": pressed, "turns": {crank.joint: turns["total"]},
                "carried": set()}

    checks = []

    def check(name, ok, **measured):
        checks.append({"check": name, "passed": bool(ok), **measured})
        print(("PASS " if ok else "FAIL ") + name, measured, flush=True)

    settle(2.0)
    rest = float(np.linalg.norm(rigid[stowed.root].get_world_pose()[0] - start[stowed.root][0]))
    check("item stowed in closed drawer stays put", rest < 0.02, moved_m=rest)
    check("0.3 kg item does not fill plate", ("filled", "Plate") not in plate.facts(sample()), plate_m=position(plate))
    rigid[light.root].set_world_pose(position=np.array([6.8, 0.5, 0.1]))
    rigid[weight.root].set_world_pose(position=np.array([6.0, 0.0, 0.15]))
    settle(1.5)
    check("1 kg weight fills plate", ("filled", "Plate") in plate.facts(sample()), plate_m=position(plate))
    check("battery dropped on socket is seated", ("filled", "Socket") in socket.facts(sample()),
          battery=sample()["bodies"][battery.root], seat=socket.seat)

    check("gear dropped on gearbox is seated", P._seated(sample()["bodies"][gear.root], gearbox.seat),
          gear=sample()["bodies"][gear.root], seat=gearbox.seat)
    check("untouched dial shows nothing", ("revealed", "Dial") not in dial.facts(sample()), angle_deg=position(dial))

    target(drawer, -0.3)
    settle(2.0)
    s = sample()
    check("drawer pulled reports open", ("open", "Drawer") in drawer.facts(s), travel_m=position(drawer))
    moved = float(np.linalg.norm(rigid[stowed.root].get_world_pose()[0] - start[stowed.root][0]))
    check("item inside drawer travels with it", 0.2 < moved < 0.4, moved_m=moved)

    for part, name in ((cabinet, "Cabinet"), (door, "Door")):
        target(part, -90.0 if part.kind == "door" else 90.0, 50.0)
        settle(1.5)
        locked_angle = position(part)
        check(f"{name} stays shut while locked", abs(locked_angle) < 3.0 and ("open", name) not in part.facts(sample()),
              angle_deg=locked_angle)
        part.unlock()
        settle(3.0)
        check(f"{name} swings open after unlock", ("open", name) in part.facts(sample()), angle_deg=position(part))

    target(flip, -180.0, 20.0)
    settle(2.0)
    check("flip panel reveals its back", ("revealed", "Flip") in flip.facts(sample()), angle_deg=position(flip))

    target(button, 0.009, 2000.0)
    settle(0.5)
    check("button pushed reports pressed", ("pressed", "Button") in button.facts(sample()), travel_m=position(button))
    target(button, 0.0, 2000.0)

    target(lever, 80.0, 20.0)
    settle(1.5)
    check("lever pulled past threshold", position(lever) >= P.LEVER_PULLED, angle_deg=position(lever))

    target(dial, 100.0, 20.0)
    settle(1.5)
    check("dial turned a quarter reveals its clue", ("revealed", "Dial") in dial.facts(sample()), angle_deg=position(dial))

    api = UsdPhysics.DriveAPI.Apply(stage.GetPrimAtPath(crank.joint), "angular")
    api.GetStiffnessAttr().Set(0.0)
    api.GetDampingAttr().Set(5.0)
    api.GetMaxForceAttr().Set(50.0)
    api.GetTargetVelocityAttr().Set(360.0)

    def accumulate():
        angle = position(crank)
        delta = (angle - turns["last"] + 180.0) % 360.0 - 180.0
        turns["last"], turns["total"] = angle, turns["total"] + delta / 360.0

    settle(4.0, accumulate)
    check("crank accumulates three turns", turns["total"] >= P.CRANK_TURNS, turns=turns["total"])

    def gated():
        latch.interlock({"joints": {latch.joint: position(latch), latch.gate_joint: position(latch, latch.root + "Gate")}})

    target(latch, 80.0, 20.0)
    settle(1.5, gated)
    check("latch lever held while its thumbturn is closed", abs(position(latch)) < 3.0, angle_deg=position(latch))
    target(latch, 80.0, 20.0, joint=latch.gate_joint)
    settle(1.5, gated)
    check("latch lever pulls once its thumbturn is turned", position(latch) >= P.LEVER_PULLED and latch.gate_open,
          angle_deg=position(latch), gate_deg=position(latch, latch.root + "Gate"))
    target(latch, 0.0, 20.0, joint=latch.gate_joint)
    settle(1.5, gated)
    check("latch lever stays free while pulled, thumbturn turned back", latch.gate_open, angle_deg=position(latch))
    target(latch, 0.0, 20.0)
    settle(1.5, gated)
    target(latch, 80.0, 20.0)
    settle(1.5, gated)
    check("latch lever locks again at rest", not latch.gate_open and abs(position(latch)) < 3.0, angle_deg=position(latch))

    def plugged():
        p, q = rigid[plug.root].get_world_pose()
        outlet.retain({"poses": {"Plug": (p.tolist(), q.tolist())}})
        return outlet.errors({"poses": {"Plug": (p.tolist(), q.tolist())}})

    # the prong 6 mm short of home and 3 mm off centre, as a hand would leave it
    rigid[plug.root].set_world_pose(np.array(outlet.seat) + (0.003, -0.006, 0.002), np.array(G.SEATED))
    rigid[plug.root].set_linear_velocity(np.zeros(3))
    rigid[plug.root].set_angular_velocity(np.zeros(3))
    settle(1.0, plugged)
    seated = plugged()
    check("outlet draws the plug home and holds it", outlet.retained and seated[0] < 0.002 and seated[1] < 0.002 and seated[2] < 2.0,
          axial_m=seated[0], radial_m=seated[1], tilt_deg=seated[2])
    rigid[plug.root].set_linear_velocity(np.array([0.0, -0.3, 0.0]))
    settle(1.0, plugged)
    check("a light tug leaves the plug seated", outlet.retained and plugged()[0] < 0.002, errors=plugged())
    rigid[plug.root].set_linear_velocity(np.array([0.0, -1.2, 0.0]))
    settle(1.0, plugged)
    check("a firm pull frees the plug", not outlet.retained and plugged()[0] > G.RELEASE[0], errors=plugged())

    verdict = {"passed": all(c["passed"] for c in checks), "checks": checks}
    (args.output / "verdict.json").write_text(json.dumps(verdict, indent=1))
    print("verdict:", "PASS" if verdict["passed"] else "FAIL", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    from isaacsim import SimulationApp

    gpu_slot.hold(args.gpu)
    app = SimulationApp({"headless": True, "multi_gpu": False, "active_gpu": args.gpu,
                         "physics_gpu": args.gpu})
    run(args)
    app.close()


if __name__ == "__main__":
    main()
