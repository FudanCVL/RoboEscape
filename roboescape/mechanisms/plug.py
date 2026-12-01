"""Wall outlet that retains its plug, used by ``plug_power``.

The plug is a block with a square prong on its +X face; the outlet is a cup on a wall plate, open towards the room.
A free six-axis joint ties the plug to the outlet's seat from the start, its drives at zero, so carrying the plug is
unaffected. Once the prong is in the cup with the plug within CAPTURE of the seat, the drives hold the plug seated
(position, and tilt off the insertion axis; it may sit at any quarter turn about that axis). Pulled past RELEASE
against the drives' force limit, it comes free, and is captured again only after clearing REARM. Rewritten from
RoboWild's plug_retention scene behaviour (Apache-2.0), without its insertion resistance.
"""

import math

from pxr import Gf, UsdPhysics
from scipy.spatial.transform import Rotation

from roboescape.mechanisms.parts import PRONG_WIDTH, Part, _body
from roboescape.sim.primitives import box

CUP_DEPTH = 0.02                # the cup stands this far off its plate; the prong is 1 mm shorter
PRONG = CUP_DEPTH - 0.001
CAVITY = PRONG_WIDTH + 0.010    # 5 mm of play round the prong: the drives centre it
CAPTURE = (0.010, 0.005, 10.0)  # plug within 10 mm of the seat along the insertion axis, 5 mm across it, 10 degrees of tilt
RELEASE = (0.012, 0.008, 20.0)
REARM = 0.025                   # a released plug is captured again only after it has been this far from the seat
HOLD = {"trans": (5000.0, 30.0, 10.0),   # N/m, N s/m, N: the 0.3 kg plug sags 0.6 mm, a pull over 10 N draws it out
        "rot": (0.17, 0.0035, 2.0)}      # N m/degree, N m s/degree, N m
AXES = ("transX", "transY", "transZ", "rotY", "rotZ")   # the plug is free to turn about its prong
SEATED = (math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5))    # the plug's orientation in the outlet (w, x, y, z): prong to +Y


class OutletPart(Part):
    def __init__(self, name, root, seat, stage, plug, joint):
        super().__init__(name, "outlet", root, seat=seat, point=seat, stage=stage)
        self.plug, self.hold_joint = plug, joint
        self.retained, self.released = False, False

    def errors(self, sample):
        """How far the plug is from seated: (along the insertion axis, across it, tilt of its prong off the axis)."""
        position, quat = sample["poses"][self.plug]
        d = [a - b for a, b in zip(position, self.seat)]
        prong = Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]]).apply((1, 0, 0))
        return abs(d[1]), math.hypot(d[0], d[2]), math.degrees(math.acos(max(-1.0, min(1.0, prong[1]))))

    def retain(self, sample):
        """Capture, hold or release the plug for this control step (the simulator calls this)."""
        errors = self.errors(sample)
        if self.retained:
            if any(e > limit for e, limit in zip(errors, RELEASE)):
                self.retained, self.released = False, True
                self._drive(False)
        elif self.released:
            self.released = math.hypot(errors[0], errors[1]) < REARM
        elif all(e <= limit for e, limit in zip(errors, CAPTURE)):
            self.retained = True
            self._drive(True)

    def _drive(self, on):
        prim = self.stage.GetPrimAtPath(self.hold_joint)
        for axis in AXES:
            stiffness, damping, force = HOLD[axis[:-1]] if on else (0.0, 0.0, 0.0)
            api = UsdPhysics.DriveAPI(prim, axis)
            api.GetStiffnessAttr().Set(stiffness)
            api.GetDampingAttr().Set(damping)
            api.GetMaxForceAttr().Set(force)

    def facts(self, sample):
        return {("at", self.plug, self.name)} if self.retained else set()


def outlet(stage, name, pos, mats, plug, plug_size):
    """Wall outlet for ``plug`` (a parts.portable with a PRONG prong, ``plug_size`` its block): a plate with a square
    cup the prong enters along +Y. Seated, the block's face lies on the cup's rim."""
    x, y, z = pos
    root = _body(name)
    box(stage, root + "Plate", [x, y + 0.04, z], [0.14, 0.04, 0.14], mats["white"])
    wall, half = 0.02, CAVITY / 2
    for side, (dx, dz, sx, sz) in {"T": (0, half + wall / 2, CAVITY + 2 * wall, wall), "B": (0, -half - wall / 2, CAVITY + 2 * wall, wall),
                                    "L": (-half - wall / 2, 0, wall, CAVITY), "R": (half + wall / 2, 0, wall, CAVITY)}.items():
        box(stage, f"{root}Cup{side}", [x + dx, y + 0.02 - CUP_DEPTH / 2, z + dz], [sx, CUP_DEPTH, sz], mats["metal"])
    seat = (x, y + 0.02 - CUP_DEPTH - plug_size[0] / 2, z)   # the plug's centre with its face on the rim
    path = f"/World/Joints/{name}"
    hold = UsdPhysics.Joint.Define(stage, path)
    hold.CreateBody1Rel().SetTargets([_body(plug)])
    hold.CreateLocalPos0Attr(Gf.Vec3f(*map(float, seat)))
    hold.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    hold.CreateLocalRot0Attr(Gf.Quatf(SEATED[0], *SEATED[1:]))   # joint X, the plug's prong axis, along the wall normal
    hold.CreateLocalRot1Attr(Gf.Quatf(1))
    for axis in AXES:
        api = UsdPhysics.DriveAPI.Apply(hold.GetPrim(), axis)
        api.CreateTypeAttr("force")
        api.CreateStiffnessAttr(0.0)
        api.CreateDampingAttr(0.0)
        api.CreateMaxForceAttr(0.0)
        api.CreateTargetPositionAttr(0.0)
    return OutletPart(name, root, seat, stage, plug, path)
