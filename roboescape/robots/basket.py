"""Open chassis-mounted container; cargo is retained by contact and friction."""

import numpy as np
from pxr import UsdGeom, UsdPhysics

from roboescape.sim.primitives import box, transform


class Basket:
    path = "/World/Robot/Chassis/Basket"
    position = np.array([0.15, 0.30, 0.65])  # left of the PandaOmron column
    inner_size = np.array([0.36, 0.20, 0.10])  # 3 x 2 slots
    wall = 0.008
    floor = 0.010

    def __init__(self, stage, materials):
        self.stage = stage
        self.prim = UsdGeom.Xform.Define(stage, self.path).GetPrim()
        transform(self.prim, self.position)
        x, y, z = self.inner_size
        t = self.wall
        box(stage, self.path + "/Floor", [0, 0, -self.floor/2],
            [x+2*t, y+2*t, self.floor], materials["rubber"])
        for name, sign in (("Front", 1), ("Rear", -1)):
            box(stage, self.path + "/" + name, [sign*(x+t)/2, 0, z/2],
                [t, y+2*t, z], materials["white"])
        for name, sign in (("Left", 1), ("Right", -1)):
            box(stage, self.path + "/" + name, [0, sign*(y+t)/2, z/2],
                [x, t, z], materials["white"])
        self.supports(stage, materials)

    def supports(self, stage, materials):
        # The basket overhangs the chassis side, so it hangs on two cantilever arms
        # from the column (radius 0.12 at chassis x 0.16) rather than on legs.
        y, t = self.inner_size[1], self.wall
        root, tip = 0.09 - self.position[1], y/2 + t
        for i, arm_x in enumerate((0.10, 0.22)):
            box(stage, self.path + f"/Bracket{i}",
                [arm_x - self.position[0], (root + tip)/2, -self.floor - 0.01],
                [0.03, tip - root, 0.02], materials["metal"])

    def matrix(self):
        return np.array(UsdGeom.XformCache().GetLocalToWorldTransform(self.prim)).T

    def contents(self):
        cache = UsdGeom.XformCache()
        inverse = np.linalg.inv(np.array(cache.GetLocalToWorldTransform(self.prim)).T)
        bodies = sorted((p for p in self.stage.GetPrimAtPath("/World/Parts").GetChildren()
                         if p.HasAPI(UsdPhysics.RigidBodyAPI)), key=lambda p: str(p.GetPath()))
        contents = []
        x, y, z = self.inner_size
        for index, prim in enumerate(bodies):
            position = np.array(cache.GetLocalToWorldTransform(prim)).T[:3, 3]
            local = (inverse @ np.r_[position, 1])[:3]
            if abs(local[0]) < x/2 and abs(local[1]) < y/2 and 0 < local[2] < z:
                contents.append(f"object_{index+1}")
        return contents
