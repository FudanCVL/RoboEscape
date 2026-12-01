"""Omron mobile base shared by the Omron-mounted bodies, driven through force-limited planar joints in PhysX.

A fixed root plus X/Y slides and a yaw hinge reproduces RoboQuest's planar base constraint. Only reset writes
joint positions; in rollout the base follows joint velocity targets, and finite-force brakes hold it at rest.
"""

from pathlib import Path

import numpy as np
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.types import ArticulationAction

from roboescape.sim.primitives import body, drive, joint, transform

BASE_JOINTS = ("BaseX", "BaseY", "BaseYaw")
BRAKE = [20000, 20000, 1000]   # base joint stiffness while stopped


def build_base(stage, materials, start_position):
    """Robot root, anchor, slides, yaw hinge and chassis with the Omron meshes as colliders; returns (anchor joint, chassis)."""
    root = UsdGeom.Xform.Define(stage, "/World/Robot").GetPrim()
    transform(root, start_position)
    anchor = body(stage, "/World/Robot/Anchor", [0, 0, 0], 1)
    fixed = joint(stage, UsdPhysics.FixedJoint, "/World/Robot/Joints/Anchor",
                  None, str(anchor.GetPath()), start_position, [0, 0, 0])
    previous = str(anchor.GetPath())
    for name, axis in (("BaseX", "X"), ("BaseY", "Y")):
        path = "/World/Robot/" + name
        body(stage, path, [0, 0, 0], 1)
        slide = joint(stage, UsdPhysics.PrismaticJoint, "/World/Robot/Joints/" + name,
                      previous, path, [0, 0, 0], [0, 0, 0], axis)
        drive(slide, "linear", 0, 4000, 600)
        previous = path
    chassis = body(stage, "/World/Robot/Chassis", [0, 0, 0], 60)
    yaw = joint(stage, UsdPhysics.RevoluteJoint, "/World/Robot/Joints/BaseYaw",
                previous, str(chassis.GetPath()), [0, 0, 0], [0, 0, 0], "Z")
    drive(yaw, "angular", 0, 1500 * np.pi / 180, 600)
    asset_path = Path(__file__).resolve().parents[2] / "assets/pandaomron/omron.usdc"
    add_reference_to_stage(str(asset_path), "/World/Robot/Chassis/Omron")
    transform(stage.GetPrimAtPath("/World/Robot/Chassis/Omron"), [0.01, 0, 0.192])
    root = stage.GetPrimAtPath("/World/Robot/Chassis/Omron")
    # Each visible mesh collides as itself, decomposed finely enough to keep the wheel wells open; the mass
    # properties are those the former 0.70 x 0.50 x 0.38 m shell box had.
    for mesh in Usd.PrimRange(root):
        if not mesh.IsA(UsdGeom.Mesh):
            continue
        UsdPhysics.CollisionAPI.Apply(mesh)
        UsdPhysics.MeshCollisionAPI.Apply(mesh).CreateApproximationAttr("convexDecomposition")
        decomposition = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(mesh)
        decomposition.CreateMaxConvexHullsAttr(64)
        decomposition.CreateHullVertexLimitAttr(64)
        decomposition.CreateVoxelResolutionAttr(500000)
        decomposition.CreateErrorPercentageAttr(1.0)
        decomposition.CreateShrinkWrapAttr(True)
        collision = PhysxSchema.PhysxCollisionAPI.Apply(mesh)
        collision.CreateContactOffsetAttr(0.002)
        collision.CreateRestOffsetAttr(0.0)
        UsdShade.MaterialBindingAPI.Apply(mesh).Bind(materials["white"], materialPurpose="physics")
    mass = UsdPhysics.MassAPI(chassis)
    mass.GetMassAttr().Set(60.0)
    mass.GetCenterOfMassAttr().Set(Gf.Vec3f(0.0419305861, 0.0036374389, 0.2692586482))
    mass.GetDiagonalInertiaAttr().Set(Gf.Vec3f(2.6869583130, 4.3001270294, 3.7807083130))
    mass.GetPrincipalAxesAttr().Set(Gf.Quatf(0.9315425158, Gf.Vec3f(-0.0522652119, -0.3598193228, 0.0052046813)))
    return fixed, chassis


class OmronBase:
    """Planar drive and pose of the base; the body sets articulation, base_indices, controller, stiffness,
    base_moving and base_hold in initialize()."""

    def drive_base(self, linear, angular, lateral):
        """Velocity targets in the chassis frame (forward, left, yaw rate); returns the world-frame joint targets."""
        _, yaw = self.pose()
        c, s = np.cos(yaw), np.sin(yaw)
        velocities = np.array([c * linear - s * lateral, s * linear + c * lateral, angular])
        moving = linear != 0 or lateral != 0 or angular != 0
        if moving != self.base_moving:
            # Engage finite-force brakes at stop, so arm reactions do not drift
            # the chassis and its cargo while the hand works.
            self.base_hold = self.articulation.get_joint_positions()[self.base_indices].copy()
            self.stiffness[self.base_indices] = 0 if moving else BRAKE
            self.controller.set_gains(kps=self.stiffness)
            self.base_moving = moving
        self.articulation.apply_action(ArticulationAction(joint_positions=self.base_hold,
            joint_velocities=velocities, joint_indices=self.base_indices))
        return velocities

    def pose(self):
        p, q = self.chassis.get_world_pose()
        w, x, y, z = q
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return p, float(yaw)
