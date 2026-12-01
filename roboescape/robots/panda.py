"""Panda on an Omron base, driven through force-limited planar joints in PhysX."""

import numpy as np
from roboescape.robots.common import IKFailure
from roboescape.robots.panda_parameters import ARM_MOUNT, HOME, START_POSITION, TORSO_LIFT
from roboescape.robots.basket import Basket
from roboescape.robots.omron import BASE_JOINTS, BRAKE, OmronBase, build_base
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade, PhysxSchema
from isaacsim.core.prims import SingleArticulation, SingleRigidPrim
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.robot_motion.motion_generation import LulaKinematicsSolver, interface_config_loader

from roboescape.sim.primitives import box, cylinder, joint, material, transform


class PandaOmron(OmronBase):
    start_position = START_POSITION
    home = HOME
    initial_gripper = 0.04
    # (name, prim path, position, wxyz orientation, vertical FOV degrees).
    # RoboQuest's pinned RoboCasa camera poses; support frame = Panda mounting frame.
    # MuJoCo and USD cameras both look down local -Z with local +Y up.
    # The left camera is pitched down to 48 degrees (RoboCasa: 32.5) so the basket's contents stay in view.
    cameras = [
        ("left", "/World/Robot/Franka/panda_link0/LeftCamera", [-0.5, 0.35, 1.05],
         [0.58688783, 0.22528513, -0.27870091, -0.72604069], 60.0),
        ("right", "/World/Robot/Franka/panda_link0/RightCamera", [-0.5, -0.35, 1.05],
         [0.6775091886520386, 0.3767866790294647, -0.2993525564670563, -0.55623859167099], 60.0),
        ("wrist", "/World/Robot/Franka/panda_hand/WristCamera", [0.05, 0, 0],
         [0, 0.707107, 0.707107, 0], 75.0),
    ]

    def __init__(self, world, asset, materials):
        stage = world.stage
        fixed, chassis = build_base(stage, materials, START_POSITION)
        cylinder(stage, "/World/Robot/Chassis/LowerColumn", [0.16, 0, 0.50], 0.12, 0.40, "Z", materials["white"])
        cylinder(stage, "/World/Robot/Chassis/UpperColumn", [0.16, 0, 0.50 + TORSO_LIFT], 0.1125, 0.40, "Z", materials["white"])
        self.basket = Basket(stage, materials)

        add_reference_to_stage(str(asset), "/World/Robot/Franka")
        transform(stage.GetPrimAtPath("/World/Robot/Franka"), [0.21, 0, 0.90])
        for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot/Franka")):
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
                prim.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
            if prim.IsA(UsdPhysics.FixedJoint):
                item = UsdPhysics.FixedJoint(prim)
                if not item.GetBody0Rel().GetTargets() or not item.GetBody1Rel().GetTargets():
                    item.CreateJointEnabledAttr(False)
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                # Recompute mass properties from geometry; the source inertias
                # are orders of magnitude too small for its metre-scale meshes.
                mass = UsdPhysics.MassAPI(prim)
                mass.GetDiagonalInertiaAttr().Set(Gf.Vec3f(0))
                mass.GetCenterOfMassAttr().Set(Gf.Vec3f(-float("inf")))
                mass.GetPrincipalAxesAttr().Set(Gf.Quatf(0, 0, 0, 0))
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
                physics = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
                physics.CreateSolverPositionIterationCountAttr(32)
                physics.CreateSolverVelocityIterationCountAttr(8)
        camera_root = UsdGeom.Xform.Define(stage, "/World/Robot/Franka/panda_hand/WristCameraHousing").GetPrim()
        transform(camera_root, [0.05, 0, 0], [0, 0.707107, 0.707107, 0])
        camera_material = materials["metal"]
        box(stage, str(camera_root.GetPath()) + "/Back", [0, 0, 0.012], [0.05, 0.05, 0.024], camera_material)
        box(stage, str(camera_root.GetPath()) + "/GuardTop", [0, 0.027, -0.004], [0.066, 0.006, 0.008], camera_material)
        box(stage, str(camera_root.GetPath()) + "/GuardBottom", [0, -0.027, -0.004], [0.066, 0.006, 0.008], camera_material)
        box(stage, str(camera_root.GetPath()) + "/GuardLeft", [-0.027, 0, -0.004], [0.006, 0.048, 0.008], camera_material)
        box(stage, str(camera_root.GetPath()) + "/GuardRight", [0.027, 0, -0.004], [0.006, 0.048, 0.008], camera_material)
        # Grippy pads: with the tapered finger hulls, ordinary friction lets a held block wedge out.
        pad = material(stage, "FingerPad", (0.04, 0.05, 0.06), friction=1.5)
        PhysxSchema.PhysxMaterialAPI.Apply(pad.GetPrim()).CreateFrictionCombineModeAttr("max")
        for side in ("left", "right"):
            geometry_path = f"/World/Robot/Franka/panda_{side}finger/geometry"
            stage.GetPrimAtPath(geometry_path).SetInstanceable(False)
            finger = stage.GetPrimAtPath(geometry_path + f"/panda_{side}finger")
            UsdShade.MaterialBindingAPI.Apply(finger).Bind(pad, materialPurpose="physics")
        # The asset caps each finger at 7.2 N, which lets a 1 kg block slip; 40 N holds it without squeezing it out.
        finger_drive = UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath("/World/Robot/Franka/panda_hand/panda_finger_joint1"), "linear")
        finger_drive.GetMaxForceAttr().Set(40.0)
        finger_drive.GetStiffnessAttr().Set(4000.0)
        joint(stage, UsdPhysics.FixedJoint, "/World/Robot/Joints/ArmMount",
              str(chassis.GetPath()), "/World/Robot/Franka/panda_link0", ARM_MOUNT.tolist(), [0, 0, 0])
        UsdPhysics.ArticulationRootAPI.Apply(fixed.GetPrim())
        articulation = PhysxSchema.PhysxArticulationAPI.Apply(fixed.GetPrim())
        articulation.CreateEnabledSelfCollisionsAttr(False)
        articulation.CreateSolverPositionIterationCountAttr(32)
        articulation.CreateSolverVelocityIterationCountAttr(8)
        self.articulation = world.scene.add(SingleArticulation("/World/Robot", name="panda_omron"))
        self.chassis = SingleRigidPrim("/World/Robot/Chassis")
        self.arm_base = SingleRigidPrim("/World/Robot/Franka/panda_link0")
        config = interface_config_loader.load_supported_lula_kinematics_solver_config("Franka")
        self.ik = LulaKinematicsSolver(**config)
        self.commanded_arm = HOME.copy()

    def initialize(self):
        self.arm_base.initialize()
        self.chassis.initialize()
        names = self.articulation.dof_names
        self.arm_indices = np.array([names.index("panda_joint" + str(i)) for i in range(1, 8)])
        self.finger_indices = np.array([names.index("panda_finger_joint" + str(i)) for i in (1, 2)])
        self.base_indices = np.array([names.index(name) for name in BASE_JOINTS])
        positions = np.zeros(self.articulation.num_dof)
        positions[self.base_indices[2]] = np.pi / 2
        positions[self.arm_indices] = HOME
        positions[self.finger_indices] = 0.04
        self.articulation.set_joints_default_state(positions=positions, velocities=np.zeros_like(positions))
        self.initial_joint_positions = positions
        self.articulation.set_joint_positions(positions)
        self.commanded_arm = HOME.copy()
        self.controller = self.articulation.get_articulation_controller()
        self.stiffness = self.controller.get_gains()[0]
        self.stiffness[self.base_indices] = BRAKE
        self.controller.set_gains(kps=self.stiffness)
        self.base_moving = False
        self.base_hold = positions[self.base_indices].copy()

    def reset(self, offset):
        positions = self.initial_joint_positions.copy()
        positions[self.base_indices[:2]] = offset
        self.articulation.set_joint_positions(positions)
        self.articulation.set_joint_velocities(np.zeros(self.articulation.num_dof))
        self.commanded_arm = HOME.copy()
        self.base_hold = positions[self.base_indices].copy()

    def solve(self, target, orientation):
        position, rotation = self.arm_base.get_world_pose()
        self.ik.set_robot_base_pose(position, rotation)
        current = self.articulation.get_joint_positions()[self.arm_indices]
        result, success = self.ik.compute_inverse_kinematics(
            "right_gripper", target, orientation, warm_start=current,
            position_tolerance=0.002, orientation_tolerance=0.03,
        )
        if not success:
            raise IKFailure(f"Panda IK failed at world target {target.tolist()}")
        return result

    def apply(self, arm, gripper, linear, angular, lateral=0.0):
        # Joint drive targets produce motion through PhysX; no pose writes in rollout.
        self.commanded_arm += np.clip(arm - self.commanded_arm, -0.025, 0.025)
        positions = np.concatenate([self.commanded_arm, [gripper, gripper]])
        indices = np.concatenate([self.arm_indices, self.finger_indices])
        self.articulation.apply_action(ArticulationAction(joint_positions=positions, joint_indices=indices))
        velocities = self.drive_base(linear, angular, lateral)
        return {"arm_joint_targets": self.commanded_arm.tolist(), "gripper_target_m": float(gripper),
                "base_joint_velocity_targets_xy_yaw": velocities.tolist()}

    def hand_pose(self):
        p, q = self.arm_base.get_world_pose()
        self.ik.set_robot_base_pose(p, q)
        return self.ik.compute_forward_kinematics("right_gripper", self.articulation.get_joint_positions()[self.arm_indices])

    def hand_position(self):
        return self.hand_pose()[0]

    def gripper_target(self, arguments):
        return arguments["width_m"] / 2

    def proprioception(self):
        return {"gripper_width_m": float(self.articulation.get_joint_positions()[self.finger_indices].sum()),
                "basket_contents": self.basket.contents()}

