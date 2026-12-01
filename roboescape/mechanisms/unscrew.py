"""Physical screw fastening for the ``unscrew_reveal`` atom.

The panel is a real hinged body held shut by a visible screw head.  A held
screwdriver only advances the screw when its visible tip is at the head and
its shaft points into the panel; the wrist rotation is accumulated as turns.
"""

import math
from dataclasses import dataclass

import numpy as np
from pxr import UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from roboescape.mechanisms import parts
from roboescape.sim.primitives import box, body, drive, joint, cylinder, printed

TURNS = 3.0
LEAD = 0.006
PANEL_WIDTH = 0.56
PANEL_DEPTH = 0.10
PANEL_HEIGHT = 0.62
LEAF_THICKNESS = 0.03
HINGE_RADIUS = 0.004
HINGE_CLEARANCE = 0.002
HINGE_OUTSET = 0.024
SCREW_SHAFT_RADIUS = 0.006
SCREW_HOLE_HALF_WIDTH = SCREW_SHAFT_RADIUS + 0.002
SCREW_GUIDE_OUTER = SCREW_HOLE_HALF_WIDTH + 0.004
SCREW_GUIDE_CENTER = 0.025
SCREW_GUIDE_DEPTH = 0.022
SCREW_SHAFT_CENTER = 0.0385
SCREW_SHAFT_LENGTH = 0.069
SCREW_STOP_CENTER = 0.077
SCREW_STOP_RADIUS = 0.010
SCREW_STOP_THICKNESS = 0.008
TOOL_TIP_LOCAL = np.array((0.096, 0.0, -0.009))  # leading edge of the 12 mm blade centred at x = 90 mm
# Centre of the recessed cross slot on the head's room-facing surface.
SLOT_FACE_Y = -0.003
SLOT_HALF_WIDTH = 0.002
MAX_TIP_GAP = 0.002
AXIS_COSINE = math.cos(math.radians(15.0))
SCREW_AXIS = np.array((0.0, 1.0, 0.0))
TOOL_AXIS = np.array((1.0, 0.0, 0.0))
TIP_CORNERS = np.array([(0.0, y, z) for y in (-0.0035, 0.0035) for z in (-0.0006, 0.0006)])


def panel(stage, name, pos, mats, content):
    """Build a wall-mounted enclosure with a captive screw and supported cover hinge."""
    x, y, z = pos
    width, depth, height = PANEL_WIDTH, PANEL_DEPTH, PANEL_HEIGHT
    # Put the rear of the 100 mm enclosure flush against the wall at anchor y + 60 mm.
    y += 0.06 - depth / 2
    root = parts._body(name)
    # The rear face is the wall-side face and remains on the room side of the wall;
    # the fixed backboard and its hinge mounts therefore have a real support behind
    # the moving cover.
    for side, sx in (("Left", -width / 2), ("Right", width / 2 + HINGE_OUTSET)):
        box(stage, f"{root}Carcass/{side}", [x + sx, y, z + height / 2], [0.02, depth, height], mats["metal"])
    box(stage, f"{root}Carcass/Top", [x + HINGE_OUTSET / 2, y, z + height],
        [width + HINGE_OUTSET, depth, 0.02], mats["metal"])
    box(stage, f"{root}Carcass/Bottom", [x + HINGE_OUTSET / 2, y, z + 0.01],
        [width + HINGE_OUTSET, depth, 0.02], mats["metal"])
    box(stage, f"{root}Carcass/Back", [x + HINGE_OUTSET / 2, y + depth / 2 - 0.010, z + height / 2],
        [width + HINGE_OUTSET, 0.02, height], mats["metal"])

    leaf_y = y - depth / 2 - 0.017
    body(stage, root, [x, leaf_y, z + height / 2], 4.0)
    # Stop the cover short of the hinge axis. The gap is occupied by the collars,
    # leaving the axle's clearance hole open instead of sending a rod through a
    # solid cover box. The centre is also a real square through-hole: four
    # colliding leaf pieces leave the captive screw shaft a 2 mm radial clearance.
    hinge_gap = 0.014
    leaf_width = width - hinge_gap
    UsdGeom.Xform.Define(stage, root + "/Leaf")
    leaf_min_x, leaf_max_x = -hinge_gap / 2 - leaf_width / 2, -hinge_gap / 2 + leaf_width / 2
    hole = SCREW_HOLE_HALF_WIDTH
    box(stage, root + "/Leaf/Left", [(leaf_min_x - hole) / 2, 0, 0],
        [-hole - leaf_min_x, LEAF_THICKNESS, height], mats["metal"])
    box(stage, root + "/Leaf/Right", [(leaf_max_x + hole) / 2, 0, 0],
        [leaf_max_x - hole, LEAF_THICKNESS, height], mats["metal"])
    frame_height = height / 2 - hole
    box(stage, root + "/Leaf/Bottom", [0, 0, -(height / 2 + hole) / 2],
        [2 * hole, LEAF_THICKNESS, frame_height], mats["metal"])
    box(stage, root + "/Leaf/Top", [0, 0, (height / 2 + hole) / 2],
        [2 * hole, LEAF_THICKNESS, frame_height], mats["metal"])
    hinge_joint = f"/World/Joints/{name}"
    hinge = joint(stage, UsdPhysics.RevoluteJoint, hinge_joint, None, root,
                  [x + width / 2, leaf_y, z + height / 2], [width / 2, 0, 0], "Z", (0, 0))
    drive(hinge, "angular", 0.0, 0.15, 2.0)
    part = parts.Part(name, "unscrew", root, hinge_joint, point=(), stage=stage, style="motor")

    # Fixed axle rods are supported from the chassis on the wall side. The moving
    # collars are four-sided square rings with 2 mm radial clearance around each
    # 4 mm axle, so the rod is visible and never occupies solid cover material.
    backboard = parts._body(name + "Backboard")
    hinge_z = (height / 2 - 0.08, -height / 2 + 0.08)
    for index, dz in enumerate(hinge_z):
        world_z = z + height / 2 + dz
        cylinder(stage, f"{backboard}/HingeAxle{index}", [x + width / 2, leaf_y, world_z],
                 HINGE_RADIUS, 0.12, "Z", mats["metal"])
        box(stage, f"{backboard}/HingeMount{index}",
            [x + width / 2 + HINGE_OUTSET / 2, leaf_y + depth / 2 - 0.014, world_z],
            [HINGE_OUTSET, 0.04, 0.08], mats["metal"])
        wall = 0.004
        hole = HINGE_RADIUS + HINGE_CLEARANCE
        outer = hole + wall
        for side, sx, sy, size in (
            ("Left", width / 2 - outer + wall / 2, 0, [wall, 2 * outer, 0.08]),
            ("Right", width / 2 + outer - wall / 2, 0, [wall, 2 * outer, 0.08]),
            ("Front", width / 2, -outer + wall / 2, [2 * outer - 2 * wall, wall, 0.08]),
            ("Back", width / 2, outer - wall / 2, [2 * outer - 2 * wall, wall, 0.08]),
        ):
            box(stage, f"{root}/HingeCollar{index}{side}", [sx, sy, dz], size, mats["metal"])
        box(stage, f"{root}/HingeBridge{index}", [width / 2 - outer - 0.004, 0, dz],
            [0.008, 2 * hole, 0.08], mats["metal"])

    # The cover opens, while the clue stays on the fixed backboard behind it.
    box(stage, backboard + "/Plate", [x, y + depth / 2 - 0.023, z + height / 2],
        [width - 0.04, 0.006, height - 0.04], mats["metal"])
    clue = printed(stage, backboard + "/Content", (x, y + depth / 2 - 0.0265, z + height / 2),
                   0.42, 0.30, parts.code_card(content, 0.42, 0.30))
    UsdGeom.Imageable(clue).MakeInvisible()
    part.content_path = backboard + "/Content"

    front_y = leaf_y - LEAF_THICKNESS / 2
    # The shank is the translating body. The visible head is a second body on a
    # revolute joint, so its slot follows the screwdriver's real wrist rotation
    # while the shank continues to follow the cover.
    screw_point = (x, front_y - 0.004, z + height / 2)
    screw_root = parts._body(name + "Screw")
    body(stage, screw_root, screw_point, 0.03)
    screw_head_root = parts._body(name + "ScrewHead")
    body(stage, screw_head_root, screw_point, 0.01)
    # The head has a 4 mm-deep open cross cavity: the rear disk starts at y=0,
    # the four face lands end at the -5 mm front plane, and only the dark floor
    # closes the slot at y=-1 mm.  The screwdriver therefore meets a recessed
    # collision floor instead of a raised cross bar or a solid disk.
    cylinder(stage, screw_head_root + "/Head", [0.0, 0.002, 0.0], 0.022, 0.004, "Y", mats["metal"])
    for label, sx, sz in (("NW", -0.008, 0.008), ("NE", 0.008, 0.008),
                          ("SW", -0.008, -0.008), ("SE", 0.008, -0.008)):
        box(stage, screw_head_root + "/HeadFace" + label, [sx, -0.0005, sz], [0.012, 0.009, 0.012], mats["metal"])
    box(stage, screw_head_root + "/SlotHorizontal", [0.0, -0.0005, 0.0], [0.026, 0.001, 0.004], mats["rubber"])
    box(stage, screw_head_root + "/SlotVertical", [0.0, -0.0005, 0.0], [0.004, 0.001, 0.026], mats["rubber"])
    # The shaft begins at the head's rear face, runs through the cover hole, and
    # ends in a larger captive stop. At the full 18 mm slide the stop meets the
    # rear guide ring while the shaft still overlaps the cover hole.
    cylinder(stage, screw_root + "/Shaft", [0.0, SCREW_SHAFT_CENTER, 0.0],
             SCREW_SHAFT_RADIUS, SCREW_SHAFT_LENGTH, "Y", mats["metal"])
    cylinder(stage, screw_root + "/Stop", [0.0, SCREW_STOP_CENTER, 0.0],
             SCREW_STOP_RADIUS, SCREW_STOP_THICKNESS, "Y", mats["metal"])
    guide_wall = SCREW_GUIDE_OUTER - SCREW_HOLE_HALF_WIDTH
    for label, sx, sz, size in (
            ("Left", -SCREW_GUIDE_OUTER + guide_wall / 2, 0,
             [guide_wall, SCREW_GUIDE_DEPTH, 2 * SCREW_GUIDE_OUTER]),
            ("Right", SCREW_GUIDE_OUTER - guide_wall / 2, 0,
             [guide_wall, SCREW_GUIDE_DEPTH, 2 * SCREW_GUIDE_OUTER]),
            ("Bottom", 0, -SCREW_GUIDE_OUTER + guide_wall / 2,
             [2 * SCREW_HOLE_HALF_WIDTH, SCREW_GUIDE_DEPTH, guide_wall]),
            ("Top", 0, SCREW_GUIDE_OUTER - guide_wall / 2,
             [2 * SCREW_HOLE_HALF_WIDTH, SCREW_GUIDE_DEPTH, guide_wall])):
        box(stage, root + "/ScrewGuide" + label, [sx, SCREW_GUIDE_CENTER, sz], size, mats["metal"])
    screw_joint = f"/World/Joints/{name}Screw"
    slide = joint(stage, UsdPhysics.PrismaticJoint, screw_joint, root, screw_root,
                  [0.0, screw_point[1] - leaf_y, 0.0], [0, 0, 0],
                  "Y", (-LEAD * TURNS, 0.0))
    slide.GetCollisionEnabledAttr().Set(True)
    drive(slide, "linear", 200.0, 10.0, 5.0)
    screw_rotation_joint = f"/World/Joints/{name}ScrewHead"
    rotation = joint(stage, UsdPhysics.RevoluteJoint, screw_rotation_joint, screw_root, screw_head_root,
                     [0, 0, 0], [0, 0, 0], "Y")
    drive(rotation, "angular", 20.0, 5.0, 2.0)

    part.screw_root = screw_root
    part.screw_joint = screw_joint
    part.screw_head_root = screw_head_root
    part.screw_rotation_joint = screw_rotation_joint
    part.screw_point = screw_point
    part.point = screw_point
    return part


def _extension(part, turns, rotation_deg):
    drive_api = UsdPhysics.DriveAPI.Apply(part.stage.GetPrimAtPath(part.screw_joint), "linear")
    drive_api.GetTargetPositionAttr().Set(-LEAD * turns)
    rotation_api = UsdPhysics.DriveAPI.Apply(part.stage.GetPrimAtPath(part.screw_rotation_joint), "angular")
    rotation_api.GetTargetPositionAttr().Set(float(rotation_deg))


def measured_head(part, sample):
    """Centre of the visible slot from the screw rigid body's actual world pose."""
    position, quaternion = sample["poses"][part.screw_head_root]
    rotation = Rotation.from_quat(np.asarray(quaternion)[[1, 2, 3, 0]])
    return np.asarray(position, dtype=float) + rotation.apply(SLOT_FACE_Y * SCREW_AXIS)


def measured_axis(part, sample):
    """World screw axis from the captive screw body's current orientation."""
    _, quaternion = sample["poses"][part.screw_head_root]
    rotation = Rotation.from_quat(np.asarray(quaternion)[[1, 2, 3, 0]])
    return rotation.apply(SCREW_AXIS)


def tool_tip(position, rotation):
    """World position of the visible screwdriver tip, including its handle-frame offset."""
    return np.asarray(position, dtype=float) + rotation.apply(TOOL_TIP_LOCAL)


@dataclass
class State:
    """Accumulated turns for one screw action instance."""

    part: object
    tool: str
    released: bool = False
    turns: float = 0.0
    rotation_angle: float = 0.0
    previous: Rotation | None = None

    def update(self, sample):
        position, quaternion = sample["poses"][self.tool]
        rotation = Rotation.from_quat(np.asarray(quaternion)[[1, 2, 3, 0]])
        axis = rotation.apply(TOOL_AXIS)
        tip = tool_tip(position, rotation)
        offset = tip - measured_head(self.part, sample)
        screw_axis = measured_axis(self.part, sample)
        axial = float(np.dot(offset, screw_axis))
        radial = offset - axial * screw_axis
        engaged = (abs(axial) < MAX_TIP_GAP and np.linalg.norm(radial) <= SLOT_HALF_WIDTH
                   and float(np.dot(axis, screw_axis)) >= AXIS_COSINE)
        if engaged:
            # Every corner of the blade's leading edge must fit inside the recessed cross.
            # A blade across two of the raised face lands cannot transfer a turn.
            _, head_q = sample["poses"][self.part.screw_head_root]
            head_rotation = Rotation.from_quat(np.asarray(head_q)[[1, 2, 3, 0]])
            corners = head_rotation.inv().apply(offset + rotation.apply(TIP_CORNERS))
            engaged = bool(np.all(np.abs(corners[:, 1]) < MAX_TIP_GAP)
                           and np.all(np.minimum(np.abs(corners[:, 0]), np.abs(corners[:, 2])) <= SLOT_HALF_WIDTH))
        if engaged and self.previous is not None:
            delta = float(np.dot((self.previous.inv() * rotation).as_rotvec(), TOOL_AXIS))
            # With the head on the -Y side, counter-clockwise loosening is negative about the +Y axis.
            new_turns = float(np.clip(self.turns - delta / (2.0 * math.pi), 0.0, TURNS))
            turn_change = new_turns - self.turns
            if abs(turn_change) > 1e-6:
                self.turns = new_turns
                # A clipped signed turn increment drives the visible head back
                # during a real tightening stroke and leaves it at the physical
                # end stop when a further stroke is outside the mechanism range.
                self.rotation_angle -= 2.0 * math.pi * turn_change
                _extension(self.part, self.turns, math.degrees(self.rotation_angle))
        self.previous = rotation if engaged else None
        extension_ok = -sample["joints"][self.part.screw_joint] >= LEAD * TURNS - 0.0005
        head_angle = sample["joints"][self.part.screw_rotation_joint]
        target_angle = math.degrees(self.rotation_angle)
        rotation_ok = abs(head_angle - target_angle) <= 8.0
        return self.turns >= TURNS and extension_ok and rotation_ok
