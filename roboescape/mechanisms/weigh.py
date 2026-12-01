"""Physical weighing mechanism used by ``weigh_reveal``.

The load cell is a rigid platform on a vertical spring.  Its numeric display is
computed from the platform displacement after tare, while the clue layer stays
hidden until the bound item is released onto the platform and the measured mass
matches that item's calibrated mass.
"""

import math
import atexit
import os
import tempfile

from PIL import Image, ImageDraw, ImageFont
from pxr import Sdf, UsdGeom, UsdPhysics, UsdShade

from roboescape.mechanisms.parts import Part, _body, code_card
from roboescape.sim.primitives import FONT, body, box, drive, joint, printed

GRAVITY = 9.81
SPRING_STIFFNESS = 240.0       # N/m; the platform displacement is the load signal
SPRING_DAMPING = 18.0          # N s/m; settles without making the load unreadable
SPRING_FORCE = 40.0            # N; enough for the platform and every generated item
PLATFORM_MASS = 0.05           # kg; removed by the empty-platform tare
PLATFORM_TRAVEL = 0.08         # m; larger than the 1 kg generated load at this spring rate
MIN_LOAD = 0.04                # kg; ignores residual spring/joint jitter around tare
MASS_TOLERANCE = 0.04          # kg; wider than the settled RTX readout error, narrower than class gaps
SETTLE_TIME = 0.3              # s of continuous support at the calibrated load before revealing the clue
SUPPORT_TOLERANCE = 0.003      # m; a settled visual bottom-to-platform gap is at most the 2 mm contact offset
PLATFORM_HALF_WIDTH = 0.14     # m; load has to be over the visible platform
CONTACT_NORMAL_Z = 0.5         # the item-platform contact must carry upward, not scrape a side wall
_READOUT_FILES = {}


def _remove_readouts():
    for path in _READOUT_FILES.values():
        os.unlink(path)


atexit.register(_remove_readouts)


def _mass_card(mass):
    image = Image.new("RGBA", (720, 180), (8, 18, 22, 255))
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(FONT, 118)
    draw.text((360, 91), f"{mass:.2f} kg", "#6dffd8", font=font, anchor="mm")
    return image


def _texture_input(prim):
    material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    texture = UsdShade.Shader(prim.GetStage().GetPrimAtPath(str(material.GetPath()) + "/Print"))
    return texture.GetInput("file")


class ScalePart(Part):
    """A spring platform with a tare-calibrated mass readout."""

    def __init__(self, name, root, joint_path, point, seat, stage, item, target_mass, item_half_height,
                 content_prim, readout_file):
        super().__init__(name, "scale", root, joint_path, PLATFORM_TRAVEL, point=point, seat=seat, stage=stage)
        self.item = item
        self.target_mass = float(target_mass)
        self.item_half_height = float(item_half_height)
        self.content_prim = content_prim
        self.readout_file = readout_file
        self.readout_input = _texture_input(readout_file)
        self.zero = None
        self.shown_mass = None
        self.stable_since = None
        UsdGeom.Imageable(content_prim).MakeInvisible()

    def reading(self, sample):
        position = sample["joints"][self.joint]
        if self.zero is None:
            self.zero = position
        return max(0.0, (self.zero - position) * SPRING_STIFFNESS / GRAVITY)

    def _item_supported(self, sample):
        position = sample["bodies"][_body(self.item)]
        if self.item in sample["carried"]:
            return False
        contacts = sample["scale_contacts"][self.name]["target_platform_headers"]
        if not any(point["normal"][2] >= CONTACT_NORMAL_Z and point["separation_m"] <= 0.0
                   for header in contacts for point in header["points"]):
            return False
        platform_top = self.seat[2] + sample["joints"][self.joint]
        bottom = position[2] - self.item_half_height
        return (math.hypot(position[0] - self.seat[0], position[1] - self.seat[1]) <= PLATFORM_HALF_WIDTH
                and abs(bottom - platform_top) <= SUPPORT_TOLERANCE)

    def update(self, sample):
        mass = self.reading(sample)
        shown_mass = round(mass, 2) if mass >= MIN_LOAD else 0.0
        if shown_mass != self.shown_mass:
            path = _READOUT_FILES.get(shown_mass)
            if path is None:
                with tempfile.NamedTemporaryFile(prefix="roboescape-scale-", suffix=".png", delete=False) as stream:
                    _mass_card(shown_mass).save(stream, format="PNG")
                    path = stream.name
                _READOUT_FILES[shown_mass] = path
            self.readout_input.Set(Sdf.AssetPath(path))
            self.shown_mass = shown_mass
        supported = self._item_supported(sample)
        if supported and mass >= MIN_LOAD and abs(mass - self.target_mass) <= MASS_TOLERANCE:
            if self.stable_since is None:
                self.stable_since = sample["time_s"]
        else:
            self.stable_since = None
        correct = self.stable_since is not None and sample["time_s"] - self.stable_since >= SETTLE_TIME
        UsdGeom.Imageable(self.content_prim).MakeVisible() if correct else UsdGeom.Imageable(self.content_prim).MakeInvisible()
        return mass, supported, correct

    def facts(self, sample):
        mass = sample["scale_loads"][self.name]
        return {("at", self.item, self.name)} if mass >= MIN_LOAD and self._item_supported(sample) else set()

    def show(self):
        UsdGeom.Imageable(self.content_prim).MakeVisible()

    def hide(self):
        UsdGeom.Imageable(self.content_prim).MakeInvisible()

    def correct(self, sample):
        return sample["scale_correct"][self.name]


def scale(stage, name, pos, mats, content, item, target_mass, item_half_height):
    """Build a colliding spring platform and a visible two-line mass/clue display."""
    x, y, z = pos
    y -= 0.22  # the W1 anchor is on the wall face; keep this deep body wholly in its room
    root = _body(name)
    # The central bore stays open through the four pieces of the load-cell housing.
    # The piston touches the underside of the tray and remains in the bore over the full stroke.
    base = f"/World/ScaleBases/{name}"
    half_width, bore_half, base_depth = 0.19, 0.0165, 0.115
    side_width = half_width - bore_half
    side_centre = (half_width + bore_half) / 2
    for label, dx, dy, width, depth in (
        ("Left", -side_centre, 0, side_width, 2 * half_width),
        ("Right", side_centre, 0, side_width, 2 * half_width),
        ("Front", 0, -side_centre, 2 * bore_half, side_width),
        ("Back", 0, side_centre, 2 * bore_half, side_width),
    ):
        box(stage, f"{base}/{label}", [x + dx, y + dy, z - base_depth / 2],
            [width, depth, base_depth], mats["metal"])
    box(stage, base + "/EndCap", [x, y, z - base_depth - 0.005], [0.06, 0.06, 0.01], mats["metal"])

    bracket = f"/World/ScaleBrackets/{name}"
    wall_face = y + 0.28
    box(stage, bracket + "/WallPlate", [x, wall_face - 0.025, z + 0.10], [0.38, 0.05, 0.50], mats["metal"])
    for side, dx in (("L", -0.14), ("R", 0.14)):
        # The top face of each wall bracket supports the bottom of the housing.
        box(stage, f"{bracket}/Shelf{side}", [x + dx, y + 0.135, z - base_depth - 0.02],
            [0.10, 0.23, 0.04], mats["metal"])

    body(stage, root, [x, y, z + 0.10], PLATFORM_MASS)
    box(stage, root + "/Platform", [0, 0, 0], [0.28, 0.28, 0.025], mats["yellow"])
    box(stage, root + "/Piston", [0, 0, -0.0675], [0.030, 0.030, 0.110], mats["metal"])
    joint_path = f"/World/Joints/{name}"
    spring = joint(stage, UsdPhysics.PrismaticJoint, joint_path, None, root,
                   [x, y, z + 0.10], [0, 0, 0], "Z", (-PLATFORM_TRAVEL, 0))
    drive(spring, "linear", SPRING_STIFFNESS, SPRING_DAMPING, SPRING_FORCE)

    display_root = f"/World/ScaleDisplays/{name}"
    display_y = y + 0.12  # fixed riser: the room-facing front of the platform stays clear for the gripper
    box(stage, display_root + "/Frame", [x, display_y, z + 0.30], [0.34, 0.04, 0.34], mats["metal"])
    column_x = x + 0.18  # clear of the 0.28 m moving platform while still overlapping the 0.38 m base
    box(stage, display_root + "/Column", [column_x, display_y, z + 0.0775], [0.06, 0.04, 0.155], mats["metal"])
    box(stage, display_root + "/Neck", [x + 0.09, display_y, z + 0.15], [0.18, 0.04, 0.04], mats["metal"])
    screen_y = y + 0.09925
    print_y = y + 0.0982  # 0.3 mm in front of the 1.5 mm backing, still within 2 mm of the frame
    box(stage, display_root + "/Screen", [x, screen_y, z + 0.38], [0.28, 0.0015, 0.12], mats["rubber"])
    readout = printed(stage, display_root + "/Readout", (x, print_y, z + 0.38), 0.25, 0.09, _mass_card(0.0))
    box(stage, display_root + "/ClueScreen", [x, screen_y, z + 0.25], [0.28, 0.0015, 0.10], mats["rubber"])
    clue = printed(stage, display_root + "/Content", (x, print_y, z + 0.25), 0.24, 0.085,
                   code_card(content, 0.24, 0.085))
    point = (x, y + 0.096, z + 0.31)
    seat = (x, y, z + 0.1125)
    return ScalePart(name, root, joint_path, point, seat, stage, item, target_mass, item_half_height, clue, readout)
