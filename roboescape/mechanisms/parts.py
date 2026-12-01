"""Parametric physical templates, one per object role, for procedurally built levels.

Each part authors its USD prims and exposes:
- ``facts(sample)``: symbolic facts observed from a physics sample;
- ``unlock()`` for lockable parts, called when an atom grants ``open``; how a door then opens is its ``style``
  (scenes.procedural.door_style): ``motor`` swings itself open, ``auto`` once the robot comes within AUTO_REACH
  while not inside its swing (``in_swing``),
  ``push`` swings freely to be pushed, ``handle`` swings freely once its lever is pressed HANDLE_TURNED down,
  ``oneway`` opens like ``auto`` but only for a robot in its ``entry`` room, and shuts and latches behind it;
- trigger geometry (``point``) used by the bridge to detect atom actions.

A sample is ``{"joints": {joint_path: position}, "bodies": {body_path: (x, y, z)},
"pressed": {button_path, ...}, "turns": {joint_path: accumulated_turns}}``, filled by
the simulator each control step. Angles are degrees, lengths metres.
"""

import math
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

from roboescape.mechanisms import laser
from roboescape.sim.primitives import FONT, body, box, collider, cylinder, drive, joint, material, printed, prism, transform

OPEN_FRACTION = 0.7       # container counts as open past 70 % of its travel
FLIP_REVEALED = 120     # flip panel lifted past horizontal: its back (the clue) faces the room
FLIP_HELD = 140         # where the catch holds a revealed flip panel (the reference controller lifts it this far)
DOOR_OPEN = 60.0          # hinged door/cabinet counts as open past this angle
AUTO_REACH = 1.8          # an unlocked automatic door opens with the chassis within this of the doorway centre ...
SWING_CLEAR = 1.45        # ... unless the chassis is this close on the side the leaf swings to (presence sensor)
HANDLE_TURNED = 30.0      # a handle door's latch frees with its lever pressed this far down
SLOT_TOLERANCE = 0.03     # item centre within 3 cm (horizontally) of the socket centre, resting on its floor
PLATE_PRESSED = 0.008     # load plate pressed down by 8 mm
CRANK_TURNS = 3.0         # crank powers its device after three turns
LEVER_PULLED = 60.0
GATE_OPEN = 55.0          # a latch lever's thumbturn turned this far frees the lever ...
GATE_CLOSE = 25.0         # ... and turned back within this, with the lever within LEVER_HOME, locks it again
LEVER_HOME = 12.0
KEY_REACH = 0.12          # a magnet or tool within 12 cm of its reader or target
CARD_REACH = 0.15         # an access card within 15 cm of its reader: held face on, the hand's width keeps it that far
DIAL_TURNED = 80.0        # dial turned about a quarter turn either way shows its clue
SLIDER_SET = 0.7          # slider pushed past 70 % of its rail
VIEW_REACH = 0.2          # chassis within 20 cm of a viewpoint's floor mark
PRONG_WIDTH = 0.024       # a plug's square prong
# Shape board (board_unlock): a piece is a 12 mm plate with a grasp knob; a pocket's rim follows the piece outline
# pushed out by POCKET_CLEAR, so a piece drops in only turned to the pocket's orientation (modulo its symmetry), and
# no piece fits another shape's pocket.
PIECE_PLATE, PIECE_KNOB_R, PIECE_KNOB_H = 0.012, 0.011, 0.05   # the knob clears the fingers of the plate
PIECE_HEIGHT = PIECE_PLATE + PIECE_KNOB_H
POCKET_CLEAR, POCKET_RIM, POCKET_HALF, POCKET_PITCH = 0.004, 0.014, 0.076, 0.16
POCKET_CHAMFER = 0.006    # the rim's inner wall flares this much wider at its top, guiding a piece a little off in
SHAPE_SYMMETRY = {"star": 2 * math.pi / 5, "square": math.pi / 2, "circle": 0.0, "triangle": 2 * math.pi / 3,
                  "hexagon": math.pi / 3}   # rotation that maps the outline onto itself (circle: any)
KEY_PITCH = 0.06          # keypad key spacing: 28 mm gaps between caps, closed fingertips span ~40 mm
# The colour key set (roboescape.tasks.generate KEYSETS): keys are plain caps of these colours.
KEY_COLORS = {"红": (0.8, 0.06, 0.04), "橙": (0.95, 0.4, 0.02), "黄": (0.95, 0.82, 0.05), "绿": (0.05, 0.6, 0.15),
              "青": (0.05, 0.75, 0.85), "蓝": (0.04, 0.15, 0.75), "紫": (0.45, 0.1, 0.6), "白": (0.93, 0.93, 0.93),
              "黑": (0.02, 0.02, 0.02), "粉": (0.98, 0.5, 0.75)}
# Keypad looks: housing colour and finish, cap colour and shape, the colour printed on caps.
KEYPAD_STYLES = {
    "steel": {"housing": (0.55, 0.57, 0.6), "metallic": 0.9, "cap": (0.9, 0.9, 0.87), "shape": "round", "ink": "#111"},
    "office": {"housing": (0.82, 0.83, 0.8), "metallic": 0.0, "cap": (0.12, 0.13, 0.15), "shape": "square", "ink": "#f4f4f4"},
    "safety": {"housing": (0.95, 0.63, 0.05), "metallic": 0.0, "cap": (0.05, 0.05, 0.05), "shape": "round", "ink": "#f2b705"},
    "vault": {"housing": (0.07, 0.08, 0.09), "metallic": 0.3, "cap": (0.72, 0.6, 0.35), "shape": "square", "ink": "#111"},
}
# UV torch lens in its rigid body's frame, emitting along local +X.
UV_LENS = (0.047, 0.0, -0.010)
UV_HALF_ANGLE = 25.0
UV_PRINT_WIDTH = 0.20
RESET = "↺"               # keypad reset key: clears the entry and the key lights
CODE_LENGTH = 3           # keypad codes (roboescape.tasks.generate): the display has a slot per character
# Key centres (dx, dz) from the keypad centre, ten glyph keys then the reset key: a phone grid (reset bottom left)
# or two rows of five (reset centred below).
KEYPAD_LAYOUTS = {
    "grid": [((i % 3 - 1) * KEY_PITCH, (1.5 - i // 3) * KEY_PITCH) for i in range(9)]
            + [(0.0, -1.5 * KEY_PITCH), (-KEY_PITCH, -1.5 * KEY_PITCH)],
    "rows": [((i % 5 - 2) * KEY_PITCH, (0.5 - i // 5) * KEY_PITCH) for i in range(10)] + [(0.0, -1.5 * KEY_PITCH)],
}


@dataclass
class Part:
    name: str
    kind: str
    root: str
    joint: str | None = None
    travel: float = 0.0
    point: tuple = ()
    seat: tuple = ()
    accepts: tuple = ()
    keys: tuple = ()          # keypad: (glyph, dx, dz) per physical key
    stage: object = field(default=None, repr=False)
    style: str = "motor"      # a door's opening (see unlock)
    armed: bool = False       # an unlocked automatic or handle door not yet opened or freed
    lamps: tuple = ()         # a door's status lamps over the doorway, one per side (door_lamp)
    button_cap: str | None = None
    cap_materials: dict = field(default_factory=dict, repr=False)
    swing: tuple = ()         # a door's leaf swings towards this horizontal direction
    entry: str = ""           # a one-way door: the room it opens from
    passing: bool = False     # a one-way door opened for the robot, to shut once it is through
    shutting: bool = False    # a one-way door swinging shut, to latch and re-arm once closed
    screw_root: str | None = None
    screw_joint: str | None = None
    screw_head_root: str | None = None
    screw_rotation_joint: str | None = None
    screw_point: tuple = ()
    content_path: str | None = None
    laser_spec: object = field(default=None, repr=False)
    laser_hit_path: str | None = None
    gate_joint: str | None = None   # a latch lever's thumbturn
    gate_point: tuple = ()
    gate_open: bool = False

    def in_swing(self, base):
        """Whether a chassis at ``base`` (x, y) is where this door's opening leaf would strike it."""
        dx, dy = base[0] - self.seat[0], base[1] - self.seat[1]
        return dx * self.swing[0] + dy * self.swing[1] > 0 and math.hypot(dx, dy) < SWING_CLEAR

    def facts(self, sample):
        if self.kind == "drawer":
            done = -sample["joints"][self.joint] >= OPEN_FRACTION * self.travel
            return {("open" if done else "closed", self.name)}
        if self.kind in ("cabinet", "door", "unscrew"):
            return {("open", self.name)} if abs(sample["joints"][self.joint]) >= DOOR_OPEN else set()
        if self.kind == "flip":
            return {("revealed", self.name)} if abs(sample["joints"][self.joint]) >= FLIP_REVEALED else set()  # -180 reads as +180
        if self.kind == "socket":
            seated = [i for i in self.accepts if _seated(sample["bodies"][_body(i)], self.seat)]
            return {("filled", self.name)} | {("at", i, self.name) for i in seated} if seated else set()
        if self.kind == "pocket":
            seated = [i for i in self.accepts if _in_pocket(sample["bodies"][_body(i)], self.seat)]
            return {("filled", self.name)} | {("at", i, self.name) for i in seated} if seated else set()
        if self.kind == "plate":   # only an accepted item left resting on it loads it: a hand pressing it, or holding the item on it, does not
            on = {("at", i, self.name) for i in self.accepts
                  if all(abs(a - b) < 0.2 for a, b in zip(sample["bodies"][_body(i)][:2], self.seat[:2]))
                  and sample["bodies"][_body(i)][2] < self.seat[2] + 0.1 and i not in sample["carried"]}
            return on | ({("filled", self.name)} if on and -sample["joints"][self.joint] >= PLATE_PRESSED else set())
        if self.kind == "dial":
            return {("revealed", self.name)} if abs(sample["joints"][self.joint]) >= DIAL_TURNED else set()
        if self.kind == "button":
            return {("pressed", self.name)} if self.root in sample["pressed"] else set()
        return set()

    def unlock(self):
        """Release the lock. A push door swings freely; an automatic or handle door waits for the robot (the
        simulator calls open() or free()); a motor door or cabinet opens at once. Its lamps turn green."""
        self.signal(True)
        if self.style == "push":
            self.free()
        elif self.style in ("auto", "handle", "oneway"):
            self.armed = True
        else:
            self.open()

    def open(self):
        """The leaf motor swings a cabinet towards the room and a door away from it.
        A cabinet leaf swings over the arm that presented the fob, so its motor is weak: it stalls on the hand
        instead of shoving the robot, and finishes opening once the hand is withdrawn."""
        prim = self.stage.GetPrimAtPath(self.joint)
        sign = -1.0 if self.kind == "door" else 1.0
        prim.GetAttribute("physics:lowerLimit" if self.kind == "door" else "physics:upperLimit").Set(100.0 * sign)
        motor = UsdPhysics.DriveAPI(prim, "angular")
        motor.GetStiffnessAttr().Set(50.0)
        motor.GetDampingAttr().Set(5.0 if self.kind == "door" else 0.1)
        motor.GetMaxForceAttr().Set(200.0 if self.kind == "door" else 3.0)
        motor.GetTargetPositionAttr().Set(95.0 * sign)
        self.armed = False
        self.passing = self.style == "oneway"

    def shut(self):
        """A one-way door swings shut behind the robot; the simulator latches it once closed and re-arms it for the
        entry side."""
        motor = UsdPhysics.DriveAPI(self.stage.GetPrimAtPath(self.joint), "angular")
        motor.GetMaxForceAttr().Set(40.0)
        motor.GetTargetPositionAttr().Set(0.0)
        self.passing, self.shutting = False, True

    def free(self):
        """A door's leaf swings freely away from its room, damped like a door closer without the spring."""
        prim = self.stage.GetPrimAtPath(self.joint)
        prim.GetAttribute("physics:lowerLimit").Set(-100.0)
        motor = UsdPhysics.DriveAPI(prim, "angular")
        motor.GetDampingAttr().Set(0.3)
        motor.GetMaxForceAttr().Set(6.0)
        self.armed = False

    def lock(self):
        """Swing the leaf shut gently (it may meet the robot in the doorway); latch() re-engages it once closed.
        Its lamps turn red."""
        self.armed = False
        self.signal(False)
        motor = UsdPhysics.DriveAPI(self.stage.GetPrimAtPath(self.joint), "angular")
        motor.GetMaxForceAttr().Set(40.0)
        motor.GetTargetPositionAttr().Set(0.0)

    def lit_surface(self, path):
        """Resolve the drawn lamp or key surface in a bare or dressed room."""
        prim = self.stage.GetPrimAtPath(path)
        if UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
            # Rounded boxes and smooth cylinders keep their analytic collider as a hidden twin.
            suffix = "_Smooth" if prim.IsA(UsdGeom.Cylinder) else "_Rounded"
            prim = self.stage.GetPrimAtPath(path + suffix)
        return prim

    def signal(self, unlocked):
        for lamp in self.lamps:
            for color, lit in (("Red", not unlocked), ("Green", unlocked)):
                lens = self.lit_surface(f"{lamp}/{color}")
                material = UsdShade.Material(self.stage.GetPrimAtPath(
                    f"/World/Materials/Lamp{color}{'' if lit else 'Off'}"))
                UsdShade.MaterialBindingAPI(lens).Bind(material)

    def catch(self):
        """Hold a lifted flip panel up (a catch above the hinge), so its back stays in view once it is let go."""
        drive = UsdPhysics.DriveAPI(self.stage.GetPrimAtPath(self.joint), "angular")
        drive.GetTargetPositionAttr().Set(-FLIP_HELD)
        drive.GetStiffnessAttr().Set(0.05)   # N·m per degree: 0.5 N·m 10 degrees off, against ~0.3 N·m of gravity

    def show(self):
        """Light a display's screen: its printed content appears."""
        path = self.content_path or self.root + "Content"
        UsdGeom.Imageable(self.stage.GetPrimAtPath(path)).MakeVisible()

    def hide(self):
        path = self.content_path or self.root + "Content"
        UsdGeom.Imageable(self.stage.GetPrimAtPath(path)).MakeInvisible()

    def laser_feedback(self, hit, point):
        """Show a transient spot at the current reflected-ray intersection."""
        image = UsdGeom.Imageable(self.stage.GetPrimAtPath(self.laser_hit_path))
        if hit:
            # The spot belongs to the actual incoming face returned by laser.hit
            # (the target's +Y face), not the room-side display/content plane.
            transform(image.GetPrim(), point)
            image.MakeVisible()
        else:
            image.MakeInvisible()

    def light(self, key, on):
        """Illuminate a pressed key cap and restore its original material on reset."""
        cap = self.lit_surface(f"{self.root}Key{key}/Cap")
        binding = UsdShade.MaterialBindingAPI(cap)
        if on:
            if key not in self.cap_materials:
                self.cap_materials[key] = binding.GetDirectBinding().GetMaterial()
            binding.Bind(UsdShade.Material.Get(self.stage, "/World/Materials/KeyGlow"))
        else:
            binding.Bind(self.cap_materials[key])

    def glow(self):
        cap = self.lit_surface(self.button_cap)
        UsdShade.MaterialBindingAPI(cap).Bind(UsdShade.Material.Get(self.stage, "/World/Materials/ButtonGlow"))

    def show_entry(self, entry):
        """Show a keypad's entry (key indices in the order taken) on its display, one glyph per code slot."""
        for slot in range(CODE_LENGTH):
            for key in range(len(self.keys) - 1):
                image = UsdGeom.Imageable(self.stage.GetPrimAtPath(f"{self.root}Entry{slot}_{key}"))
                image.MakeVisible() if slot < len(entry) and entry[slot] == key else image.MakeInvisible()

    def jam(self):
        """Cover a keypad's display with LOCKED for good."""
        UsdGeom.Imageable(self.stage.GetPrimAtPath(self.root + "Jammed")).MakeVisible()

    def interlock(self, sample):
        """A latch lever's thumbturn gates its lever (the simulator calls this each control step): the lever's hinge
        is held at rest until the thumbturn is past GATE_OPEN, and locks again only with the thumbturn back within
        GATE_CLOSE and the lever home."""
        gate = abs(sample["joints"][self.gate_joint])
        opened = gate >= GATE_OPEN or self.gate_open and not (gate <= GATE_CLOSE and sample["joints"][self.joint] <= LEVER_HOME)
        if opened != self.gate_open:
            self.gate_open = opened
            self.stage.GetPrimAtPath(self.joint).GetAttribute("physics:upperLimit").Set(90.0 if opened else 0.0)

    def latch(self):
        prim = self.stage.GetPrimAtPath(self.joint)
        prim.GetAttribute("physics:lowerLimit" if self.kind == "door" else "physics:upperLimit").Set(0.0)


def _body(name):
    return "/World/Parts/" + name


def _seated(p, seat):
    return math.hypot(p[0] - seat[0], p[1] - seat[1]) < SLOT_TOLERANCE and 0 < p[2] - seat[2] < 0.08


def _in_pocket(p, seat):
    """A piece down on its pocket floor: centred within 1 cm and not resting on the rim (14 mm higher)."""
    return math.hypot(p[0] - seat[0], p[1] - seat[1]) < 0.01 and abs(p[2] - seat[2] - PIECE_HEIGHT / 2) < 0.006


def _near(p, q, tol):
    return sum((a - b) ** 2 for a, b in zip(p, q)) <= tol ** 2


def drawer(stage, name, pos, mats, size=(0.5, 0.4, 0.18), travel=0.3):
    """Cabinet carcass on the floor with a drawer sliding out along -Y (towards the room)."""
    x, y, z = pos
    w, d, h = size
    root = _body(name)
    for side, sx in (("Left", -w / 2), ("Right", w / 2)):
        box(stage, f"{root}Carcass/{side}", [x + sx, y, z + h / 2], [0.02, d, h], mats["wood"])
    box(stage, f"{root}Carcass/Top", [x, y, z + h + 0.01], [w + 0.02, d, 0.02], mats["wood"])
    box(stage, f"{root}Carcass/Back", [x, y + d / 2, z + h / 2], [w, 0.02, h], mats["wood"])
    body(stage, root, [x, y, z + 0.02], 1.5)
    box(stage, root + "/Bottom", [0, 0, 0], [w - 0.04, d - 0.04, 0.01], mats["wood"])
    box(stage, root + "/Front", [0, -d / 2 + 0.01, h / 2 - 0.02], [w - 0.06, 0.02, h - 0.02], mats["wood"])   # 1 cm side clearance
    box(stage, root + "/BackWall", [0, d / 2 - 0.03, h / 2 - 0.02], [w - 0.04, 0.01, h - 0.06], mats["wood"])
    cylinder(stage, root + "/Handle", [0, -d / 2 - 0.03, h / 2 - 0.02], 0.012, 0.14, "X", mats["metal"])
    path = f"/World/Joints/{name}"
    slider = joint(stage, UsdPhysics.PrismaticJoint, path, None, root, [x, y, z + 0.02], [0, 0, 0], "Y", (-travel, 0))
    drive(slider, "linear", 0.0, 4.0, 20.0)
    return Part(name, "drawer", root, path, travel, point=(x, y - d / 2 - 0.03, z + h / 2), seat=(x, y, z + 0.025), stage=stage)


def hinged(stage, name, pos, mats, reader, size=(0.4, 0.4, 0.6), kind="cabinet", leaf="metal", style="motor"):
    """Locked hinged cabinet (or, with kind='door', a doorway leaf in a wall running along X); unlock()
    swings it open.

    A red fob reader is drawn only when a key or magnet opens it (reader=True): on a leaf opened
    some other way it is a false cue. Its point is the reader spot either way.
    """
    x, y, z = pos
    w, d, h = size
    root = _body(name)
    if kind == "cabinet":
        for side, sx in (("Left", -w / 2), ("Right", w / 2)):
            box(stage, f"{root}Carcass/{side}", [x + sx, y, z + h / 2], [0.02, d, h], mats["metal"])
        box(stage, f"{root}Carcass/Top", [x, y, z + h], [w, d, 0.02], mats["metal"])
        box(stage, f"{root}Carcass/Bottom", [x, y, z + 0.01], [w, d, 0.02], mats["metal"])
        box(stage, f"{root}Carcass/Back", [x, y + d / 2, z + h / 2], [w, 0.02, h], mats["metal"])
    leaf_y = y - d / 2 - 0.017
    body(stage, root, [x, leaf_y, z + h / 2], 4.0 if kind == "cabinet" else 8.0)
    box(stage, root + "/Leaf", [0, 0, 0], [w, 0.03, h], mats[leaf])
    reader_z = -0.12 if kind == "cabinet" else 0.75 - h / 2   # door reader at 0.75 m
    if reader:
        box(stage, root + "/Keyhole", [-w / 2 + 0.1, -0.02, reader_z], [0.03, 0.01, 0.04], mats["red"], False)
    path = f"/World/Joints/{name}"
    # Hinge on the right edge: positive angles swing the free (left) edge towards -Y, negative towards +Y.
    hinge = joint(stage, UsdPhysics.RevoluteJoint, path, None, root,
                  [x + w / 2, leaf_y, z + h / 2], [w / 2, 0, 0], "Z", (0, 0))
    drive(hinge, "angular", 0.0, 0.15, 2.0)
    keyhole = (x - w / 2 + 0.1, leaf_y - 0.02, z + h / 2 + reader_z)
    if style == "handle":   # lever on the room (-Y) face at 1 m, 7 cm from the free edge, pointing at the hinge
        pivot = [x - w / 2 + 0.07, leaf_y - 0.065, 1.0]
        body(stage, root + "Handle", pivot, 0.15)
        box(stage, root + "Handle/Lever", [0.058, 0, 0], [0.13, 0.018, 0.02], mats["metal"])
        cylinder(stage, root + "Handle/Neck", [0, 0.025, 0], 0.009, 0.05, "Y", mats["metal"])
        # pressing the lever's end down turns it to positive angles about +Y; a spring returns it
        lever = joint(stage, UsdPhysics.RevoluteJoint, path + "Handle", root, root + "Handle",
                      [pivot[0] - x, pivot[1] - leaf_y, pivot[2] - z - h / 2], [0, 0, 0], "Y", (0, 45))
        drive(lever, "angular", 0.04, 0.002, 5.0)
    return Part(name, kind, root, path, point=keyhole, seat=(x, y, z + 0.02), stage=stage, style=style,
                swing=(0.0, 1.0) if kind == "door" else ())


LAMP_Z = 2.28   # door status lamps, over the doorway (2.1 m) beside an EXIT sign


def door_lamp(stage, root, centre, out, mats):
    """Status lamp on the wall face at ``centre`` (facing the room ``out`` points into), over a doorway: a housing with
    a red lens over a green one, like a signal head. While the door is locked the red one is lit and the green dark;
    once it is unlocked and may be opened, the other way round."""
    x, y = centre
    nx, ny = out
    box(stage, root + "/Housing", [x + nx * 0.02, y + ny * 0.02, LAMP_Z], [0.04 if nx else 0.08, 0.04 if ny else 0.08, 0.16],
        mats["metal"])
    # A lit lens's glow stays below the exposure's white point, so it reads red
    # or green rather than white; the same physical lens switches to a dark
    # tint when unlit.
    for color, dz, rgb, glow in (("Red", 0.037, (0.9, 0.04, 0.02), (0.6, 0.012, 0.006)),
                                 ("Green", -0.037, (0.05, 0.85, 0.08), (0.0, 0.5, 0.03))):
        on = material(stage, "Lamp" + color, rgb, roughness=0.2)
        UsdShade.Shader(stage.GetPrimAtPath(str(on.GetPath()) + "/Shader")).CreateInput(
            "emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*glow))
        off = material(stage, "Lamp" + color + "Off", tuple(0.12 * c for c in rgb), roughness=0.2)
        disc = UsdGeom.Cylinder.Define(stage, f"{root}/{color}")
        disc.CreateRadiusAttr(0.026)
        disc.CreateHeightAttr(0.0024)
        disc.CreateAxisAttr("X" if nx else "Y")
        transform(disc.GetPrim(), [x + nx * 0.0412, y + ny * 0.0412, LAMP_Z + dz])
        UsdShade.MaterialBindingAPI.Apply(disc.GetPrim()).Bind(on if color == "Red" else off)
        # One physical lens remains visible in both states; signal() switches
        # only its material, so no render-only duplicate can be uncovered or
        # overlap the colliding surface.
        collider(disc.GetPrim(), mats["metal"])
    return root


def side_door(stage, name, pos, mats, width, height, style="motor"):
    """Doorway leaf in a wall running along Y, hinged at its -Y edge; unlock() swings it into +X."""
    x, y, z = pos
    root = _body(name)
    body(stage, root, [x, y, z + height / 2], 8.0)
    box(stage, root + "/Leaf", [0, 0, 0], [0.03, width, height], mats["metal"])
    path = f"/World/Joints/{name}"
    hinge = joint(stage, UsdPhysics.RevoluteJoint, path, None, root,
                  [x, y - width / 2, z + height / 2], [0, -width / 2, 0], "Z", (0, 0))
    drive(hinge, "angular", 0.0, 0.15, 2.0)
    return Part(name, "door", root, path, seat=(x, y, z + 0.02), stage=stage, style=style, swing=(1.0, 0.0))


def socket(stage, name, pos, mats, accepts, color, rim):
    """Open-top receptacle on a pedestal, its cup walls ``rim`` high; an accepted item seated inside fills it."""
    x, y, z = pos
    root = _body(name)
    box(stage, root + "/Pedestal", [x, y, z + 0.3], [0.2, 0.2, 0.6], mats["metal"])
    for side, (dx, dy, sx, sy) in {"N": (0, 0.055, 0.13, 0.02), "S": (0, -0.055, 0.13, 0.02),
                                    "E": (0.055, 0, 0.02, 0.13), "W": (-0.055, 0, 0.02, 0.13)}.items():
        box(stage, f"{root}/Wall{side}", [x + dx, y + dy, z + 0.6 + rim / 2], [sx, sy, rim], mats[color])
    return Part(name, "socket", root, seat=(x, y, z + 0.6), accepts=tuple(accepts), stage=stage)   # seat = cup floor


def gearbox(stage, name, pos, mats):
    """Device on a pedestal with an empty gear seat between four pegs; a gear set on the seat drives it."""
    x, y, z = pos
    root = _body(name)
    box(stage, root + "/Pedestal", [x, y, z + 0.3], [0.2, 0.2, 0.6], mats["metal"])
    for i, (dx, dy) in enumerate(((0.05, 0.05), (0.05, -0.05), (-0.05, 0.05), (-0.05, -0.05))):
        cylinder(stage, f"{root}/Peg{i}", [x + dx, y + dy, z + 0.615], 0.006, 0.03, "Z", mats["green"])
    return Part(name, "gearbox", root, seat=(x, y, z + 0.6), stage=stage)


def dial(stage, name, pos, mats, content=None):
    """Wall dial: a vertical bar handle on a +-120 degree hinge about the wall normal. With ``content`` (a reveal
    dial, valve or drum) a quarter turn swings a shutter on the disc off the printed content; without, it is a knob."""
    x, y, z = pos
    root = _body(name)
    box(stage, root + "Face", [x, y + 0.04, z], [0.2, 0.04, 0.2], mats["white"])
    body(stage, root, [x, y, z], 0.2)
    box(stage, root + "/Disc", [0, 0.005, 0], [0.1, 0.02, 0.1], mats["metal"])
    if content:
        printed(stage, root + "Clue", (x + 0.065, y + 0.0195, z + 0.075), 0.06, 0.03, code_card(content, 0.06, 0.03))
        box(stage, root + "/Shutter", [0.065, 0.012, 0.0725], [0.075, 0.004, 0.055], mats["metal"], False)   # off the clue after a quarter turn
    box(stage, root + "/Bar", [0, -0.035, 0], [0.03, 0.03, 0.12], mats["red"])
    path = f"/World/Joints/{name}"
    pivot = joint(stage, UsdPhysics.RevoluteJoint, path, None, root, [x, y, z], [0, 0, 0], "Y", (-120, 120))
    drive(pivot, "angular", 0.0, 0.1, 1.0)          # stays where it is left
    return Part(name, "dial", root, path, point=(x, y - 0.035, z), stage=stage)   # point = bar centre


def laser_mirror(stage, name, pos, mats, content):
    """Wall-mounted mirror with its own emitter and finite target face.

    The mirror body rotates about the vertical axis.  The source and target are
    fixed in the same optical assembly, so multiple mirrors in one room never
    share a target or a wall slot.
    """
    anchor_x, anchor_y, anchor_z = pos
    # Keep the authored W1/W2 anchor while bringing the whole optical assembly
    # 18 cm into the room.  The full ±75-degree mirror sweep then clears the
    # real north wall; source, target, grasp point, and oracle geometry all use
    # this shifted physical pivot.
    spec = laser.layout((anchor_x, anchor_y - 0.18, anchor_z))
    x, y, z = spec.pivot
    root = _body(name)
    mirror_mat = material(stage, f"LaserMirror_{name}", (0.12, 0.16, 0.18), roughness=0.12, metallic=0.95)
    body(stage, root, [x, y, z], 0.45)
    box(stage, root + "/Mirror", [0, 0, 0], [laser.MIRROR_WIDTH, 0.018, laser.MIRROR_HEIGHT], mirror_mat)
    # The lower bracket overlaps the mirror's rear edge and the handle collar;
    # it remains below the optical aperture, so it is a real support rather than
    # a hidden ray filter.
    box(stage, root + "/HandleMount", [0, -0.025, -0.145], [0.07, 0.07, 0.08], mats["metal"])
    cylinder(stage, root + "/Handle", list(spec.handle_offset), 0.022, 0.18, "Z", mats["red"])

    # The assembly is authored 6 cm inside the north wall.  This fixed frame is
    # the actual wall mount: its back plate touches the room-side wall face,
    # the boom reaches the coaxial upper bearing, and both fixed optical boxes
    # hang from the same collision-enabled rail.  All rail geometry stays above
    # z=1.1, the two optical segments, and the Panda's lower handle approach.
    mount_root = f"/World/LaserMounts/{name}"
    UsdGeom.Xform.Define(stage, mount_root)
    wall_y = anchor_y + 0.06
    # Keep the wall plate above the full mirror sweep (the mirror top is z+0.14)
    # rather than hiding a moving-edge penetration inside the wall.
    box(stage, mount_root + "/WallPlate", [x, wall_y - 0.015, z + 0.42], [0.44, 0.03, 0.36], mats["metal"])
    box(stage, mount_root + "/MirrorBoom", [x + 0.08, (y + wall_y) / 2, z + 0.35],
        [0.06, wall_y - y, 0.08], mats["metal"])

    # A square bearing seat leaves a 2 mm radial clearance around the rotating
    # axle.  The axle is a child of the mirror body, so it remains genuinely
    # coaxial with the existing revolute joint while the seat stays fixed.
    cylinder(stage, root + "/UpperAxle", [0, 0, 0.14], 0.028, 0.12, "Z", mats["metal"])
    for label, dx, dy, sx, sy in (
            ("BearingLeft", -0.045, 0.0, 0.03, 0.08),
            ("BearingRight", 0.045, 0.0, 0.03, 0.08),
            ("BearingFront", 0.0, -0.045, 0.06, 0.03),
            ("BearingBack", 0.0, 0.045, 0.06, 0.03)):
        box(stage, f"{mount_root}/{label}", [x + dx, y + dy, z + 0.21], [sx, sy, 0.08], mats["metal"])
    for label, dx in (("BearingUprightLeft", -0.045), ("BearingUprightRight", 0.045)):
        box(stage, f"{mount_root}/{label}", [x + dx, y, z + 0.30], [0.03, 0.03, 0.10], mats["metal"])
    box(stage, mount_root + "/BearingTop", [x, y, z + 0.36], [0.12, 0.10, 0.03], mats["metal"])

    # Source and target boxes are both tied into the rail.  The source hanger
    # meets its top face; the target hanger and short side arm meet the target's
    # top/left edge, keeping the adjacent W2 station clear.
    source_y = spec.source[1]
    tx, ty, tz = spec.target
    target_y = spec.target[1]
    rail_z = z + 0.30
    box(stage, mount_root + "/SourceRail", [x, (source_y + wall_y) / 2, rail_z],
        [0.06, wall_y - source_y, 0.08], mats["metal"])
    box(stage, mount_root + "/SourceHanger", [x, source_y, z + 0.16], [0.06, 0.06, 0.24], mats["metal"])
    target_left = tx - (spec.target_width + 0.08) / 2
    box(stage, mount_root + "/TargetArm", [(x + target_left) / 2, target_y, z + 0.15],
        [target_left - x + 0.06, 0.06, 0.04], mats["metal"])

    target_root = f"/World/LaserTargets/{name}"
    UsdGeom.Xform.Define(stage, target_root)
    source_path = target_root + "/Source"
    source_mat = material(stage, f"LaserSource_{name}", (0.9, 0.02, 0.01), roughness=0.2)
    source_shader = UsdShade.Shader(stage.GetPrimAtPath(str(source_mat.GetPath()) + "/Shader"))
    source_shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(8.0, 0.02, 0.01))
    box(stage, source_path, spec.source, [0.08, 0.08, 0.08], source_mat)

    target_path = target_root + "/Target"
    box(stage, target_path, spec.target, [spec.target_width + 0.08, laser.TARGET_DEPTH, spec.target_height + 0.08], mats["metal"])
    screen_y = ty - laser.TARGET_DEPTH / 2 - 0.0005
    box(stage, target_root + "/Screen", [tx, screen_y, tz],
        [spec.target_width, 0.001, spec.target_height], mats["rubber"])
    content_path = target_root + "/Content"
    printed(stage, content_path, (tx, screen_y - 0.001, tz),
            spec.target_width - 0.04, spec.target_height - 0.04, code_card(content, spec.target_width - 0.04,
                                                                            spec.target_height - 0.04))
    UsdGeom.Imageable(stage.GetPrimAtPath(content_path)).MakeInvisible()

    glow = material(stage, f"LaserHit_{name}", (0.95, 0.04, 0.01), roughness=0.15)
    glow_shader = UsdShade.Shader(stage.GetPrimAtPath(str(glow.GetPath()) + "/Shader"))
    glow_shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(12.0, 0.05, 0.01))
    hit_root = target_root + "/Hit"
    transform(UsdGeom.Xform.Define(stage, hit_root).GetPrim(), spec.target)
    patch = UsdGeom.Mesh.Define(stage, hit_root + "/Patch")
    angles = [2 * math.pi * i / 24 for i in range(24)]
    patch.CreatePointsAttr([Gf.Vec3f(0.035 * math.cos(a), 0.0003, -0.035 * math.sin(a)) for a in angles])
    patch.CreateFaceVertexCountsAttr([len(angles)])
    patch.CreateFaceVertexIndicesAttr(list(range(len(angles))))
    patch.CreateSubdivisionSchemeAttr("none")
    UsdShade.MaterialBindingAPI.Apply(patch.GetPrim()).Bind(glow)
    UsdGeom.Imageable(stage.GetPrimAtPath(hit_root)).MakeInvisible()

    path = f"/World/Joints/{name}"
    pivot = joint(stage, UsdPhysics.RevoluteJoint, path, None, root, [x, y, z], [0, 0, 0], "Z", (-75, 75))
    drive(pivot, "angular", 0.0, 0.08, 0.5)
    return Part(name, "laser_mirror", root, path, point=(x + spec.handle_offset[0], y + spec.handle_offset[1], z + spec.handle_offset[2]),
                stage=stage, content_path=content_path, laser_spec=spec, laser_hit_path=hit_root)


def slider(stage, name, pos, mats, travel=0.2):
    """Wall rail with a block sliding along +X from its left stop; a post on the block is the grip. It stays where left."""
    x, y, z = pos
    root = _body(name)
    box(stage, root + "Rail", [x, y + 0.045, z], [travel + 0.1, 0.03, 0.08], mats["metal"])
    left = (x - travel / 2, y, z)
    body(stage, root, left, 0.2)
    box(stage, root + "/Block", [0, 0.01, 0], [0.05, 0.04, 0.07], mats["yellow"])
    cylinder(stage, root + "/Post", [0, -0.04, 0], 0.012, 0.06, "Y", mats["red"])
    path = f"/World/Joints/{name}"
    rail = joint(stage, UsdPhysics.PrismaticJoint, path, None, root, list(left), [0, 0, 0], "X", (0, travel))
    drive(rail, "linear", 0.0, 4.0, 20.0)
    return Part(name, "slider", root, path, travel, point=(left[0], y - 0.04, z), stage=stage)   # point = post centre


def plate(stage, name, pos, mats, accepts=()):
    """Floor load plate on a stiff spring; a heavy item pushes it down."""
    x, y, z = pos
    root = _body(name)
    body(stage, root, [x, y, z + 0.03], 0.2)
    box(stage, root + "/Top", [0, 0, 0], [0.4, 0.4, 0.04], mats["yellow"])
    path = f"/World/Joints/{name}"
    spring = joint(stage, UsdPhysics.PrismaticJoint, path, None, root, [x, y, z + 0.03], [0, 0, 0], "Z", (-0.015, 0))
    drive(spring, "linear", 1000.0, 60.0, 400.0)   # 1 kg presses ~12 mm, 0.3 kg ~5 mm
    return Part(name, "plate", root, path, seat=(x, y, z + 0.06), accepts=tuple(accepts), stage=stage)


def flip_panel(stage, name, pos, mats, content):
    """Wall plate hanging from a horizontal hinge; lifting its knob out and up shows ``content`` printed on its back."""
    x, y, z = pos
    root = _body(name)
    body(stage, root, [x, y, z], 0.4)
    box(stage, root + "/Plate", [0, 0, 0], [0.3, 0.02, 0.2], mats["white"])
    # printed upside down on the wall side: it reads upright once the plate is flipped up
    # Keep the clue 1.9 mm from the visible hardboard backing after dressing.
    printed(stage, root + "/Clue", (0, 0.0114, 0), 0.26, 0.16, code_card(content, 0.26, 0.16).rotate(180), (0.0, 1.0))
    cylinder(stage, root + "/Knob", [0, -0.04, -0.07], 0.012, 0.06, "Y", mats["red"])
    path = f"/World/Joints/{name}"
    hinge = joint(stage, UsdPhysics.RevoluteJoint, path, None, root, [x, y, z + 0.1], [0, 0, 0.1], "X", (-180, 0))
    drive(hinge, "angular", 0.0, 0.05, 1.0)
    return Part(name, "flip", root, path, point=(x, y, z + 0.1), stage=stage)


def crank(stage, name, pos, mats):
    """Wall-mounted hand crank on an unlimited hinge with a free-spinning grip; turns are accumulated by the simulator."""
    x, y, z = pos
    root = _body(name)
    box(stage, root + "Housing", [x, y + 0.06, z], [0.2, 0.08, 0.2], mats["metal"])
    # Counterweighted so arm plus grip (0.05 kg at 0.14 m) have no gravity torque.
    UsdPhysics.MassAPI(body(stage, root, [x, y, z], 0.5)).CreateCenterOfMassAttr((-0.014, 0.0, 0.0))
    box(stage, root + "/Arm", [0.07, 0, 0], [0.16, 0.02, 0.03], mats["yellow"])
    grip = body(stage, root + "Grip", [x + 0.14, y - 0.05, z], 0.05)
    cylinder(stage, root + "Grip/Shape", [0, 0, 0], 0.015, 0.08, "Y", mats["rubber"])
    path = f"/World/Joints/{name}"
    hinge = joint(stage, UsdPhysics.RevoluteJoint, path, None, root, [x, y, z], [0, 0, 0], "Y")
    # Damped, capped at 0.02 N m: it no longer freewheels after the hand lets go, and the residual imbalance (~0.005 N m)
    # only creeps it by ~0.1 deg/s. A 0.2 N m cap slipped the grip on the oracle's hand circle in 10 of 41 crank levels.
    drive(hinge, "angular", 0.0, 0.05, 0.02)
    joint(stage, UsdPhysics.RevoluteJoint, path + "Grip", root, str(grip.GetPath()), [0.14, -0.05, 0], [0, 0, 0], "Y")
    return Part(name, "crank", root, path, point=(x, y, z), stage=stage)


def lever(stage, name, pos, mats):
    x, y, z = pos
    root = _body(name)
    box(stage, root + "Base", [x, y + 0.04, z], [0.12, 0.04, 0.2], mats["metal"])
    UsdPhysics.MassAPI(body(stage, root, [x, y, z], 0.3)).CreateCenterOfMassAttr((0.0, 0.0, 0.0))  # stays where left
    cylinder(stage, root + "/Arm", [0, 0, 0.12], 0.012, 0.24, "Z", mats["red"])
    path = f"/World/Joints/{name}"
    pivot = joint(stage, UsdPhysics.RevoluteJoint, path, None, root, [x, y, z], [0, 0, 0], "X", (0, 90))
    drive(pivot, "angular", 0.0, 0.1, 1.0)
    return Part(name, "lever", root, path, point=(x, y, z), stage=stage)


def latch_lever(stage, name, pos, mats):
    """Lever with a safety thumbturn 22 cm to its left and 15 cm up (its turned bar clears the hand on the lever): the lever cannot leave its rest
    position until the thumbturn (a bar on a +-120 degree hinge about the wall normal, staying where left) is turned
    past GATE_OPEN (Part.interlock)."""
    x, y, z = pos
    part = lever(stage, name, pos, mats)
    part.stage.GetPrimAtPath(part.joint).GetAttribute("physics:upperLimit").Set(0.0)
    gx, gz = x - 0.22, z + 0.15
    root = part.root + "Gate"
    box(stage, root + "Base", [gx, y + 0.04, gz], [0.14, 0.04, 0.2], mats["metal"])
    body(stage, root, [gx, y, gz], 0.2)
    box(stage, root + "/Disc", [0, 0.009, 0], [0.07, 0.02, 0.07], mats["white"])   # 1 mm off the base
    box(stage, root + "/Bar", [0, -0.026, 0], [0.03, 0.05, 0.09], mats["yellow"])
    part.gate_joint = part.joint + "Gate"
    pivot = joint(stage, UsdPhysics.RevoluteJoint, part.gate_joint, None, root, [gx, y, gz], [0, 0, 0], "Y", (-120, 120))
    drive(pivot, "angular", 0.0, 0.1, 1.0)          # stays where it is left
    part.gate_point = (gx, y - 0.035, gz)           # where a dial's bar is held
    return part


def bar(stage, name, pos, mats, length=1.2):
    """Beam lying across a doorway from a hinge at ``pos`` (its left end) into a cradle at its right end; lifting the
    free end swings it up about the wall normal (negative angles). Counterweighted at the hinge, it stays where left."""
    x, y, z = pos
    root = _body(name)
    box(stage, root + "Hinge", [x, y + 0.03, z], [0.08, 0.02, 0.12], mats["metal"], False)
    box(stage, root + "Cradle", [x + length - 0.04, y + 0.03, z - 0.02], [0.08, 0.02, 0.1], mats["metal"], False)
    UsdPhysics.MassAPI(body(stage, root, [x, y, z], 1.5)).CreateCenterOfMassAttr((0.0, 0.0, 0.0))
    box(stage, root + "/Beam", [length / 2, 0, 0], [length, 0.04, 0.06], mats["wood"])
    path = f"/World/Joints/{name}"
    hinge = joint(stage, UsdPhysics.RevoluteJoint, path, None, root, [x, y, z], [0, 0, 0], "Y", (-95, 0))
    drive(hinge, "angular", 0.0, 0.5, 2.0)
    return Part(name, "bar", root, path, point=(x, y, z), stage=stage)   # point = hinge


def button(stage, name, pos, mats, travel=0.009, radius=0.045):
    x, y, z = pos
    root = _body(name)
    box(stage, root + "Housing", [x, y + 0.05, z], [3.5 * radius, 0.04, 3.5 * radius], mats["white"])
    # The physical cap switches to this material once pressed (see glow).
    lit = material(stage, "ButtonGlow", (0.2, 1.0, 0.3))
    UsdShade.Shader(stage.GetPrimAtPath(str(lit.GetPath()) + "/Shader")).CreateInput(
        "emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(2.0, 12.0, 3.0))
    body(stage, root, [x, y, z], 0.06)
    cylinder(stage, root + "/Cap", [0, 0, 0], radius, 0.035, "Y", mats["blue"])
    path = f"/World/Joints/{name}"
    spring = joint(stage, UsdPhysics.PrismaticJoint, path, None, root, [x, y, z], [0, 0, 0], "Y", (0, travel))
    drive(spring, "linear", 220.0, 3.0, 10.0)
    return Part(name, "button", root, path, point=(x, y, z), stage=stage, button_cap=root + "/Cap")


def keypad(stage, name, pos, keys, style, layout):
    """Keypad of spring keys under a code display: key i < 10 shows glyph keys[i] (printed, or as the cap colour for
    the colour set), key 10 is the red RESET key, placed by KEYPAD_LAYOUTS[layout]. A pressed key switches its
    colliding cap to the glowing material."""
    keys = list(keys) + [RESET]
    x, y, z = pos
    look = KEYPAD_STYLES[style]
    root = _body(name)
    centres = KEYPAD_LAYOUTS[layout]
    half_w = max(abs(dx) for dx, _ in centres) + 0.045
    top, bottom = max(dz for _, dz in centres) + 0.04, min(dz for _, dz in centres) - 0.04
    screen = top + 0.03
    housing = material(stage, f"Keypad_{style}", look["housing"], roughness=0.35, metallic=look["metallic"])
    # 48 mm deep, its face 12 mm behind the key fronts' rest plane minus travel: caps never touch it
    box(stage, root + "Housing", [x, y + 0.036, z + (screen + 0.03 + bottom) / 2], [2 * half_w, 0.048, screen + 0.03 - bottom], housing)
    width = 2 * half_w - 0.04
    display = Image.new("RGBA", (480, 120), (8, 30, 18, 255))
    for slot in range(CODE_LENGTH):
        ImageDraw.Draw(display).text((480 * (slot + 1) / (CODE_LENGTH + 1), 100), "_", "#3dff7a", ImageFont.truetype(FONT, 80), anchor="ms")
    printed(stage, root + "Display", (x, y + 0.0115, z + screen), width, 0.04, display)
    # the entry so far: slot s shows the glyph of the s-th key taken (one hidden print per slot and key, see show_entry)
    for slot in range(CODE_LENGTH):
        sx = x + width * ((slot + 1) / (CODE_LENGTH + 1) - 0.5)
        for i, glyph in enumerate(keys[:-1]):
            image = printed(stage, f"{root}Entry{slot}_{i}", (sx, y + 0.0105, z + screen + 0.003), 0.028, 0.028,
                            _glyph(glyph, "#3dff7a") if glyph not in KEY_COLORS else _disc(KEY_COLORS[glyph]))
            UsdGeom.Imageable(image).MakeInvisible()
    # shown in front of the entry once the keypad has jammed (see jam)
    jammed = Image.new("RGBA", (480, 120), (120, 8, 8, 255))
    ImageDraw.Draw(jammed).text((240, 60), "LOCKED", "#ff4a3d", ImageFont.truetype(FONT, 80), anchor="mm")
    UsdGeom.Imageable(printed(stage, root + "Jammed", (x, y + 0.0095, z + screen), width, 0.04, jammed)).MakeInvisible()
    glow = material(stage, "KeyGlow", (1.0, 0.85, 0.3))
    UsdShade.Shader(stage.GetPrimAtPath(str(glow.GetPath()) + "/Shader")).CreateInput(
        "emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(12.0, 9.0, 2.5))
    for i, (glyph, (dx, dz)) in enumerate(zip(keys, centres)):
        key = f"{name}Key{i}"
        body(stage, _body(key), [x + dx, y, z + dz], 0.06)
        color = (0.75, 0.05, 0.03) if glyph == RESET else KEY_COLORS.get(glyph, look["cap"])
        cap = material(stage, "KeyCap_" + "_".join(f"{round(c * 100)}" for c in color), color, roughness=0.4)
        if look["shape"] == "round":
            cylinder(stage, _body(key) + "/Cap", [0, -0.0075, 0], 0.016, 0.02, "Y", cap)
        else:
            box(stage, _body(key) + "/Cap", [0, -0.0075, 0], [0.032, 0.02, 0.032], cap)
        if glyph not in KEY_COLORS:
            printed(stage, _body(key) + "/Glyph", (0, -0.018, 0), 0.022, 0.022, _glyph(glyph, "#fff" if glyph == RESET else look["ink"]))
        spring = joint(stage, UsdPhysics.PrismaticJoint, "/World/Joints/" + key, None, _body(key), [x + dx, y, z + dz], [0, 0, 0], "Y", (0, 0.006))
        drive(spring, "linear", 220.0, 3.0, 10.0)
    return Part(name, "keypad", root, point=(x, y, z), keys=tuple((g, dx, dz) for g, (dx, dz) in zip(keys, centres)), stage=stage)


def _glyph(glyph, ink):
    image = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    ImageDraw.Draw(image).text((64, 66), glyph, ink, ImageFont.truetype(FONT, 96), anchor="mm")
    return image


def _disc(color):
    image = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    ImageDraw.Draw(image).ellipse([16, 16, 112, 112], tuple(round(255 * c) for c in color), "#3dff7a", 6)
    return image


def code_card(code, width, height):
    """A white card (4 px/mm) showing a code: characters in black, colour-set keys as colour discs."""
    image = Image.new("RGBA", (round(width * 4000), round(height * 4000)), "white")
    draw = ImageDraw.Draw(image)
    w, h = image.size
    draw.rectangle([3, 3, w - 4, h - 4], outline="#222", width=max(2, h // 40))
    return _draw_code(image, code, "black")


def _draw_code(image, code, ink):
    draw = ImageDraw.Draw(image)
    w, h = image.size
    cell = w / (len(code) + 1)
    size = min(round(0.6 * h), round(0.75 * cell))
    font = ImageFont.truetype(FONT, size)
    for i, ch in enumerate(code):
        cx = cell * (i + 1)
        if ch in KEY_COLORS:
            r = size / 2
            draw.ellipse([cx - r, h / 2 - r, cx + r, h / 2 + r], tuple(round(255 * c) for c in KEY_COLORS[ch]), "#222", max(2, h // 60))
        else:
            draw.text((cx, h / 2), ch, ink, font, anchor="mm")
    return image


def uv_sheet(stage, name, pos, mats, content):
    x, y, z = pos
    root = _body(name)
    box(stage, root + "Backing", (x, y + 0.03, z), (0.25, 0.06, 0.14), mats["white"])
    point = (x, y - 0.0005, z)
    # Only the ink appears. The paper and its illumination remain visible in both states.
    glyphs = _draw_code(Image.new("RGBA", (round(4000 * UV_PRINT_WIDTH), 440)), content, "#45ffd4")
    ink = printed(stage, root + "Content", point, UV_PRINT_WIDTH, 0.11, glyphs)
    mat, _ = UsdShade.MaterialBindingAPI(ink).ComputeBoundMaterial()
    shader = UsdShade.Shader(stage.GetPrimAtPath(str(mat.GetPath()) + "/Shader"))
    texture = UsdShade.Shader(stage.GetPrimAtPath(str(mat.GetPath()) + "/Print"))
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(), "rgb")
    UsdGeom.Imageable(ink).MakeInvisible()
    return Part(name, "uv_sheet", root, point=point, stage=stage)


def display(stage, name, pos, mats, content, lit, reader=False):
    """Wall screen in a frame showing printed ``content``; unless ``lit`` the screen is dark until show(). With
    ``reader`` a red pad below it is where a held tool (lamp, filter, slide...) is presented: ``point`` is the pad."""
    x, y, z = pos
    root = _body(name)
    box(stage, root + "Frame", [x, y + 0.04, z], [0.34, 0.04, 0.22], mats["metal"])
    box(stage, root + "Screen", [x, y + 0.0195, z], [0.3, 0.001, 0.18], mats["rubber"], False)
    content_prim = printed(stage, root + "Content", (x, y + 0.018, z), 0.28, 0.16, code_card(content, 0.28, 0.16))
    if not lit:
        UsdGeom.Imageable(content_prim).MakeInvisible()
    point = (x, y, z)
    if reader:
        box(stage, root + "Reader", [x, y + 0.01, z - 0.2], [0.08, 0.02, 0.08], mats["red"])
        point = (x, y - 0.02, z - 0.2)
    return Part(name, "display", root, point=point, stage=stage)


def viewpoint(stage, name, pos, mats, content, spot):
    """A dark ``display`` whose content shows when the chassis parks on a floor mark at ``spot`` (x, y): ``seat``."""
    part = display(stage, name, pos, mats, content, False)
    box(stage, part.root + "Spot", [spot[0], spot[1], 0.001], [0.3, 0.3, 0.002], mats["yellow"], False)   # tape on the floor
    part.seat = (spot[0], spot[1], 0.0)
    return part


def counter(stage, name, pos, mats, content):
    """A push button (a ``button`` part) under a dark display of the same name; pressing it lights the count."""
    x, y, z = pos
    display(stage, name, (x, y, z + 0.1), mats, content, False)
    return button(stage, name, (x, y, z - 0.12), mats)


def clock_face(time, diameter):
    """A round analog clock face (4 px/mm) stopped at ``time`` ("345" = 3:45): minute ticks, numerals 1-12, the
    hour hand between its hours by the minutes. Transparent outside the dial."""
    hour, minute = int(time[0]), int(time[1:])
    n = round(diameter * 4000)
    image = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    c, r = n / 2, n / 2 - 1
    draw.ellipse([c - r, c - r, c + r, c + r], "white", "#222", round(n / 90))

    def at(angle, radius):   # clockwise from 12 o'clock
        return c + radius * math.sin(angle), c - radius * math.cos(angle)

    for k in range(60):
        a = k * math.pi / 30
        draw.line([at(a, r * (0.84 if k % 5 == 0 else 0.9)), at(a, r * 0.95)], "#222", round(n / (110 if k % 5 == 0 else 280)))
    font = ImageFont.truetype(FONT, round(n * 0.1))
    for k in range(1, 13):
        draw.text(at(k * math.pi / 6, r * 0.7), str(k), "#111", font, anchor="mm")
    for angle, length, width in (((hour % 12 + minute / 60) * math.pi / 6, 0.45, n / 40), (minute * math.pi / 30, 0.78, n / 75)):
        draw.line([at(angle + math.pi, r * 0.12), at(angle, r * length)], "#111", round(width))
    draw.ellipse([c - n / 45, c - n / 45, c + n / 45, c + n / 45], "#111")
    return image


def clock(stage, name, pos, mats, time):
    """Stopped wall clock showing ``time`` (a clock_reveal code): a round case with the printed face in front."""
    x, y, z = pos
    root = _body(name)
    cylinder(stage, root + "Case", [x, y + 0.04, z], 0.15, 0.04, "Y", mats["metal"])
    printed(stage, root + "Content", (x, y + 0.018, z), 0.27, 0.27, clock_face(time, 0.27))
    return Part(name, "clock", root, point=(x, y, z), stage=stage)


def shape_outline(shape):
    """A piece's outline (counter-clockwise, centred, a star's tip and a triangle's apex towards +Y)."""
    if shape == "star":
        return [((0.046 if k % 2 == 0 else 0.023) * math.cos(math.pi / 2 + k * math.pi / 5),
                 (0.046 if k % 2 == 0 else 0.023) * math.sin(math.pi / 2 + k * math.pi / 5)) for k in range(10)]
    radius, count, phase = {"square": (0.03 * math.sqrt(2), 4, math.pi / 4), "circle": (0.036, 40, 0.0),
                            "triangle": (0.082 / math.sqrt(3), 3, math.pi / 2), "hexagon": (0.044, 6, 0.0)}[shape]
    return [(radius * math.cos(phase + 2 * math.pi * k / count), radius * math.sin(phase + 2 * math.pi * k / count))
            for k in range(count)]


def convex_pieces(shape):
    """The outline as convex polygons: a star is its inner pentagon and five tips."""
    points = shape_outline(shape)
    if shape != "star":
        return [points]
    return [points[1::2]] + [[points[k - 1], points[k], points[k + 1]] for k in range(0, 10, 2)]


def portable(stage, name, pos, mats, size=(0.06, 0.06, 0.1), mass=0.3, color="blue", prong=0.0, shape=None):
    """Graspable rigid object (key, item, battery, weight); a plug has a square prong this long on its +X face,
    so the usual pinch across Y holds it clear of the prong; a shape piece is a plate with a knob on top."""
    root = _body(name)
    body(stage, root, pos, mass)
    if shape:
        bottom = -PIECE_HEIGHT / 2
        for k, poly in enumerate(convex_pieces(shape)):
            prism(stage, f"{root}/Plate{k}", poly, bottom, bottom + PIECE_PLATE, mats[color])
        cylinder(stage, root + "/Knob", [0, 0, bottom + PIECE_PLATE + PIECE_KNOB_H / 2], PIECE_KNOB_R, PIECE_KNOB_H, "Z", mats["wood"])
        return Part(name, "portable", root, stage=stage)
    box(stage, root + "/Shape", [0, 0, 0], size, mats[color])
    if prong:
        box(stage, root + "/Prong", [size[0] / 2 + prong / 2, 0, 0], [prong, PRONG_WIDTH, PRONG_WIDTH], mats["metal"])
    return Part(name, "portable", root, stage=stage)


def _offset(points, d):
    """A counter-clockwise polygon pushed out by d, its corners mitred."""
    pts, out = np.asarray(points, float), []
    for k in range(len(pts)):
        normals = []
        for a, b in ((pts[k - 1], pts[k]), (pts[k], pts[(k + 1) % len(pts)])):
            e = (b - a) / np.linalg.norm(b - a)
            normals.append(np.array([e[1], -e[0]]))
        out.append(pts[k] + d * (normals[0] + normals[1]) / (1 + normals[0] @ normals[1]))
    return np.array(out)


def shape_board(stage, name, pos, mats, pockets):
    """A board on a stand with a pocket per (name, shape, accepts) in a row along X; returns the board and its pockets.
    A pocket's rim runs from the offset piece outline (its edges split every 8 mm) out to a square, as one convex
    solid per step, so the hole is exact; its inner wall flares by POCKET_CHAMFER to the rim's top."""
    x, y, z = pos
    root = _body(name)
    width = 2 * POCKET_HALF + POCKET_PITCH * (len(pockets) - 1) + 0.02
    box(stage, root + "/Base", [x, y, z + 0.01], [width, 2 * POCKET_HALF + 0.02, 0.02], mats["wood"])
    floor = z + 0.02
    made = {}
    for k, (pocket, shape, accepts) in enumerate(pockets):
        cx = x + (k - (len(pockets) - 1) / 2) * POCKET_PITCH
        hole, flare = (_offset(shape_outline(shape), d) for d in (POCKET_CLEAR, POCKET_CLEAR + POCKET_CHAMFER))
        inner, mouth = [], []
        for k in range(len(hole)):
            a, b = hole[k], hole[(k + 1) % len(hole)]
            steps = max(1, math.ceil(np.linalg.norm(b - a) / 0.008))
            inner += [a + (b - a) * t / steps for t in range(steps)]
            mouth += [flare[k] + (flare[(k + 1) % len(hole)] - flare[k]) * t / steps for t in range(steps)]
        outer = [p * POCKET_HALF / max(abs(p[0]), abs(p[1])) for p in inner]
        proot = _body(pocket)
        n = len(inner)
        for j in range(n):
            ring = lambda edge: [(cx + px, y + py) for px, py in (outer[j], outer[(j + 1) % n], edge[(j + 1) % n], edge[j])]
            prism(stage, f"{proot}/Rim{j}", ring(inner), floor, floor + POCKET_RIM, mats["metal"], ring(mouth))
        made[pocket] = Part(pocket, "pocket", proot, seat=(cx, y, floor), accepts=tuple(accepts), stage=stage)
    return Part(name, "board", root, seat=(x, y, floor), stage=stage), made


def fixture(stage, name, pos, mats):
    """Inert device (indicator box, distractor dial)."""
    root = _body(name)
    box(stage, root, [pos[0], pos[1], pos[2]], [0.2, 0.1, 0.2], mats["metal"])
    return Part(name, "fixture", root, point=(pos[0], pos[1] - 0.05, pos[2]), stage=stage)   # point = front face
