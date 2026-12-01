"""Escape-room props over the mechanism templates (roboescape.mechanisms.parts): render-only meshes, no physics.

Every collider, joint and prim path stays as parts.py authored it. A primitive this layer redraws is made
invisible (PhysX ignores visibility) and its replacement is a collider-free Mesh: children of the moving
rigid body for moving parts, so they follow the joint, and prims under /World/Realism/Props for static
housings. Colours that carry meaning (a red fob reader, a key's mark, a socket's class rim, an item's
class, a held tool's colour, a lever's red arm, a button's blue cap) are read from the part's own material
and kept. Run before geometry.apply, which then skips the hidden primitives.
"""

import hashlib
import math

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

from roboescape.mechanisms.parts import UV_HALF_ANGLE, UV_LENS
from roboescape.scenes.procedural import FIXTURES, FLOOR_ROW, HEIGHT, ROOM_Y, SHAPE_COLORS, WALL

from . import library, prints
from .materials import _set, _texture, connect_mdl, mdl_shader, preview_inputs
from .shapes import ALONG_X, TO_ROOM, author, box, cylinder, disc, gear, lathe, quad, rot, slab, torus

ROOT = "/World/Realism/Props"
LOOKS = "/World/Realism/Looks/Props"
T = Sdf.ValueTypeNames

# name -> OmniPBR spec. texture: library set (keep: its own colour, else a grey detail map x colour).
SPECS = {
    "steel": {"texture": "brushed_steel", "keep": True, "scale": 0.15, "roughness": 0.32, "metallic": 1.0},
    "chrome": {"texture": "chrome", "keep": True, "scale": 0.2, "roughness": 0.12, "metallic": 1.0},
    "brass": {"texture": "brass", "keep": True, "scale": 0.12, "roughness": 0.3, "metallic": 1.0},
    "wood": {"texture": "wood_table_worn", "keep": True, "scale": 0.45, "roughness": 0.55},
    "walnut": {"texture": "wood_table_001", "keep": True, "scale": 0.35, "roughness": 0.45, "tint": (0.55, 0.42, 0.33)},
    "diamond": {"texture": "diamond_plate", "keep": True, "scale": 0.2},
    "gunmetal": {"texture": "powder_coat_dark", "color": (0.06, 0.065, 0.07), "contrast": 0.5, "scale": 0.4,
                 "roughness": 0.45, "metallic": 0.4},
    "cast_green": {"texture": "painted_metal", "color": (0.09, 0.17, 0.12), "contrast": 0.35, "scale": 0.3, "roughness": 0.4},
    "machine_grey": {"texture": "painted_metal", "color": (0.22, 0.24, 0.24), "contrast": 0.3, "scale": 0.4, "roughness": 0.4},
    "enclosure_grey": {"texture": "painted_metal", "color": (0.62, 0.63, 0.6), "contrast": 0.2, "scale": 0.4, "roughness": 0.45},
    "black_plastic": {"texture": "plastic", "color": (0.018, 0.018, 0.02), "contrast": 0.3, "scale": 0.2, "roughness": 0.35},
    "bakelite": {"texture": "plastic", "color": (0.03, 0.02, 0.015), "contrast": 0.2, "scale": 0.2, "roughness": 0.18},
    "white_plastic": {"texture": "plastic", "color": (0.85, 0.85, 0.82), "contrast": 0.25, "scale": 0.2, "roughness": 0.35},
    "rubber": {"texture": "rubber", "color": (0.025, 0.025, 0.028), "contrast": 0.5, "scale": 0.1, "roughness": 0.85},
    "hardboard": {"texture": "wood_table_001", "keep": True, "scale": 0.5, "roughness": 0.7, "tint": (0.7, 0.58, 0.45)},
    "hazard": {"image": prints.hazard, "scale": 0.2, "roughness": 0.5},
    "glass_black": {"color": (0.008, 0.01, 0.012), "roughness": 0.05},
    "safety_yellow": {"texture": "plastic", "color": (0.9, 0.62, 0.03), "contrast": 0.25, "scale": 0.3, "roughness": 0.4},
    "frame_steel": {"texture": "painted_metal", "color": (0.2, 0.21, 0.21), "contrast": 0.3, "scale": 0.5, "roughness": 0.45},
}


def _token(text):
    return "".join(c if c.isalnum() else "_" for c in text)


class Props:
    def __init__(self, stage):
        self.stage = stage
        self.looks = {}

    # ---- materials ----
    def look(self, name, dynamic=False, **spec):
        """OmniPBR material for SPECS[name] (or `spec`), object-space projected for moving prims."""
        key = (name, dynamic)
        if key in self.looks:
            return self.looks[key]
        spec = {**SPECS.get(name, {}), **spec}
        path = f"{LOOKS}/{_token(name)}{'_obj' if dynamic else ''}"
        material = UsdShade.Material.Define(self.stage, path)
        shader = mdl_shader(self.stage, path + "/RealismMDL")
        color = Gf.Vec3f(*spec.get("color", (0.5, 0.5, 0.5)))
        if "texture" in spec:
            name_ = spec["texture"]
            if spec.get("keep"):
                _texture(shader, "diffuse_texture", library.texture(name_, "diff"), raw=False)
                _set(shader, "diffuse_tint", T.Color3f, Gf.Vec3f(*spec.get("tint", (1, 1, 1))))
            else:
                _texture(shader, "diffuse_texture", library.detail_albedo(name_, spec.get("contrast", 0.3)), raw=False)
                _set(shader, "albedo_brightness", T.Float, 2.0)
                _set(shader, "diffuse_tint", T.Color3f, color)
            rough, metal = library.texture(name_, "rough"), library.texture(name_, "metal")
            _texture(shader, "reflectionroughness_texture", rough, raw=True)
            _set(shader, "reflection_roughness_constant", T.Float, spec.get("roughness", 0.5))
            _set(shader, "reflection_roughness_texture_influence", T.Float, 0.6 if "roughness" in spec else 1.0)
            if spec.get("keep") and metal:
                _texture(shader, "metallic_texture", metal, raw=True)
                _set(shader, "metallic_texture_influence", T.Float, 1.0)
            else:
                _set(shader, "metallic_constant", T.Float, float(spec.get("metallic", 0.0)))
            _texture(shader, "normalmap_texture", library.texture(name_, "nor_gl"), raw=True)
            _set(shader, "bump_factor", T.Float, spec.get("normal", 0.6))
        elif "image" in spec or "uv_image" in spec:
            image = spec.get("image") or spec["uv_image"]
            _texture(shader, "diffuse_texture", prints.save(image() if callable(image) else image), raw=False)
            _set(shader, "reflection_roughness_constant", T.Float, spec.get("roughness", 0.5))
            _set(shader, "metallic_constant", T.Float, float(spec.get("metallic", 0.0)))
            if "tint" in spec:
                _set(shader, "diffuse_tint", T.Color3f, Gf.Vec3f(*spec["tint"]))
        else:
            _set(shader, "diffuse_color_constant", T.Color3f, color)
            _set(shader, "reflection_roughness_constant", T.Float, spec.get("roughness", 0.5))
            _set(shader, "metallic_constant", T.Float, float(spec.get("metallic", 0.0)))
        if "opacity" in spec:
            _set(shader, "enable_opacity", T.Bool, True)
            _set(shader, "opacity_constant", T.Float, spec["opacity"])
        if "emissive" in spec:
            _set(shader, "enable_emission", T.Bool, True)
            _set(shader, "emissive_color", T.Color3f, Gf.Vec3f(*spec["emissive"]))
            _set(shader, "emissive_intensity", T.Float, spec.get("intensity", 400.0))
        if "uv_image" not in spec:   # meshes without UVs: box projection
            _set(shader, "project_uvw", T.Bool, True)
            _set(shader, "world_or_object", T.Bool, not dynamic)
            tiles = 1.0 / spec.get("scale", 0.3)   # texture_scale multiplies coordinates: one tile per `scale` metres
            _set(shader, "texture_scale", T.Float2, Gf.Vec2f(tiles, tiles))
        connect_mdl(material, shader)
        self.looks[key] = material
        return material

    def painted(self, color, dynamic, gloss=0.4, texture="painted_metal"):
        name = f"paint_{texture}_" + "_".join(f"{round(c * 100)}" for c in color) + f"_{round(gloss * 100)}"
        return self.look(name, dynamic, texture=texture, color=color, contrast=0.3, scale=0.25, roughness=gloss)

    def glow(self, color, intensity=600.0):
        name = "glow_" + "_".join(f"{round(c * 100)}" for c in color) + f"_{round(intensity)}"
        return self.look(name, False, color=color, roughness=0.3, emissive=color, intensity=intensity)

    def printed(self, name, image, dynamic, roughness=0.5, metallic=0.0):
        return self.look(name, dynamic, uv_image=image, roughness=roughness, metallic=metallic)

    # ---- prims ----
    def put(self, parent, name, shape, material):
        return author(self.stage, f"{parent}/Look{_token(name)}", shape, material)

    def static(self, owner):
        path = f"{ROOT}/{_token(owner)}"
        if not self.stage.GetPrimAtPath(path):
            UsdGeom.Xform.Define(self.stage, path)
        return path

    def hide(self, *paths):
        for path in paths:
            UsdGeom.Imageable(self.stage.GetPrimAtPath(path)).MakeInvisible()
            self.stage.GetPrimAtPath(path).SetCustomDataByKey("realism:replaced", True)   # collision.py retires its collider

    def rebind(self, path, material):
        UsdShade.MaterialBindingAPI(self.stage.GetPrimAtPath(path)).Bind(material)

    def exists(self, path):
        return self.stage.GetPrimAtPath(path).IsValid()

    def origin(self, path):
        m = UsdGeom.Xformable(self.stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        return np.array(m.ExtractTranslation())

    def local(self, path):
        """Translation of a prim in its parent's frame."""
        m = UsdGeom.Xformable(self.stage.GetPrimAtPath(path)).GetLocalTransformation()
        return np.array(m.ExtractTranslation())

    def size(self, path):
        for op in UsdGeom.Xformable(self.stage.GetPrimAtPath(path)).GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeScale:
                return np.array(op.Get(), dtype=float)
        raise KeyError(f"{path} has no scale op")

    def color(self, path):
        material = UsdShade.MaterialBindingAPI(self.stage.GetPrimAtPath(path)).GetDirectBinding().GetMaterial()
        return preview_inputs(material)["color"]

    def screws(self, parent, name, spots, y, material, radius=0.005):
        head = lathe([(0, 0), (radius, 0), (radius, 0.0012), (0.75 * radius, 0.0026), (0, 0.003)], 20).at(rotation=TO_ROOM)
        for k, (x, z) in enumerate(spots):
            self.put(parent, f"{name}{k}", head.at((x, y, z)), material)

    def hex_bolts(self, parent, name, spots, y, material, radius=0.007):
        head = lathe([(0, 0), (radius, 0), (radius, 0.005), (0.8 * radius, 0.006), (0, 0.006)], 6, math.pi / 6)
        for k, (x, z) in enumerate(spots):
            self.put(parent, f"{name}{k}", head.at(rotation=TO_ROOM).at((x, y, z)), material)


def roles(level, name):
    return {role for inst in level.instances for role, obj in inst.bind if obj == name and (inst.atom, role) in FIXTURES}


def _variant(name, count):
    return int(hashlib.sha256(name.encode()).hexdigest(), 16) % count


# ---------------------------------------------------------------- wall mechanisms

DIAL_LOOKS = {"valve": "valve", "manifold": "valve", "dial": "dial", "mirror": "dial", "drum": "drum", "periscope": "drum",
              "rack": "drum", "knob": "knob", "device": "knob"}   # role -> look of a dial template


def dial(p, part, role):
    """Turnable wall dial: valve handwheel with gauge and pipework, safe dial, brass drum, or pointer knob."""
    role = DIAL_LOOKS[role]
    root = part.root
    a = p.origin(root)
    home = p.static(root)
    p.hide(root + "Face", root + "/Disc", root + "/Bar")
    plate = {"valve": "machine_grey", "dial": "gunmetal", "drum": "walnut", "knob": "steel"}[role]
    p.put(home, "Plate", box((0.2, 0.04, 0.2), 0.008).at(a + (0, 0.04, 0)), p.look(plate))
    if p.exists(root + "/Shutter"):
        p.rebind(root + "/Shutter", p.look("steel" if role != "drum" else "brass", True))
    edge = [(0.088, 0), (-0.088, 0), (0, 0.088), (0, -0.088)]
    dark = p.look("chrome")
    if role == "valve":
        valve(p, part, a, home)
        p.hex_bolts(home, "Bolt", [(a[0] + x, a[2] + z) for x, z in edge], a[1] + 0.02, p.look("steel"))
        return
    p.screws(home, "Screw", [(a[0] + x, a[2] + z) for x, z in edge], a[1] + 0.02, dark)
    if role == "knob":
        p.put(home, "Scale", disc(0.085).at(a + (0, 0.0195, 0)), p.printed("knob_scale", prints.scale_ring(), False))
        p.put(root, "Skirt", gear(0.046, 0.0435, 36, 0.02, 0.002).at(rotation=TO_ROOM).at((0, 0.005, 0)), p.look("bakelite", True))
        p.put(root, "Cap", disc(0.044).at((0, -0.0052, 0)), p.printed("knob_face", prints.dial_face("knob"), True, 0.25))
        p.put(root, "Grip", box((0.026, 0.03, 0.12), 0.011).at((0, -0.035, 0)), p.look("bakelite", True))
        p.put(root, "Line", box((0.005, 0.002, 0.05), 0.001).at((0, -0.0505, 0.03)), p.look("white_plastic", True))
        return
    if role == "dial":
        p.put(root, "Body", cylinder(0.052, 0, 0.02, 0.004).at(rotation=TO_ROOM).at((0, 0.015, 0)), p.look("chrome", True))
        p.put(root, "Face", disc(0.047).at((0, -0.0055, 0)), p.printed("safe_face", prints.dial_face("safe"), True, 0.3))
        p.put(root, "Grip", box((0.024, 0.03, 0.12), 0.011).at((0, -0.035, 0)), p.look("chrome", True))
        p.put(home, "Index", box((0.008, 0.003, 0.012), 0.001).at(a + (0, 0.019, 0.062)), p.painted((0.7, 0.05, 0.03), False))
        return
    # drum: knurled brass drum with engraved letters and a brass bar
    p.put(root, "Body", gear(0.056, 0.0535, 72, 0.02, 0.002).at(rotation=TO_ROOM).at((0, 0.005, 0)), p.look("brass", True))
    p.put(root, "Face", disc(0.053).at((0, -0.0052, 0)), p.printed("drum_face", prints.dial_face("brass"), True, 0.35, 1.0))
    p.put(root, "Grip", box((0.026, 0.03, 0.12), 0.012).at((0, -0.035, 0)), p.look("brass", True))
    p.put(home, "Index", box((0.008, 0.003, 0.012), 0.001).at(a + (0, 0.019, 0.064)), p.look("brass"))


def laser_mirror(p, part):
    """Render the physical mirror assembly without replacing its colliders."""
    root = part.root
    target_root = part.laser_hit_path.rsplit("/Hit", 1)[0]
    p.rebind(root + "/Mirror", p.look("chrome", True))
    p.rebind(root + "/HandleMount", p.look("gunmetal", True))
    p.rebind(root + "/Handle", p.painted((0.68, 0.03, 0.02), True, 0.3))
    p.rebind(target_root + "/Target", p.look("gunmetal"))
    p.rebind(target_root + "/Screen", p.look("glass_black"))
    p.rebind(target_root + "/Source", p.glow((1.0, 0.01, 0.0), 12.0))
    p.rebind(part.laser_hit_path + "/Patch", p.glow((1.0, 0.01, 0.0), 18.0))


def valve(p, part, a, home):
    """Red handwheel on a brass bonnet; galvanised pipes run through the valve block up into the ceiling; a gauge on a
    riser above the block (left of the printed reading)."""
    root = part.root
    red, steel, pipe = p.painted((0.62, 0.04, 0.03), True, 0.35), p.look("steel", True), p.look("steel")
    p.put(root, "Bonnet", lathe([(0, 0), (0.024, 0), (0.024, 0.016), (0, 0.016)], 6, math.pi / 6).at(rotation=TO_ROOM)
          .at((0, 0.015, 0)), p.look("brass", True))
    p.put(root, "Stem", cylinder(0.007, 0, 0.035).at(rotation=TO_ROOM).at((0, -0.001, 0)), steel)
    # a square boss: the fingers pinch its flats across X and turn the wheel by them (a round hub slips)
    p.put(root, "Hub", box((0.03, 0.032, 0.034), 0.003).at((0, -0.036, 0)), red)
    p.put(root, "Rim", torus(0.063, 0.0085, 72, 18).at(rotation=TO_ROOM).at((0, -0.045, 0)), red)
    spoke = cylinder(0.0055, 0.014, 0.058, 0.0, 16)
    for k in (1, 3):   # vertical spokes only: the fingers pinch the hub where horizontal ones would run
        p.put(root, f"Spoke{k}", spoke.at(rotation=rot("y", 90 - 90 * k)).at((0, -0.042, 0)), red)
    p.put(root, "Nut", lathe([(0, 0), (0.009, 0), (0.009, 0.007), (0, 0.007)], 6).at(rotation=TO_ROOM).at((0, -0.052, 0)), steel)
    # pipework (static): flanged stubs from the block sides, elbows, risers to the ceiling with wall clamps
    r, y = 0.021, a[1] + 0.034
    for side in (-1, 1):
        x0 = a[0] + side * 0.1
        run = cylinder(r, 0, 0.17, 0.0).at(rotation=ALONG_X if side > 0 else rot("y", -90))
        p.put(home, f"Pipe{side}", run.at((x0, y, a[2])), pipe)
        p.put(home, f"Flange{side}", cylinder(0.034, -0.007, 0.007, 0.002).at(rotation=ALONG_X).at((x0 + side * 0.008, y, a[2])),
              p.look("machine_grey"))
        p.hex_bolts(home, f"FlangeBolt{side}_", [(x0 + side * 0.016, a[2] + dz) for dz in (-0.025, 0.025)], y - 0.028,
                    p.look("steel"), 0.005)
        elbow = torus(0.05, r, 24, 16, 90).at(rotation=rot("x", 90) @ rot("z", 180 if side < 0 else 270))
        p.put(home, f"Elbow{side}", elbow.at((x0 + side * 0.17, y, a[2] + 0.05)), pipe)
        riser = cylinder(r, a[2] + 0.05, HEIGHT, 0.0)
        p.put(home, f"Riser{side}", riser.at((x0 + side * 0.22, y, 0)), pipe)
        for k, z in enumerate(np.arange(a[2] + 0.35, HEIGHT - 0.1, 0.5)):
            clamp = torus(r + 0.003, 0.004, 32, 8).at((x0 + side * 0.22, y, z))
            p.put(home, f"Clamp{side}_{k}", clamp, p.look("steel"))
    # gauge on a riser above the block, left of the printed reading
    gx, gz = a[0] - 0.05, a[2] + 0.195
    p.put(home, "GaugeStem", cylinder(0.006, a[2] + 0.1, gz - 0.04, 0.0).at((gx, y, 0)), p.look("brass"))
    p.put(home, "GaugeNut", lathe([(0, 0), (0.011, 0), (0.011, 0.012), (0, 0.012)], 6).at((gx, y, a[2] + 0.1)), p.look("brass"))
    case = lathe([(0, 0.0), (0.046, 0.0), (0.047, 0.004), (0.047, 0.026), (0.044, 0.03), (0, 0.03)], 64)
    p.put(home, "GaugeCase", case.at(rotation=TO_ROOM).at((gx, a[1] + 0.052, gz)), p.look("gunmetal"))
    p.put(home, "GaugeFace", disc(0.042).at((gx, a[1] + 0.0215, gz)), p.printed("gauge_bar", prints.gauge_face("bar"), False, 0.4))
    p.put(home, "GaugeBezel", torus(0.0445, 0.0035, 64, 12).at(rotation=TO_ROOM).at((gx, a[1] + 0.021, gz)), p.look("chrome"))
    p.put(home, "GaugeGlass", disc(0.043).at((gx, a[1] + 0.0195, gz)),
          p.look("gauge_glass", color=(0.9, 0.92, 0.95), roughness=0.02, metallic=0.0, opacity=0.08))


def crank(p, part):
    """Wall winch: bolted base plate, cast gear case, black crank arm with a turned wooden handle."""
    root = part.root
    a = p.origin(root)
    home = p.static(root)
    p.hide(root + "Housing", root + "/Arm", root + "Grip/Shape")
    p.put(home, "Base", box((0.2, 0.012, 0.2), 0.004).at(a + (0, 0.054, 0)), p.look("gunmetal"))
    p.hex_bolts(home, "Bolt", [(a[0] + x, a[2] + z) for x in (-0.085, 0.085) for z in (-0.085, 0.085)], a[1] + 0.048, p.look("steel"))
    case = lathe([(0, 0), (0.074, 0), (0.074, 0.026), (0.068, 0.033), (0.03, 0.035), (0.03, 0.046), (0, 0.046)], 64)
    p.put(home, "Case", case.at(rotation=TO_ROOM).at(a + (0, 0.048, 0)), p.look("cast_green"))
    p.put(home, "Plate", box((0.06, 0.003, 0.016), 0.001).at(a + (0, 0.0185, -0.052)), p.look("brass"))
    p.put(home, "Pawl", box((0.034, 0.008, 0.012), 0.003).at(rotation=rot("y", 35)).at(a + (0.05, 0.016, 0.048)), p.look("steel"))
    black = p.look("gunmetal", True)
    p.put(root, "Arm", box((0.15, 0.016, 0.026), 0.007).at((0.07, 0, 0)), black)
    p.put(root, "Boss", cylinder(0.022, -0.012, 0.012, 0.003).at(rotation=TO_ROOM), black)
    p.put(root, "Nut", lathe([(0, 0), (0.011, 0), (0.011, 0.008), (0, 0.008)], 6).at(rotation=TO_ROOM).at((0, -0.012, 0)),
          p.look("chrome", True))
    p.put(root, "EndBoss", cylinder(0.015, -0.01, 0.01, 0.003).at(rotation=TO_ROOM).at((0.14, 0, 0)), black)
    handle = lathe([(0, -0.04), (0.012, -0.04), (0.012, -0.033), (0.0125, -0.033), (0.0165, -0.012), (0.016, 0.018),
                    (0.0125, 0.034), (0.006, 0.0395), (0, 0.04)], 40)
    p.put(root + "Grip", "Handle", handle.at(rotation=TO_ROOM), p.look("wood", True, scale=0.08))
    p.put(root + "Grip", "Ferrule", cylinder(0.0135, -0.04, -0.032, 0.001).at(rotation=TO_ROOM), p.look("brass", True))


def lever(p, part):
    """Wall lever on a hazard-striped back plate: cast pivot block, red arm with a black ball grip."""
    root = part.root
    a = p.origin(root)
    home = p.static(root)
    p.hide(root + "Base", root + "/Arm")
    p.put(home, "Backplate", box((0.2, 0.006, 0.4), 0.004).at(a + (0, 0.056, 0.07)), p.look("hazard"))
    p.screws(home, "Screw", [(a[0] + x, a[2] + z) for x in (-0.085, 0.085) for z in (-0.115, 0.255)], a[1] + 0.053, p.look("steel"))
    p.put(home, "Block", box((0.12, 0.034, 0.2), 0.01).at(a + (0, 0.037, 0)), p.look("gunmetal"))
    for side in (-1, 1):
        p.put(home, f"Cheek{side}", box((0.012, 0.042, 0.07), 0.004).at(a + (side * 0.031, 0.0, 0)), p.look("gunmetal"))
    p.put(home, "Pin", cylinder(0.007, -0.042, 0.042).at(rotation=ALONG_X).at(a), p.look("chrome"))
    p.put(home, "Slot", box((0.02, 0.003, 0.08), 0.002).at(a + (0, 0.0195, -0.055)), p.look("rubber"))
    red = p.painted(p.color(root + "/Arm"), True, 0.3)
    p.put(root, "Hub", cylinder(0.018, -0.024, 0.024, 0.003).at(rotation=ALONG_X), red)
    p.put(root, "Rod", lathe([(0, 0.0), (0.014, 0.0), (0.014, 0.02), (0.011, 0.026), (0.011, 0.215), (0, 0.215)], 32), red)
    ball = lathe([(0.026 * math.sin(t), 0.235 - 0.026 * math.cos(t)) for t in np.linspace(0, math.pi, 17)], 40)
    p.put(root, "Ball", ball, p.look("bakelite", True))


def button(p, part):
    """Mushroom push button with a black guard collar on a yellow control station."""
    root = part.root
    a = p.origin(root)
    home = p.static(root)
    r = UsdGeom.Cylinder(p.stage.GetPrimAtPath(root + "/Cap")).GetRadiusAttr().Get()
    s = p.size(root + "Housing")
    p.hide(root + "Housing", root + "/Cap")
    p.put(home, "Station", box(s, 0.012).at(a + (0, 0.05, 0)), p.look("safety_yellow"))
    c = s[0] / 2 - 0.013
    p.screws(home, "Screw", [(a[0] + x, a[2] + z) for x in (-c, c) for z in (-c, c)], a[1] + 0.03, p.look("steel"), 0.004)
    collar = lathe([(r + 0.004, 0), (r + 0.017, 0), (r + 0.017, 0.016), (r + 0.012, 0.023), (r + 0.004, 0.023), (r + 0.004, 0)], 64)
    p.put(home, "Collar", collar.at(rotation=TO_ROOM).at(a + (0, 0.03, 0)), p.look("black_plastic"))
    cap = lathe([(0, -0.0175), (0.027, -0.0175), (0.027, 0.0), (0.027, 0.0), (r, 0.003), (r, 0.009), (r - 0.003, 0.014),
                 (0.6 * r, 0.022), (0, 0.025)], 64)
    color = p.color(root + "/Cap")
    p.put(root, "Mushroom", cap.at(rotation=TO_ROOM),
          p.look("cap_" + "_".join(f"{round(v * 100)}" for v in color), True, texture="plastic", color=color, contrast=0.15,
                 scale=0.2, roughness=0.15))
    part.button_cap = root + "/LookMushroom"


def slider(p, part):
    """T-slot rail: a dark extrusion with end stops and a printed scale; a yellow carriage with a bakelite knob."""
    root = part.root
    a = p.origin(root + "Rail")
    length = p.size(root + "Rail")[0]
    home = p.static(root)
    p.hide(root + "Rail", root + "/Block", root + "/Post")
    p.put(home, "Rail", box((length, 0.03, 0.08), 0.006).at(a), p.look("frame_steel"))
    p.put(home, "Slot", box((length - 0.03, 0.002, 0.016), 0.001).at(a + (0, -0.0155, 0)), p.look("rubber"))
    p.put(home, "Scale", quad(length - 0.04, 0.018).at(a + (0, -0.0158, 0.026)),
          p.printed("slider_scale", prints.label(["| | | | | | | | |"], (600, 60), (235, 235, 230), (20, 20, 20), False), False))
    for side in (-1, 1):
        p.put(home, f"Stop{side}", box((0.012, 0.012, 0.05), 0.003).at(a + (side * (length / 2 - 0.006), -0.021, 0)), p.look("gunmetal"))
    p.screws(home, "Screw", [(a[0] + x, a[2] + z) for x in (-length / 2 + 0.02, length / 2 - 0.02) for z in (-0.028, 0.028)],
             a[1] - 0.015, p.look("steel"), 0.004)
    p.put(root, "Carriage", box((0.05, 0.04, 0.07), 0.008).at((0, 0.01, 0)), p.painted((0.9, 0.62, 0.03), True, 0.4))
    # the post as thick as the knob: the fingers pinch both (on a thinner post they held the ball 4 mm off the post)
    p.put(root, "Post", cylinder(0.015, 0, 0.05, 0.002).at(rotation=TO_ROOM).at((0, -0.01, 0)), p.look("chrome", True))
    ball = lathe([(0.016 * math.sin(t), 0.016 - 0.016 * math.cos(t)) for t in np.linspace(0, math.pi, 17)], 40)
    p.put(root, "Knob", ball.at(rotation=TO_ROOM).at((0, -0.055, 0)), p.look("bakelite", True))


def bar(p, part):
    """Door bar: an oak beam with iron straps on a bolted hinge plate, resting in an iron U cradle at the far jamb."""
    root = part.root
    a = p.origin(root)
    length = p.size(root + "/Beam")[0]
    home = p.static(root)
    cradle = p.origin(root + "Cradle")
    p.hide(root + "/Beam", root + "Hinge", root + "Cradle")
    p.put(root, "Beam", box((length, 0.04, 0.06), 0.006).at((length / 2, 0, 0)), p.look("wood", True))
    iron = p.look("gunmetal", True)
    for k, x in enumerate((0.12, length / 2, length - 0.12)):
        p.put(root, f"Strap{k}", box((0.03, 0.046, 0.066), 0.002).at((x, 0, 0)), iron)
    p.put(root, "Eye", cylinder(0.022, -0.026, 0.026, 0.003).at(rotation=TO_ROOM).at((0, 0, 0)), iron)
    p.put(home, "HingePlate", box((0.09, 0.012, 0.14), 0.004).at(a + (0, 0.034, 0)), p.look("gunmetal"))
    p.put(home, "Pin", cylinder(0.008, 0, 0.06, 0.002).at(rotation=TO_ROOM).at(a + (0, 0.03, 0)), p.look("steel"))
    p.hex_bolts(home, "Bolt", [(a[0] + x, a[2] + z) for x in (-0.03, 0.03) for z in (-0.05, 0.05)], a[1] + 0.028, p.look("steel"))
    for name, size, at in (("Back", (0.08, 0.012, 0.1), (0, 0.02, 0)), ("Lip", (0.08, 0.07, 0.012), (0, -0.02, -0.016)),
                           ("Front", (0.08, 0.008, 0.04), (0, -0.056, 0.002))):
        p.put(home, "Cradle" + name, box(size, 0.003).at(cradle + at), p.look("gunmetal"))


def flip(p, part):
    """Hinged picture: a walnut frame around a landscape print, hardboard back carrying the clue, brass pull knob."""
    root = part.root
    a = p.origin(root)
    home = p.static(root)
    p.hide(root + "/Plate", root + "/Knob")
    wood = p.look("walnut", True)
    p.put(root, "Backing", box((0.296, 0.004, 0.196), 0.001).at((0, 0.0075, 0)), p.look("hardboard", True))
    for name, size, at in (("Top", (0.3, 0.02, 0.03), (0, 0, 0.085)), ("Bottom", (0.3, 0.02, 0.03), (0, 0, -0.085)),
                           ("Left", (0.03, 0.02, 0.2), (-0.135, 0, 0)), ("Right", (0.03, 0.02, 0.2), (0.135, 0, 0))):
        p.put(root, "Frame" + name, box(size, 0.006).at(at), wood)
    for name, size, at in (("Top", (0.244, 0.004, 0.005), (0, -0.0075, 0.0715)), ("Bottom", (0.244, 0.004, 0.005), (0, -0.0075, -0.0715)),
                           ("Left", (0.005, 0.004, 0.148), (-0.1195, -0.0075, 0)), ("Right", (0.005, 0.004, 0.148), (0.1195, -0.0075, 0))):
        p.put(root, "Slip" + name, box(size, 0.0015).at(at), p.look("brass", True))
    # The canvas sits on the room-facing side of the 4 mm hardboard backing.
    # Keeping the two surfaces within the backing thickness avoids a floating
    # dynamic print when the original plate collider is retired.
    p.put(root, "Canvas", quad(0.236, 0.14).at((0, 0.0055, 0)), p.printed(f"painting_{_token(root)}", prints.painting(root), True, 0.6))
    # stem nearly as thick as the ball: the fingers pinch both (on a 11 mm stem they held the ball 2.2 mm off it)
    knob = lathe([(0, 0), (0.015, 0), (0.015, 0.002), (0.013, 0.004), (0.013, 0.04)]
                 + [(0.014 * math.sin(t), 0.052 - 0.012 * math.cos(t)) for t in np.linspace(1.19, math.pi, 10)], 32)
    p.put(root, "Knob", knob.at(rotation=TO_ROOM).at((0, -0.01, -0.07)), p.look("brass", True))
    p.put(home, "Hinge", cylinder(0.0055, -0.13, 0.13, 0.001).at(rotation=ALONG_X).at(a + (0, 0.0, 0.1)), p.look("brass"))


def display(p, root):
    """Wall monitor: black bezel, glossy dark glass, power LED; a lit card glows. A reader pad becomes a scanner with a
    red window."""
    a = p.origin(root + "Frame")
    home = p.static(root + "Frame")
    p.rebind(root + "Frame", p.look("black_plastic"))
    p.rebind(root + "Screen", p.look("glass_black"))
    p.put(home, "Led", cylinder(0.003, 0, 0.002, 0.0005, 16).at(rotation=TO_ROOM).at(a + (0.15, -0.0205, -0.1)),
          p.glow((0.1, 1.0, 0.25), 300.0))
    p.put(home, "Mount", box((0.12, 0.012, 0.12), 0.003).at(a + (0, 0.014, 0)), p.look("gunmetal"))
    content = p.stage.GetPrimAtPath(root + "Content")
    material = UsdShade.MaterialBindingAPI(content).GetDirectBinding().GetMaterial()
    surface = UsdShade.Shader(p.stage.GetPrimAtPath(str(material.GetPath()) + "/Shader"))
    texture = UsdShade.Shader(p.stage.GetPrimAtPath(str(material.GetPath()) + "/Print"))
    surface.CreateInput("emissiveColor", T.Color3f).ConnectToSource(texture.ConnectableAPI(), "rgb")
    if p.exists(root + "Reader"):
        r = p.origin(root + "Reader")
        p.hide(root + "Reader")
        reader(p, home, "Scanner", r + (0, 0.01, 0), p.color(root + "Reader"), (0.08, 0.02, 0.08), "scan")
        p.put(home, "Cable", cylinder(0.005, r[2] + 0.04, a[2] - 0.11, 0.0, 16).at((r[0] + 0.03, r[1] + 0.006, 0)), p.look("rubber"))


def reader(p, parent, name, back, color, size, symbol):
    """Wall or leaf reader on a steel backplate (back = the mount surface at its centre, front toward -Y): a black
    housing whose face shows what to hold to it, a band in the reader's cue colour and a red status LED."""
    w, d, h = size
    p.put(parent, name + "Plate", box((w + 0.014, 0.003, h + 0.014), 0.004).at(back + (0, -0.0015, 0)), p.look("steel"))
    p.put(parent, name + "Housing", box((w, d - 0.003, h), min(w, h) * 0.15).at(back + (0, -0.003 - (d - 0.003) / 2, 0)),
          p.look("black_plastic"))
    front = back + (0, -d, 0)
    p.put(parent, name + "Face", quad(0.82 * w, 0.62 * h).at(front + (0, -0.0006, -0.06 * h)),
          p.printed(f"reader_{symbol}", prints.reader_face(symbol), False, 0.12))
    p.put(parent, name + "Band", box((0.7 * w, 0.002, 0.06 * h), 0.001).at(front + (0, -0.001, 0.37 * h)), p.glow(color, 120.0))
    p.put(parent, name + "Led", cylinder(0.0025, 0, 0.0015, 0.0003, 12).at(rotation=TO_ROOM).at(front + (0.32 * w, 0, -0.43 * h)),
          p.glow((1.0, 0.08, 0.04), 300.0))


def counter(p, part):
    display(p, part.root)
    button(p, part)


def clock(p, part):
    """Stopped wall clock: a black case around its printed face."""
    p.rebind(part.root + "Case", p.look("black_plastic"))


def fixture(p, part):
    """Inert wall device, one of: fuse box, valve radio on a shelf, panel voltmeter."""
    root = part.root
    a = p.origin(root)
    home = p.static(root)
    p.hide(root)
    variant = _variant(root, 3)
    front = a[1] - 0.045
    if variant == 0:   # fuse box
        p.put(home, "Box", box((0.2, 0.085, 0.22), 0.008).at(a + (0, 0.008, 0)), p.look("enclosure_grey"))
        p.put(home, "Door", box((0.186, 0.006, 0.206), 0.004).at(a + (0, -0.037, 0)), p.look("enclosure_grey"))
        p.put(home, "WindowFrame", box((0.15, 0.004, 0.066), 0.003).at((a[0], front + 0.003, a[2] + 0.035)), p.look("black_plastic"))
        p.put(home, "Breakers", quad(0.14, 0.056).at((a[0], front + 0.0005, a[2] + 0.035)), p.printed("breakers", prints.breakers(), False, 0.4))
        p.put(home, "Glass", quad(0.14, 0.056).at((a[0], front - 0.0005, a[2] + 0.035)),
              p.look("window_glass", color=(0.8, 0.85, 0.9), roughness=0.03, opacity=0.1))
        p.put(home, "Lock", lathe([(0, 0), (0.009, 0), (0.009, 0.006), (0.007, 0.008), (0, 0.008)], 32).at(rotation=TO_ROOM)
              .at((a[0] + 0.072, front + 0.004, a[2] - 0.04)), p.look("chrome"))
        p.put(home, "Sticker", quad(0.05, 0.05).at((a[0] - 0.045, front + 0.0025, a[2] - 0.055)), p.printed("warning", prints.warning(), False, 0.5))
        p.put(home, "Conduit", cylinder(0.012, a[2] + 0.11, HEIGHT, 0.0).at((a[0] + 0.06, a[1] + 0.025, 0)), p.look("steel"))
    elif variant == 1:   # radio on a wall shelf
        p.put(home, "Cabinet", box((0.2, 0.09, 0.15), 0.014).at(a + (0, 0.0, -0.02)), p.look("walnut"))
        p.put(home, "Grille", quad(0.1, 0.09).at((a[0] - 0.04, front - 0.0006, a[2] - 0.02)), p.printed("grille", prints.grille(), False, 0.9))
        p.put(home, "GrilleRim", box((0.108, 0.003, 0.098), 0.002).at((a[0] - 0.04, front + 0.001, a[2] - 0.02)), p.look("brass"))
        p.put(home, "Scale", quad(0.07, 0.03).at((a[0] + 0.05, front - 0.0006, a[2] + 0.02)), p.look("radio_scale", uv_image=prints.radio_scale(),
              roughness=0.3, emissive=(1.0, 0.75, 0.4), intensity=8.0))
        knob = lathe([(0, 0), (0.013, 0), (0.013, 0.012), (0.011, 0.016), (0, 0.017)], 24)
        for k, x in enumerate((0.03, 0.07)):
            p.put(home, f"Knob{k}", knob.at(rotation=TO_ROOM).at((a[0] + x, front, a[2] - 0.05)), p.look("bakelite"))
        p.put(home, "Shelf", box((0.27, 0.11, 0.018), 0.003).at(a + (0, 0.0, -0.104)), p.look("wood"))
        for side in (-1, 1):
            p.put(home, f"BracketV{side}", box((0.01, 0.004, 0.07), 0.001).at(a + (side * 0.1, 0.056, -0.148)), p.look("gunmetal"))
            p.put(home, f"BracketH{side}", box((0.01, 0.1, 0.004), 0.001).at(a + (side * 0.1, 0.006, -0.115)), p.look("gunmetal"))
    else:   # panel voltmeter
        p.put(home, "Box", box((0.2, 0.085, 0.2), 0.01).at(a + (0, 0.008, 0)), p.look("cast_green"))
        p.put(home, "Face", disc(0.068).at((a[0], front - 0.0005, a[2] + 0.015)), p.printed("gauge_v", prints.gauge_face("V", needle=0.55), False, 0.4))
        p.put(home, "Bezel", torus(0.07, 0.005, 64, 12).at(rotation=TO_ROOM).at((a[0], front - 0.001, a[2] + 0.015)), p.look("chrome"))
        p.put(home, "Glass", disc(0.068).at((a[0], front - 0.003, a[2] + 0.015)),
              p.look("gauge_glass", color=(0.9, 0.92, 0.95), roughness=0.02, metallic=0.0, opacity=0.08))
        p.put(home, "Lamp", lathe([(0, 0), (0.009, 0), (0.009, 0.004)] + [(0.008 * math.cos(t), 0.004 + 0.008 * math.sin(t))
                                  for t in np.linspace(0, math.pi / 2, 6)], 24).at(rotation=TO_ROOM).at((a[0] + 0.07, front, a[2] - 0.08)),
              p.look("lamp_amber", color=(0.9, 0.45, 0.05), roughness=0.15))
        p.screws(home, "Screw", [(a[0] + x, a[2] + z) for x in (-0.085, 0.085) for z in (-0.085, 0.085)], front, p.look("chrome"))


# ---------------------------------------------------------------- floor and door mechanisms

def drawer(p, part):
    """Wooden chest with a panelled drawer front and a brass bar pull on posts."""
    root = part.root
    for side in ("Left", "Right", "Top", "Back"):
        p.rebind(f"{root}Carcass/{side}", p.look("wood"))
    for piece in ("Bottom", "Front", "BackWall"):
        p.rebind(f"{root}/{piece}", p.look("wood", True))
    f, fs = p.local(root + "/Front"), p.size(root + "/Front")
    h = p.local(root + "/Handle")
    length = UsdGeom.Cylinder(p.stage.GetPrimAtPath(root + "/Handle")).GetHeightAttr().Get()
    p.hide(root + "/Handle")
    face = f[1] - fs[1] / 2
    p.put(root, "Panel", box((fs[0] - 0.07, 0.006, fs[2] - 0.05), 0.003).at((f[0], face - 0.003, f[2])), p.look("wood", True))
    brass = p.look("brass", True)
    p.put(root, "Pull", cylinder(0.008, -length / 2, length / 2, 0.004).at(rotation=ALONG_X).at(h), brass)
    for x in (-0.45 * length, 0.45 * length):
        p.put(root, f"Post{x > 0}", cylinder(0.006, 0, face - h[1], 0.0).at(rotation=TO_ROOM).at((h[0] + x, face, h[2])), brass)
    p.put(root, "LabelHolder", box((0.07, 0.003, 0.03), 0.001).at((f[0], face - 0.008, h[2] + 0.04)), brass)
    p.put(root, "Label", quad(0.06, 0.022).at((f[0], face - 0.0098, h[2] + 0.04)),
          p.look("card", True, texture="paper", color=(0.92, 0.9, 0.84), contrast=0.2, scale=0.1, roughness=0.8))


FRIDGE = "simready/facilityEquipment_beverageFridge_display_a01/simready_usd/sm_facilityEquipment_beverageFridge_display_a01_01.usd"
FRIDGE_SCALE = (0.97, 0.9, 1.0)     # asset depth (X, its front), width (Y), height: middle shelf top at 0.622 m
FRIDGE_HINGE = (0.2100296, 0.23001768)   # asset door hinge axis
FRIDGE_TOP = 0.865
FRIDGE_DOOR = ("door_01_obj_00", "doorGlass_01_obj_00")


def _inert(stage, root, door):
    """The referenced fridge as plain drawn meshes: uninstanced, no rigid bodies, joints or colliders of its own
    (collision.py gives the meshes colliders by the project's rules); only its door (door=True) or all but it."""
    prims = list(Usd.PrimRange(stage.GetPrimAtPath(root)))
    for prim in prims:
        if prim.IsInstance():
            prim.SetInstanceable(False)
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
        prim.RemoveAPI(UsdPhysics.MassAPI)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
    stage.GetPrimAtPath(root + "/Joints").SetActive(False)
    for child in stage.GetPrimAtPath(root + "/Geometry").GetChildren():
        if (child.GetName() in FRIDGE_DOOR) != door:
            child.SetActive(False)


def _fridge_model(stage, path, origin):
    prim = stage.DefinePrim(path, "Xform")
    prim.GetReferences().AddReference(library.asset_path(FRIDGE))
    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(*map(float, origin)))
    xform.AddRotateZOp().Set(-90.0)                 # its front (+X) to the room (-Y), its hinge (+Y) to the cabinet's (+X)
    xform.AddScaleOp().Set(Gf.Vec3f(*FRIDGE_SCALE))


def fridge(p, part):
    """Under-counter drinks fridge (NVIDIA SimReady): its body, shelves and an interior lamp stand where the plinth and
    carcass were, its door rides the cabinet leaf about the same hinge; the door glass is smoked, so a shut fridge
    hides what it holds and an open one is lit inside. The middle shelf is the cabinet floor."""
    root = part.root
    p.hide(*(f"{root}Carcass/{side}" for side in ("Left", "Right", "Top", "Bottom", "Back")), root + "/Leaf", root + "Stand")
    hinge = p.origin(root) + (p.size(root + "/Leaf")[0] / 2, 0, 0)
    sx, sy, _ = FRIDGE_SCALE
    origin = np.array([hinge[0] - FRIDGE_HINGE[1] * sy, hinge[1] + FRIDGE_HINGE[0] * sx, 0.0])
    home = p.static(root)
    _fridge_model(p.stage, home + "/Fridge", origin)
    _inert(p.stage, home + "/Fridge", False)
    _fridge_model(p.stage, root + "/FridgeDoor", origin - p.origin(root))
    _inert(p.stage, root + "/FridgeDoor", True)
    glass = root + "/FridgeDoor/Geometry/doorGlass_01_obj_00/doorGlass_01_mesh_00"
    UsdShade.MaterialBindingAPI.Apply(p.stage.GetPrimAtPath(glass)).Bind(
        p.look("glass_black", True), UsdShade.Tokens.strongerThanDescendants)
    lamp = UsdLux.RectLight.Define(p.stage, home + "/FridgeLamp")   # emits down (-Z); the shut door hides it
    lamp.CreateWidthAttr(0.3)
    lamp.CreateHeightAttr(0.3)
    lamp.CreateIntensityAttr(1500.0)
    lamp.CreateColorAttr(Gf.Vec3f(0.9, 0.95, 1.0))
    UsdGeom.Xformable(lamp).AddTranslateOp().Set(Gf.Vec3d(origin[0], origin[1], FRIDGE_TOP - 0.06))
    # the hint card and its colour patch, made to float over the old carcass, go flat on the wall above the fridge
    face = p.origin(root + "Stand")[1] + ROOM_Y - WALL / 2 - FLOOR_ROW
    for suffix in ("Hint", "Mark"):
        path = "/World/Parts/" + part.name + suffix
        if p.exists(path):   # the card is a quad with baked points, the patch a box placed by its translate
            xform = UsdGeom.Xformable(p.stage.GetPrimAtPath(path))
            box_ = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(
                xform.GetPrim()).ComputeAlignedRange()
            shift = Gf.Vec3d(0, face - 0.001 - box_.GetMax()[1], FRIDGE_TOP + 0.2 - box_.GetMidpoint()[2])
            ops = [o for o in xform.GetOrderedXformOps() if o.GetOpType() == UsdGeom.XformOp.TypeTranslate]
            if ops:
                ops[0].Set(ops[0].Get() + shift)
            else:
                xform.AddTranslateOp(opSuffix="fridge").Set(shift)
    if p.exists(root + "/Keyhole"):
        k = p.local(root + "/Keyhole")
        color = p.color(root + "/Keyhole")
        p.hide(root + "/Keyhole")
        reader(p, root, "Reader", k + (0, 0.002, 0), color, (0.06, 0.018, 0.09), p.sensors[part.name])


def cabinet(p, part):
    """Powder-coated steel locker: panelled leaf with louvres, a bar pull and, if it takes a fob, a reader; or, for
    half the cabinets (by name), a drinks fridge."""
    if _variant(part.name, 2) == 0:
        fridge(p, part)
        return
    root = part.root
    for side in ("Left", "Right", "Top", "Bottom", "Back"):
        p.rebind(f"{root}Carcass/{side}", p.look("cast_green"))
    leaf = root + "/Leaf"
    p.rebind(leaf, p.look("cast_green", True))
    w, t, h = p.size(leaf)
    face = -t / 2
    green = p.look("cast_green", True)
    border = [((w - 0.06, 0.004, 0.012), (0, face - 0.002, h / 2 - 0.03)), ((w - 0.06, 0.004, 0.012), (0, face - 0.002, -h / 2 + 0.03)),
              ((0.012, 0.004, h - 0.06), (-w / 2 + 0.03, face - 0.002, 0)), ((0.012, 0.004, h - 0.06), (w / 2 - 0.03, face - 0.002, 0))]
    for k, (size, at) in enumerate(border):
        p.put(root, f"Border{k}", box(size, 0.002).at(at), green)
    for k in range(6):
        slat = box((0.16, 0.006, 0.012), 0.002).at(rotation=rot("x", -35)).at((0.04, face - 0.003, h / 2 - 0.07 - 0.018 * k))
        p.put(root, f"Louvre{k}", slat, green)
    chrome = p.look("chrome", True)
    hx = -w / 2 + 0.045
    p.put(root, "Pull", cylinder(0.007, -0.06, 0.06, 0.003).at((hx, face - 0.03, 0.04)), chrome)
    for z in (-0.05, 0.05):
        p.put(root, f"PullPost{z > 0}", cylinder(0.005, 0, 0.03, 0.0).at(rotation=TO_ROOM).at((hx, face, 0.04 + z)), chrome)
    if p.exists(root + "/Keyhole"):
        k = p.local(root + "/Keyhole")
        color = p.color(root + "/Keyhole")
        p.hide(root + "/Keyhole")
        reader(p, root, "Reader", k + (0, 0.006, 0), color, (0.06, 0.018, 0.09), p.sensors[part.name])
    hinge = p.origin(root) + (w / 2, 0, 0)
    home = p.static(root)
    for z in (h / 2 - 0.08, -h / 2 + 0.08):
        p.put(home, f"Hinge{z > 0}", cylinder(0.007, -0.035, 0.035, 0.002).at(hinge + (0.004, 0, z)), p.look("steel"))


def unscrew_panel(p, part):
    """Dress a wall-mounted screw cover while keeping its physical hinge hardware."""
    root = part.root
    for side in ("Left", "Right", "Top", "Bottom", "Back"):
        p.rebind(f"{root}Carcass/{side}", p.look("cast_green"))
    leaf = root + "/Leaf"
    for side in ("Left", "Right", "Top", "Bottom"):
        p.rebind(f"{leaf}/{side}", p.look("cast_green", True))
    left_w, t, h = p.size(leaf + "/Left")
    right_w, _, _ = p.size(leaf + "/Right")
    opening, _, _ = p.size(leaf + "/Top")
    w = left_w + right_w + opening
    face = -t / 2
    paint = p.look("cast_green", True)
    border = [((w - 0.06, 0.004, 0.012), (0, face - 0.002, h / 2 - 0.03)),
              ((w - 0.06, 0.004, 0.012), (0, face - 0.002, -h / 2 + 0.03)),
              ((0.012, 0.004, h - 0.06), (-w / 2 + 0.03, face - 0.002, 0)),
              ((0.012, 0.004, h - 0.06), (w / 2 - 0.03, face - 0.002, 0))]
    for k, (size, at) in enumerate(border):
        p.put(root, f"Border{k}", box(size, 0.002).at(at), paint)
    p.rebind(part.screw_head_root + "/Head", p.look("chrome"))
    p.rebind(part.screw_head_root + "/SlotHorizontal", p.look("rubber"))
    p.rebind(part.screw_head_root + "/SlotVertical", p.look("rubber"))
    for label in ("NW", "NE", "SW", "SE"):
        p.rebind(part.screw_head_root + "/HeadFace" + label, p.look("chrome"))
    p.rebind(part.screw_root + "/Shaft", p.look("steel", True))
    p.rebind(part.screw_root + "/Stop", p.look("gunmetal", True))
    for side in ("Left", "Right", "Top", "Bottom"):
        p.rebind(root + "/ScrewGuide" + side, p.look("steel", True))
    back = part.screw_root.rsplit("Screw", 1)[0] + "Backboard"
    if p.exists(back + "/Plate"):
        p.rebind(back + "/Plate", p.look("cast_green"))
    for index in range(2):
        p.rebind(f"{back}/HingeAxle{index}", p.look("steel"))
        p.rebind(f"{back}/HingeMount{index}", p.look("gunmetal"))
        for side in ("Left", "Right", "Front", "Back"):
            p.rebind(f"{root}/HingeCollar{index}{side}", p.look("steel", True))
        p.rebind(f"{root}/HingeBridge{index}", p.look("gunmetal", True))


def door(p, part):
    """Steel door leaf: raised panel mouldings, kick plates and lever handles on both faces (an exit door gets a push
    bar on the room side), three hinges, and a reader in place of the red keyhole box."""
    root = part.root
    leaf = root + "/Leaf"
    color = p.color(leaf)
    paint = p.painted(color, True, 0.35)
    p.rebind(leaf, paint)
    size = p.size(leaf)
    along_x = size[0] > size[1]
    w, t, h = (size[0], size[1], size[2]) if along_x else (size[1], size[0], size[2])
    # local frame: u along the width (free edge at -u for a door along X, +u for a side door), n through the leaf
    swap = np.eye(3) if along_x else np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], float)
    free = -1 if along_x else 1

    def at(u, n, z):
        return swap @ np.array([u, n, z], float)

    def orient(shape):   # shapes are authored in (u, n, z); swap mirrors, which double-sided meshes tolerate
        return shape.at(rotation=swap)

    steel, chrome = p.look("steel", True), p.look("chrome", True)
    for s in (-1, 1):
        face = s * t / 2
        p.put(root, f"Kick{s}", orient(box((w - 0.06, 0.002, 0.25), 0.001)).at(at(0, face + s * 0.001, -h / 2 + 0.15)), steel)
        z0, z1, u0 = -h / 2 + 0.36, h / 2 - 0.14, w / 2 - 0.12
        for k, (sz, c) in enumerate((((2 * u0, 0.006, 0.02), (0, z1)), ((2 * u0, 0.006, 0.02), (0, z0)),
                                     ((0.02, 0.006, z1 - z0), (-u0, (z0 + z1) / 2)), ((0.02, 0.006, z1 - z0), (u0, (z0 + z1) / 2)))):
            p.put(root, f"Moulding{s}_{k}", orient(box(sz, 0.0025)).at(at(c[0], face + s * 0.003, c[1])), paint)
        z = 1.0 - h / 2
        if s < 0 and along_x and color[1] > 0.4:   # green exit door: push bar on the room side
            p.put(root, "PushBar", orient(box((w - 0.2, 0.03, 0.05), 0.012)).at(at(0, face - 0.045, z)), chrome)
            for k, u in enumerate((-(w / 2 - 0.12), w / 2 - 0.12)):
                p.put(root, f"PushBracket{k}", orient(box((0.04, 0.045, 0.07), 0.01)).at(at(u, face - 0.022, z)), p.look("gunmetal", True))
            continue
        u = free * (w / 2 - 0.07)
        if s < 0 and part.style == "push":   # a push plate on the room side
            p.put(root, "PushPlate", orient(box((0.12, 0.002, 0.3), 0.004)).at(at(free * (w / 2 - 0.1), face - 0.001, z + 0.1)), steel)
            p.put(root, "PushLabel", orient(quad(0.1, 0.04)).at(at(free * (w / 2 - 0.1), face - 0.0025, z + 0.1)),
                  p.printed("push_label", prints.label(["PUSH"], (500, 200)), True, 0.4))
            continue
        rose = cylinder(0.028, 0, 0.008, 0.003).at(rotation=rot("x", 90 if s < 0 else -90))
        p.put(root, f"Rose{s}", orient(rose).at(at(u, face, z)), chrome)
        neck = cylinder(0.009, 0, 0.05, 0.002).at(rotation=rot("x", 90 if s < 0 else -90))
        lever = box((0.13, 0.018, 0.02), 0.008)
        if s < 0 and part.style == "handle":   # the working lever: its own body, pivoting at the rose
            p.hide(root + "Handle/Lever", root + "Handle/Neck")
            p.put(root + "Handle", "Neck", neck.at((0, 0.05, 0)), p.look("chrome", True))
            p.put(root + "Handle", "Lever", lever.at((0.058, 0, 0)), p.look("chrome", True))
            continue
        p.put(root, f"Neck{s}", orient(neck).at(at(u, face, z)), chrome)
        p.put(root, f"Lever{s}", orient(lever).at(at(u - free * 0.058, face + s * 0.05, z)), chrome)
        p.put(root, f"Escutcheon{s}", orient(cylinder(0.012, 0, 0.004, 0.001).at(rotation=rot("x", 90 if s < 0 else -90)))
              .at(at(u, face, z - 0.08)), chrome)
    if p.exists(root + "/Keyhole"):
        k = p.local(root + "/Keyhole")
        rc = p.color(root + "/Keyhole")
        p.hide(root + "/Keyhole")
        reader(p, root, "Reader", k + (0, 0.006, 0), rc, (0.08, 0.024, 0.12), p.sensors[part.name])
    home = p.static(root)
    hinge = p.origin(root) + at(-free * w / 2, 0, 0)
    for k, z in enumerate((-h / 2 + 0.25, 0.0, h / 2 - 0.25)):
        p.put(home, f"Hinge{k}", cylinder(0.009, -0.05, 0.05, 0.002).at(hinge + (0, 0, z)), p.look("steel"))


def badges(p):
    """Colour codes (scenes.procedural tag) as enamel badges in their place and colour: a chain on a door's chain
    colour, a diamond on a mark."""
    tags = [prim for prim in Usd.PrimRange(p.stage.GetPrimAtPath("/World/Parts")) if prim.GetCustomDataByKey("roboescape:facing")]
    for prim in tags:
        path, facing = str(prim.GetPath()), prim.GetCustomDataByKey("roboescape:facing")
        f = np.array([facing[0], facing[1], 0.0])
        depth = float(np.dot(p.size(path), np.abs(f)))
        color = p.color(path)
        p.hide(path)
        symbol = "link" if prim.GetName() == "Link" else "mark"
        turn = {(0, -1): 0, (0, 1): 180, (1, 0): 90, (-1, 0): -90}[(round(f[0]), round(f[1]))]
        parent = prim.GetParent()
        dynamic = parent.HasAPI(UsdPhysics.RigidBodyAPI)
        home, centre = (str(parent.GetPath()), p.local(path)) if dynamic else (p.static(path), p.origin(path))
        image = prints.badge(color, symbol)
        name = f"badge_{symbol}_" + "_".join(f"{round(c * 100)}" for c in color)
        # on a moving leaf flat against it (a print, no collider); elsewhere where the tag's front was
        lift = -depth / 2 + 0.0005 if dynamic else depth / 2 + 0.0005
        p.put(home, prim.GetName() + "Badge", quad(0.08, 0.08).at(rotation=rot("z", turn)).at(centre + f * lift),
              p.printed(name, image, dynamic, 0.25))


def door_lamps(p, part):
    """A door's status lamps: a dark housing, a chrome bezel round each lens. An automatic door also gets a motion
    sensor over the doorway on each side, mirrored from its lamp across the doorway centre."""
    leaf = p.origin(part.root)
    for lamp in part.lamps:
        p.rebind(lamp + "/Housing", p.look("gunmetal"))
        centre, lens = p.origin(lamp + "/Housing"), p.origin(lamp + "/Red")
        facing_y = abs(lens[1] - centre[1]) > abs(lens[0] - centre[0])
        home = p.static(lamp)
        for color in ("Red", "Green"):
            ring = torus(0.028, 0.003, 32, 8).at(rotation=rot("x", 90) if facing_y else rot("y", 90)).at(p.origin(f"{lamp}/{color}"))
            p.put(home, color + "Bezel", ring, p.look("chrome"))
        if part.style != "auto":
            continue
        along, normal = (0, 1) if facing_y else (1, 0)
        out = np.sign(centre[normal] - leaf[normal])
        spot = centre.copy()
        spot[along] = 2 * leaf[along] - centre[along]
        spot[normal] = centre[normal] + out * 0.005
        spot[2] = 2.2
        size = np.array([0.05, 0.05, 0.05])
        size[along] = 0.2
        p.put(home, "Sensor", box(tuple(size), 0.01).at(spot), p.look("black_plastic"))
        size[along], size[normal], size[2] = 0.16, 0.002, 0.025
        window = spot.copy()
        window[normal] += out * 0.0255
        p.put(home, "SensorWindow", box(tuple(size), 0.001).at(window), p.look("glass_black"))


def door_reader(p, part):
    """A door's wall-mounted reader, on the wall where its pad was."""
    path = part.root + "Reader"
    back = p.origin(path) + (0, p.size(path)[1] / 2, 0)
    p.hide(path)
    reader(p, p.static(path), "Reader", back, p.color(path), (0.08, 0.024, 0.12), p.sensors[part.name])


def doorway_linings(p, scene):
    """Steel linings on the reveals and soffit of every doorway (inside the opening, 8 mm, no collider)."""
    frame = p.look("frame_steel")
    done = set()
    for room, gaps in scene.doorways.items():
        x0, y0 = scene.rooms[room]
        for axis, plane, u0, u1 in gaps:
            low = (x0, y0)[1 - axis]   # the room's near edge across this wall
            n = plane - 0.05 if abs(plane - low) < 1e-6 else plane + 0.05   # the wall slab lies outside the room
            mid = (u0 + u1) / 2
            key = (axis, round(mid, 3), round(n, 3))
            if key in done:
                continue
            done.add(key)
            home = p.static(f"Doorway_{axis}_{mid:.2f}_{n:.2f}")
            for k, (size, (u, z)) in enumerate((((0.008, 0.112, 2.15), (u0 + 0.004, 1.075)),
                                                ((0.008, 0.112, 2.15), (u1 - 0.004, 1.075)),
                                                ((u1 - u0, 0.112, 0.008), (mid, 2.146)))):
                shape, pos = (box(size, 0.002), (u, n, z)) if axis == 1 else (box((size[1], size[0], size[2]), 0.002), (n, u, z))
                p.put(home, f"Lining{k}", shape.at(pos), frame)


def socket(p, part):
    """Receptacle pedestal: steel column with plinth and cap, the class-coloured cup, a rubber floor pad, side vents."""
    root = part.root
    ped = root + "/Pedestal"
    a = p.origin(ped) - (0, 0, 0.3)
    home = p.static(root)
    p.rebind(ped, p.look("machine_grey"))
    for side in "NSEW":   # steel cup walls; the class colour is a band round their top
        cup = f"{root}/Wall{side}"
        color, size, centre = p.color(cup), p.size(cup), p.origin(cup)
        p.rebind(cup, p.look("steel"))
        band = box((size[0] + 0.002, size[1] + 0.002, 0.008), 0.001).at(centre + (0, 0, size[2] / 2 - 0.004))
        p.put(home, f"Band{side}", band, p.painted(color, False, 0.3))
    pedestal_trim(p, home, a)
    p.put(home, "Pad", box((0.09, 0.09, 0.003), 0.001).at(a + (0, 0, 0.6015)), p.look("rubber"))
    text = " / ".join(sorted({p.level.objects[i]["class"].upper() for i in part.accepts if "class" in p.level.objects[i]}))
    if text:   # what it takes, on a label plate on the front
        p.put(home, "Label", quad(0.16, 0.045).at(a + (0, -0.1008, 0.5)), p.printed(f"socket_{text}", prints.label([text], (640, 180)), False, 0.4))


def pedestal_trim(p, home, a):
    p.put(home, "Plinth", box((0.24, 0.24, 0.035), 0.006).at(a + (0, 0, 0.0175)), p.look("gunmetal"))
    p.put(home, "Cap", box((0.22, 0.22, 0.014), 0.004).at(a + (0, 0, 0.593)), p.look("gunmetal"))
    for side in (-1, 1):
        for k in range(4):
            slat = box((0.003, 0.12, 0.008), 0.001).at(a + (side * 0.1015, 0, 0.42 + 0.02 * k))
            p.put(home, f"Vent{side}_{k}", slat, p.look("rubber"))
    p.hex_bolts(home, "Bolt", [(a[0] + x, a[2] + 0.02) for x in (-0.1, 0.1)], a[1] - 0.12, p.look("steel"), 0.006)


def gearbox(p, part):
    """Machine pedestal with a bearing ring round the gear seat, a brass gear train on its side and an amber lamp."""
    root = part.root
    ped = root + "/Pedestal"
    a = p.origin(ped) - (0, 0, 0.3)
    home = p.static(root)
    p.rebind(ped, p.look("machine_grey"))
    pedestal_trim(p, home, a)
    p.put(home, "Bearing", torus(0.022, 0.004, 48, 10).at(a + (0, 0, 0.602)), p.look("brass"))
    # the spindle stands 1 mm proud of the cap, 5 mm under the ring's top: the gear's collider fills its bore (convex
    # decomposition), and a gear dropped off-centre rested tilted across a taller spindle and the ring, 2.5 mm off the ring
    p.put(home, "Spindle", cylinder(0.006, 0.59, 0.601, 0.001).at(a), p.look("steel"))
    for k, (r, dy, dz, teeth) in enumerate(((0.055, -0.03, 0.42, 22), (0.034, 0.055, 0.5, 14))):
        g = gear(r, r - 0.006, teeth, 0.01, 0.006).at(rotation=rot("y", 90))
        p.put(home, f"Gear{k}", g.at(a + (0.106, dy, dz)), p.look("brass"))
        p.put(home, f"Axle{k}", cylinder(0.008, 0, 0.012, 0.002).at(rotation=rot("y", 90)).at(a + (0.1, dy, dz)), p.look("steel"))
    p.put(home, "Lamp", lathe([(0, 0), (0.014, 0), (0.014, 0.006)] + [(0.012 * math.cos(t), 0.006 + 0.012 * math.sin(t))
                              for t in np.linspace(0, math.pi / 2, 6)], 24).at(rotation=TO_ROOM).at(a + (0.06, -0.1, 0.52)),
          p.look("lamp_amber", color=(0.9, 0.45, 0.05), roughness=0.15))
    p.put(home, "LampBezel", torus(0.0145, 0.003, 32, 8).at(rotation=TO_ROOM).at(a + (0.06, -0.101, 0.52)), p.look("chrome"))


def outlet(p, part):
    """Wall outlet: white cover plate with a steel cup."""
    p.rebind(part.root + "Plate", p.look("white_plastic"))
    for side in "TBLR":
        p.rebind(f"{part.root}Cup{side}", p.look("steel"))


def board(p, part):
    """Shape board: a walnut slab; its pockets' rims are dark powder-coated steel (pocket)."""
    p.rebind(part.root + "/Base", p.look("walnut"))


def pocket(p, part):
    for prim in p.stage.GetPrimAtPath(part.root).GetChildren():
        p.rebind(str(prim.GetPath()), p.look("gunmetal"))


def plate(p, part):
    """Load plate: diamond-tread steel inside a hazard-striped rim, in a dark floor frame."""
    root = part.root
    top = root + "/Top"
    w, d, t = p.size(top)
    p.hide(top)
    p.put(root, "Tread", box((w - 0.06, d - 0.06, t - 0.002), 0.002), p.look("diamond", True))
    hazard = p.look("hazard", True)
    for k, (size, at) in enumerate((((w, 0.03, t), (0, d / 2 - 0.015, 0)), ((w, 0.03, t), (0, -d / 2 + 0.015, 0)),
                                    ((0.03, d - 0.06, t), (w / 2 - 0.015, 0, 0)), ((0.03, d - 0.06, t), (-w / 2 + 0.015, 0, 0)))):
        p.put(root, f"Rim{k}", box(size, 0.004).at(at), hazard)
    a = p.origin(root)
    home = p.static(root)
    base = a[2] - 0.03   # the plate's spring rests on its stand (or the floor)
    for k, (size, at) in enumerate((((w + 0.05, 0.02, 0.012), (0, d / 2 + 0.014)), ((w + 0.05, 0.02, 0.012), (0, -d / 2 - 0.014)),
                                    ((0.02, d + 0.01, 0.012), (w / 2 + 0.014, 0)), ((0.02, d + 0.01, 0.012), (-w / 2 - 0.014, 0)))):
        p.put(home, f"Frame{k}", box(size, 0.003).at((a[0] + at[0], a[1] + at[1], base + 0.006)), p.look("gunmetal"))


# ---------------------------------------------------------------- portable objects

def portable(p, part, obj):
    """A carried object drawn as what it is; its cue colour (mark, class, tool colour) is kept."""
    root = part.root
    if obj.get("class") in SHAPE_COLORS:   # a shape piece: glossy painted plate, walnut knob, drawn as built
        for prim in p.stage.GetPrimAtPath(root).GetChildren():
            path = str(prim.GetPath())
            p.rebind(path, p.look("walnut", True) if path.endswith("/Knob") else p.painted(p.color(path), True, 0.3, "plastic"))
        return
    shape = root + "/Shape"
    s = p.size(shape)
    color = p.color(shape)
    p.hide(shape)
    kind = obj["type"]
    cls = obj.get("class")
    bottom = -s[2] / 2
    paint = p.painted(color, True, 0.35, "plastic")
    if kind == "key":   # an access card standing upright in a holder of its cue colour; picked by its top edge
        p.put(root, "Holder", box((0.05, 0.03, 0.02), 0.004).at((0, 0, bottom + 0.01)), paint)
        p.put(root, "Card", box((0.086, 0.0032, 0.054), 0.003).at((0, 0, bottom + 0.039)), p.look("white_plastic", True))
        face = p.printed("card_" + "_".join(f"{round(c * 100)}" for c in color), prints.access_card(color), True, 0.3)
        for side in (-1, 1):
            p.put(root, f"Face{side > 0}", quad(0.082, 0.05).at(rotation=rot("z", 90 + 90 * side)).at((0, side * 0.0022, bottom + 0.041)), face)
    elif kind == "magnet":
        outer = [(0.02 * math.cos(t), 0.02 * math.sin(t)) for t in np.linspace(0, math.pi, 24)]
        inner = [(0.008 * math.cos(t), 0.008 * math.sin(t)) for t in np.linspace(0, math.pi, 24)]
        outer = [(0.02, -0.012)] + outer + [(-0.02, -0.012)]
        inner = [(0.008, -0.012)] + inner + [(-0.008, -0.012)]
        body = slab(outer, inner, 0.028, closed=False).at(rotation=rot("x", 90)).at((0, 0, bottom + 0.016))
        p.put(root, "Horseshoe", body, p.painted(color if max(color) > 0.3 else (0.7, 0.05, 0.03), True, 0.3))
        for x in (-0.014, 0.014):
            p.put(root, f"Pole{x > 0}", box((0.012, 0.028, 0.008), 0.001).at((x, 0, bottom + 0.004)), p.look("chrome", True))
    elif kind == "plug":    # moulded block; its prong keeps the exact box
        p.put(root, "Case", box(s, 0.004), paint)
        p.rebind(root + "/Prong", p.look("chrome", True))
    elif kind == "gear":
        p.put(root, "Gear", gear(0.03, 0.025, 14, 0.05, 0.009).at((0, 0, bottom + 0.025)),
              p.painted(color, True, 0.35))
        # flush with the gear faces: a bush standing 1 mm proud hung 2.5 mm over the seat while the gear sat on its bearing
        p.put(root, "Bush", lathe([(0.009, -0.025), (0.013, -0.025), (0.013, 0.025), (0.009, 0.025), (0.009, -0.025)], 32)
              .at((0, 0, bottom + 0.025)), p.look("brass", True))
    elif cls == "weight":
        # a plain block: the pads pinch its full flat sides, which hold a 1 kg weight square in the hand (on a round
        # drum, or a narrower boss on top, it swung about the pads during the carry and dropped)
        body = box((0.06, 0.06, 0.06), 0.004).at((0, 0, 0.03))
        p.put(root, "Weight", body.at((0, 0, bottom)), p.painted(color, True, 0.5))
        p.put(root, "Label", quad(0.03, 0.014).at((0, -0.0305, bottom + 0.02)), p.printed("weight_label", prints.label(["1 kg"], (300, 140),
              (40, 40, 40), (240, 240, 235), False), True, 0.5))
    elif cls == "cell":
        p.put(root, "Can", box((0.058, 0.058, 0.05), 0.006).at((0, 0, bottom + 0.025)), paint)
        p.put(root, "Top", box((0.058, 0.058, 0.007), 0.003).at((0, 0, bottom + 0.0535)), p.look("black_plastic", True))
        p.put(root, "Label", quad(0.046, 0.026).at((0, -0.0295, bottom + 0.025)), p.printed("cell_label", prints.label(["6V", "LANTERN"], (360, 200),
              (250, 250, 250), (20, 30, 90), False), True, 0.4))
        for k, x in enumerate((-0.014, 0.014)):
            for j in range(4):
                p.put(root, f"Spring{k}_{j}", torus(0.005, 0.0012, 20, 6).at((x, 0, bottom + 0.06 + 0.003 * j)), p.look("steel", True))
    elif cls == "cartridge":
        p.put(root, "Body", lathe([(0, 0), (0.026, 0), (0.028, 0.003), (0.028, 0.05), (0.026, 0.053), (0, 0.053)], 48)
              .at((0, 0, bottom)), paint)
        for j in range(3):
            # ribs stand 0.7 mm proud: thin rings get no collider, and at 1.8 mm they sank into the basket floor under a
            # cartridge lying on its side
            p.put(root, f"Rib{j}", torus(0.0275, 0.0012, 48, 6).at((0, 0, bottom + 0.012 + 0.006 * j)), p.look("machine_grey", True))
        p.put(root, "Nozzle", cylinder(0.008, 0, 0.007, 0.001).at((0, 0, bottom + 0.053)), p.look("black_plastic", True))
        p.put(root, "Label", quad(0.03, 0.02).at((0, -0.0285, bottom + 0.034)), p.printed("cartridge_label", prints.label(["FILTER", "CARTRIDGE"], (360, 220),
              (245, 245, 240), (30, 30, 30)), True, 0.4))
    elif kind == "lamp":    # UV torch, an even octagonal bar: it lies on a flat (a round one rolls in the basket and turns
        # between the pads), and its top runs its whole length, so the pads pinch it at its middle (a wider head drew them to its end)
        body = lathe([(0, -0.05), (0.015, -0.05), (0.016, -0.047), (0.016, 0.043), (0.015, 0.046), (0, 0.046)], 8,
                     math.pi / 8).at(rotation=ALONG_X)
        p.put(root, "Body", body.at((0, 0, bottom + 0.015)), p.painted(color, True, 0.3, "brushed_steel"))
        p.put(root, "Lens", disc(0.013).at(rotation=rot("z", 90)).at((0.0462, 0, bottom + 0.015)), p.glow((0.45, 0.1, 1.0), 60.0))
        light = UsdLux.SphereLight.Define(p.stage, root + "/UVBeam")
        light.AddTranslateOp().Set(Gf.Vec3d(*UV_LENS))
        light.AddRotateYOp().Set(-90)   # USD spotlights emit along local -Z
        light.CreateNormalizeAttr(True)
        light.CreateRadiusAttr(0.002)
        light.CreateColorAttr((0.42, 0.08, 1.0))
        light.CreateIntensityAttr(1000)
        cone = UsdLux.ShapingAPI.Apply(light.GetPrim())
        cone.CreateShapingConeAngleAttr(UV_HALF_ANGLE)
        cone.CreateShapingConeSoftnessAttr(0.12)
        p.put(root, "Switch", box((0.012, 0.008, 0.004), 0.002).at((-0.01, 0, bottom + 0.0318)), p.look("rubber", True))
    elif kind == "tool":    # screwdriver
        handle = lathe([(0, -0.06), (0.012, -0.06), (0.015, -0.055), (0.016, -0.03), (0.014, -0.005), (0.011, 0.0),
                        (0.007, 0.004), (0, 0.004)], 12).at(rotation=ALONG_X)
        p.put(root, "Handle", handle.at((0.0, 0, bottom + 0.016)), p.look("tool_handle", True, texture="plastic", color=color,
                                                                             contrast=0.15, scale=0.1, roughness=0.12))
        p.put(root, "Shaft", cylinder(0.0032, 0.004, 0.085, 0.0).at(rotation=ALONG_X).at((0, 0, bottom + 0.016)), p.look("chrome", True))
        p.put(root, "Tip", box((0.012, 0.007, 0.0012), 0.0003).at((0.09, 0, bottom + 0.016)), p.look("chrome", True))
    elif kind in ("filter", "stencil"):   # framed sheet standing in a foot
        sheet = (p.look(f"filter_{_token(root)}", True, color=color, roughness=0.05, opacity=0.55) if kind == "filter"
                 else p.painted(color, True, 0.7, "paper"))
        p.put(root, "Sheet", box((0.044, 0.003, 0.04), 0.0005).at((0, 0, bottom + 0.027)), sheet)
        p.put(root, "Frame", slab([(0.025, -0.022), (0.025, 0.022), (-0.025, 0.022), (-0.025, -0.022)],
                                  [(0.021, -0.018), (0.021, 0.018), (-0.021, 0.018), (-0.021, -0.018)], 0.005).at(rotation=rot("x", 90))
              .at((0, 0, bottom + 0.027)), p.look("black_plastic", True))
        p.put(root, "Foot", box((0.05, 0.03, 0.006), 0.002).at((0, 0, bottom + 0.003)), p.look("black_plastic", True))
        # a grip tab on the frame: pinched by the 5 mm frame bar alone, the sheet swung about the pads and fell out of the basket
        p.put(root, "Grip", box((0.03, 0.012, 0.02), 0.002).at((0, 0, bottom + 0.059)), p.look("black_plastic", True))
        if kind == "stencil":
            for k, x in enumerate((-0.011, 0.0, 0.011)):
                p.put(root, f"Cut{k}", box((0.006, 0.0035, 0.016), 0.0005).at((x, 0, bottom + 0.027)), p.look("rubber", True))
    elif kind == "block":   # cut-out shadow block: walnut cube with slots through it
        p.put(root, "Block", box(s, 0.004).at((0, 0, bottom + s[2] / 2)), p.look("walnut", True))
        for k, x in enumerate((-0.013, 0.0, 0.013)):
            p.put(root, f"Cut{k}", box((0.006, s[1] + 0.001, 0.02), 0.0005).at((x, 0, bottom + 0.6 * s[2])), p.look("rubber", True))
    elif kind == "slide":   # slide storage box
        p.put(root, "Box", box((0.05, 0.05, 0.04), 0.004).at((0, 0, bottom + 0.02)), paint)
        p.put(root, "Lid", box((0.052, 0.052, 0.01), 0.003).at((0, 0, bottom + 0.045)), paint)
        p.put(root, "Label", quad(0.036, 0.018).at((0, -0.0255, bottom + 0.02)), p.printed("slide_label", prints.label(["SLIDES"], (360, 180)), True, 0.6))
    elif kind == "overlay":  # rolled transparency sheet with a band
        # short along X: the cabinet grasp closes the fingers along X and pinches it end to end (a 7 cm roll spread them
        # to 7.4 cm and turned out of the pinch; lying along Y it stood upright in the basket after the turn down).
        # Octagonal, flat side down: a round roll rolled off its spot.
        roll = lathe([(0.0, -0.022), (0.02, -0.022), (0.02, 0.022), (0.0, 0.022)], 8, math.pi / 8).at(rotation=ALONG_X)
        p.put(root, "Roll", roll.at((0, 0, bottom + 0.0185)), p.look(f"film_{_token(root)}", True, color=color, roughness=0.08, opacity=0.6))
        band = lathe([(0.0202, -0.003), (0.0202, 0.003)], 8, math.pi / 8).at(rotation=ALONG_X)
        p.put(root, "Band", band.at((0.008, 0, bottom + 0.0185)), p.look("rubber", True))
    elif kind == "can":     # aerosol can
        can = lathe([(0, 0), (0.021, 0), (0.022, 0.002), (0.022, 0.058), (0.018, 0.064), (0.012, 0.067), (0, 0.067)], 48)
        p.put(root, "Can", can.at((0, 0, bottom)), p.painted(color, True, 0.25))
        p.put(root, "Cap", cylinder(0.006, 0.067, 0.076, 0.002).at((0, 0, bottom)), p.look("white_plastic", True))
        p.put(root, "Band", lathe([(0.0222, 0.02), (0.0222, 0.045)], 48).at((0, 0, bottom)), p.look("white_plastic", True))
    else:                   # plain item: white plastic case with a latch
        p.put(root, "Case", box(s * (1.0, 0.85, 0.9), 0.006).at((0, 0, bottom + 0.45 * s[2])), paint)
        p.put(root, "Latch", box((0.014, 0.004, 0.01), 0.001).at((0, -0.43 * s[1], bottom + 0.6 * s[2])), p.look("chrome", True))


# ---------------------------------------------------------------- entry point

def apply(stage, scene, level):
    p = Props(stage)
    p.level = level
    # what a lockable's reader senses: an access card where a key_unlock opens it, else a magnet
    p.sensors = {}
    for inst in level.instances:
        if inst.atom in ("key_unlock", "magnet_unlock"):
            target = dict(inst.bind)["target"]
            if p.sensors.get(target) != "card":
                p.sensors[target] = "card" if inst.atom == "key_unlock" else "magnet"
    for key, part in scene.parts.items():
        kind = scene.kinds.get(key, part.kind)
        if kind in ("keypad", "uv_sheet", "scale"):
            continue
        if kind == "laser_mirror":
            laser_mirror(p, part)
        elif kind == "dial":
            dial(p, part, (roles(level, key) or {"knob"}).pop())
        elif kind in ("display", "reader"):
            display(p, part.root)
        elif kind == "viewpoint":   # a dark screen and its parking mark: hazard-striped tape printed on the floor
            display(p, part.root)
            # a sheet 1 mm over the floor needs no collider of its own; the 2 mm tile it replaces got one, and the
            # height-locked chassis wedged on it
            spot = part.root + "Spot"
            p.hide(spot)
            x, y, _ = p.origin(spot)
            p.put(p.static(part.root), "Spot", quad(0.3, 0.3).at((x, y, 0.001), rot("x", -90)), p.look("hazard"))
        elif kind == "portable":
            portable(p, part, level.objects[key])
        elif kind == "unscrew":
            unscrew_panel(p, part)
        else:
            {"clock": clock, "crank": crank, "lever": lever, "button": button, "flip": flip, "counter": counter, "fixture": fixture,
             "drawer": drawer, "cabinet": cabinet, "socket": socket, "door": door, "gearbox": gearbox, "plate": plate,
             "slider": slider, "bar": bar, "outlet": outlet, "board": board, "pocket": pocket}[kind](p, part)
        if p.exists(part.root + "Stand"):   # floor parts stand on wooden plinths
            p.rebind(part.root + "Stand", p.look("walnut"))
        if kind == "door" and p.exists(part.root + "Reader"):
            door_reader(p, part)
        if kind == "door":
            door_lamps(p, part)
    doorway_linings(p, scene)
    badges(p)
