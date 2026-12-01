"""Interior lighting.

Rooms are roofless and lit by a sky dome. Each room gets a single-sided ceiling at wall height
facing down, the dome is dimmed to night level, and two suspended LED panel models per room
carry a rect light at a 5200 K white point; the robot cameras auto-expose (see RENDER).
"""

import math

from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

from roboescape.scenes.procedural import HEIGHT, ROOM_X, ROOM_Y, WALL

from . import library
from .materials import _set, _texture, connect_mdl, mdl_shader

ROOT = "/World/Realism"
PANEL = "assets_hf/nvidia/lamp_ceiling_1m_rectangle_a01/simready_usd/sm_lamp_ceiling_1m_rectangle_a01_01.usd"
DOME_EXPOSURE, PANEL_INTENSITY, TEMPERATURE_K = -5.0, 15000.0, 5200.0


def blackbody_rgb(kelvin):
    """Approximate linear sRGB white point of a blackbody (Tanner Helland fit, normalized)."""
    t = kelvin / 100.0
    r = 255.0 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
    g = 99.4708025861 * math.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * (t - 60) ** -0.0755148492
    b = 255.0 if t >= 66 else (0.0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307)
    srgb = [min(max(c, 0.0), 255.0) / 255.0 for c in (r, g, b)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb]
    return tuple(c / max(linear) for c in linear)


def ceiling_material(stage):
    material = UsdShade.Material.Define(stage, ROOT + "/Looks/Ceiling")
    shader = mdl_shader(stage, ROOT + "/Looks/Ceiling/RealismMDL")
    T = Sdf.ValueTypeNames
    _texture(shader, "diffuse_texture", library.texture("ceiling_tiles", "diff"), raw=False)
    _set(shader, "diffuse_tint", T.Color3f, Gf.Vec3f(0.86, 0.86, 0.84))
    _texture(shader, "reflectionroughness_texture", library.texture("ceiling_tiles", "rough"), raw=True)
    _set(shader, "reflection_roughness_texture_influence", T.Float, 1.0)
    _texture(shader, "normalmap_texture", library.texture("ceiling_tiles", "nor_gl"), raw=True)
    _set(shader, "metallic_constant", T.Float, 0.0)
    connect_mdl(material, shader)
    return material


def ceiling(stage, room, x0, y0, material, tile=1.2):
    x0, x1, y0, y1, z = x0 - WALL / 2, x0 + ROOM_X + WALL / 2, y0 - WALL / 2, y0 + ROOM_Y + WALL / 2, HEIGHT
    mesh = UsdGeom.Mesh.Define(stage, f"{ROOT}/Ceiling/{room}")
    # Winding gives a -Z normal: visible from inside the room, culled from above.
    mesh.CreatePointsAttr([Gf.Vec3f(x0, y0, z), Gf.Vec3f(x0, y1, z), Gf.Vec3f(x1, y1, z), Gf.Vec3f(x1, y0, z)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateNormalsAttr([Gf.Vec3f(0, 0, -1)] * 4)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(False)
    u, v = (x1 - x0) / tile, (y1 - y0) / tile
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                            UsdGeom.Tokens.faceVarying).Set([(0, 0), (0, v), (u, v), (u, 0)])
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def panels(stage, room, x0, y0, white):
    size, center, low, unit = library.asset_bounds(PANEL)
    y = y0 + ROOM_Y / 2
    for k, x in enumerate((x0 + ROOM_X / 2 - 0.6 * size[0], x0 + ROOM_X / 2 + 0.6 * size[0])):
        anchor = (center[0] / unit, center[1] / unit, low[2] / unit)
        library.reference(stage, f"{ROOT}/Lights/{room}/Panel{k}", PANEL, (x, y, HEIGHT - size[2]), 0.0, anchor)
        light = UsdLux.RectLight.Define(stage, f"{ROOT}/Lights/{room}/Emitter{k}")
        light.CreateWidthAttr(0.95 * size[0])
        light.CreateHeightAttr(0.9 * size[1])
        light.CreateIntensityAttr(PANEL_INTENSITY)
        light.CreateColorAttr(Gf.Vec3f(*white))
        UsdGeom.Xformable(light).AddTranslateOp().Set(Gf.Vec3d(x, y, HEIGHT - size[2] - 0.005))
        # the panel's own emissive diffuser does not read as lit; show the emitter itself instead
        light.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(True)


def apply(stage, scene):
    for prim in stage.Traverse():
        if prim.IsA(UsdLux.DomeLight):
            UsdLux.DomeLight(prim).CreateExposureAttr(DOME_EXPOSURE)
    material = ceiling_material(stage)
    white = blackbody_rgb(TEMPERATURE_K)
    for room, (x0, y0) in scene.rooms.items():
        ceiling(stage, room, x0, y0, material)
        panels(stage, room, x0, y0, white)
