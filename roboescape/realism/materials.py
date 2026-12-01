"""Render-only PBR upgrade of the scene's design materials.

Each role material (`/World/Materials/<name>`, see scenes.procedural.COLORS) also carries PhysX
friction, so it is never replaced: an OmniPBR MDL shader is added beside the UsdPreviewSurface and
connected to `outputs:mdl:surface`, which RTX prefers. Design colors are kept: textures are
desaturated detail maps multiplied by the original diffuse color. Cubes and cylinders have no UVs,
so textures use OmniPBR's box projection: world space for static props, object space for prims
under a rigid body (so the texture does not swim when a drawer slides).
"""

import re

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from . import library


LOOKS_ROOT = "/World/Realism/Looks"


def mdl_shader(stage, path):
    shader = UsdShade.Shader.Define(stage, path)
    shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    shader.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    shader.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    return shader


def connect_mdl(material, shader):
    for output in (material.CreateSurfaceOutput("mdl"), material.CreateDisplacementOutput("mdl"),
                   material.CreateVolumeOutput("mdl")):
        output.ConnectToSource(shader.ConnectableAPI(), "out")


def _set(shader, name, type_name, value, color_space=None):
    attr = shader.CreateInput(name, type_name)
    attr.Set(value)
    if color_space:
        attr.GetAttr().SetColorSpace(color_space)


def _texture(shader, name, path, raw):
    if path:
        _set(shader, name, Sdf.ValueTypeNames.Asset, Sdf.AssetPath(path), "raw" if raw else "sRGB")


def preview_inputs(material):
    """Design color, roughness, metallic and texture (if any) of the original UsdPreviewSurface."""
    result = {"color": (0.5, 0.5, 0.5), "roughness": 0.55, "metallic": 0.0, "texture": None,
              "texture_scale": None}
    for child in material.GetPrim().GetChildren():
        shader = UsdShade.Shader(child)
        if not shader or shader.GetIdAttr().Get() != "UsdPreviewSurface":
            continue
        for name in ("roughness", "metallic"):
            value = shader.GetInput(name)
            if value and value.Get() is not None:
                result[name] = float(value.Get())
        diffuse = shader.GetInput("diffuseColor")
        if diffuse is None:
            continue
        if diffuse.Get() is not None:
            result["color"] = tuple(float(v) for v in diffuse.Get())
        if diffuse.HasConnectedSource():
            source = diffuse.GetConnectedSources()[0][0].source
            texture = UsdShade.Shader(source.GetPrim())
            file_input, scale_input = texture.GetInput("file"), texture.GetInput("scale")
            if file_input and file_input.Get() is not None:
                result["texture"] = file_input.Get().resolvedPath or file_input.Get().path
            if scale_input and scale_input.Get() is not None:
                result["texture_scale"] = tuple(float(v) for v in scale_input.Get())[:3]
    return result


def author_look(shader, look, original, object_space):
    """Fill an OmniPBR shader from a look spec and the original design inputs."""
    T = Sdf.ValueTypeNames
    color = Gf.Vec3f(*original["color"])
    if "detail_normal" in look:
        # Printed clue: keep the authored print and mesh UVs; add paper fibre relief only.
        if original["texture"]:
            _texture(shader, "diffuse_texture", original["texture"], raw=False)
        _set(shader, "diffuse_color_constant", T.Color3f, color)
        _set(shader, "reflection_roughness_constant", T.Float, look.get("roughness", 0.8))
        _texture(shader, "detail_normalmap_texture", library.texture(look["detail_normal"], "nor_gl"), raw=True)
        _set(shader, "detail_bump_factor", T.Float, look.get("detail_strength", 0.35))
        _set(shader, "detail_texture_scale", T.Float2, Gf.Vec2f(1 / look["detail_scale"], 1 / look["detail_scale"]))
        return
    name = look["texture"]
    stats = library.stats(name)
    maps = {kind: library.texture(name, kind) for kind in ("diff", "rough", "nor_gl")}
    # OmniPBR's projected `texture_scale` is repeats per metre, so `scale_m` is a frequency (found on
    # renders: a 5 m composite authored with 5.0 repeated every 0.2 m).
    frequency = look.get("scale_m", 1.0)
    if look.get("composite"):
        # One large map per material: fine texture every tile_m plus stains, grime and scuffs.
        spec = dict(look["composite"])
        maps.update(library.composite(name, contrast=look.get("detail_contrast"), **spec))
        frequency = 1.0 / spec["period_m"]
    if look.get("keep_texture_color"):
        _texture(shader, "diffuse_texture", maps["diff"], raw=False)
        tint = original["texture_scale"] or (1.0, 1.0, 1.0)
        _set(shader, "diffuse_tint", T.Color3f, Gf.Vec3f(*tint))
    elif "detail_contrast" in look:
        # Grey detail map with mean 0.5: design color x wear pattern of chosen strength.
        detail = maps["diff"] if look.get("composite") else library.detail_albedo(name, look["detail_contrast"])
        _texture(shader, "diffuse_texture", detail, raw=False)
        _set(shader, "albedo_brightness", T.Float, 2.0)
        _set(shader, "diffuse_tint", T.Color3f, color)
    else:
        _texture(shader, "diffuse_texture", library.texture(name, "diff"), raw=False)
        _set(shader, "albedo_desaturation", T.Float, 1.0)
        _set(shader, "albedo_brightness", T.Float, 1.0 / max(stats["luma_mean_linear"], 1e-3))
        _set(shader, "diffuse_tint", T.Color3f, color)
    _texture(shader, "reflectionroughness_texture", maps["rough"], raw=True)
    if "roughness" in look:
        _set(shader, "reflection_roughness_texture_influence", T.Float, 0.0)
        _set(shader, "reflection_roughness_constant", T.Float, look["roughness"])
    else:
        # Influence < 1 blends the texture's wear toward the designed constant roughness.
        _set(shader, "reflection_roughness_constant", T.Float, look.get("roughness_base", original["roughness"]))
        _set(shader, "reflection_roughness_texture_influence", T.Float, look.get("roughness_scale", 1.0))
    metal = library.texture(name, "metal")
    if metal and look.get("metallic") is None:
        _texture(shader, "metallic_texture", metal, raw=True)
        _set(shader, "metallic_texture_influence", T.Float, 1.0)
    else:
        _set(shader, "metallic_constant", T.Float, float(look.get("metallic", original["metallic"])))
    _texture(shader, "normalmap_texture", maps["nor_gl"], raw=True)
    _set(shader, "bump_factor", T.Float, look.get("normal", 1.0))
    ao = library.texture(name, "ao")
    if ao:
        _texture(shader, "ao_texture", ao, raw=True)
        _set(shader, "ao_to_diffuse", T.Float, 0.5)
    _set(shader, "project_uvw", T.Bool, True)
    _set(shader, "world_or_object", T.Bool, not object_space)
    _set(shader, "texture_scale", T.Float2, Gf.Vec2f(frequency, frequency))


def _look_for(name, rules):
    return next((look for pattern, look in rules if re.search(pattern, name)), None)


def _dynamic(prim):
    while prim and prim.GetPath() != Sdf.Path.absoluteRootPath:
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            return True
        prim = prim.GetParent()
    return False


# (regex on Material prim name, look name)
RULES = [
    [r"^Sign_", "paper_print"],
    [r"^(white|yellow|red|green|blue)$", "plastic"],
    [r"^(metal|wood)$", "painted_metal"],
    [r"^clue$", "powder_coat_dark"],
    [r"^rubber$", "rubber"],
    [r"^floor$", "concrete_floor"],
    [r"^wall$", "plaster_wall"],
]
LOOKS = {
    "painted_metal": {"texture": "painted_metal", "detail_contrast": 0.1, "scale_m": 0.6, "roughness_scale": 0.2,
                      "metallic": 0.0, "normal": 0.3},
    "powder_coat_dark": {"texture": "powder_coat_dark", "detail_contrast": 0.25, "scale_m": 0.5, "normal": 0.5},
    "plastic": {"texture": "plastic", "detail_contrast": 0.4, "scale_m": 0.4, "normal": 0.3},
    "rubber": {"texture": "rubber", "detail_contrast": 0.6, "scale_m": 0.2, "normal": 0.8},
    # sealed plant-room concrete: semi-gloss, mirrors the ceiling panels
    "concrete_floor": {"texture": "concrete_floor", "scale_m": 2.0, "normal": 0.6, "keep_texture_color": True,
                       "roughness_base": 0.18, "roughness_scale": 0.45,
                       "composite": {"period_m": 6.0, "tile_m": 1.5, "macro": 0.25, "macro_m": 1.0, "seed": 2}},
    "plaster_wall": {"texture": "plaster_wall", "detail_contrast": 0.12, "normal": 0.5,
                     "composite": {"period_m": 5.0, "tile_m": 1.0, "macro": 0.12, "macro_m": 0.8, "grime": 0.5,
                                   "grime_m": 0.3, "seed": 1}},   # no scuffs: on our 2.4 m walls they render at mid-height
    "paper_print": {"detail_normal": "paper", "detail_scale": 6.0, "roughness": 0.78},
}


def apply(stage, root="/World"):
    """Upgrade every Material under `root` matched by RULES. Returns a report dict."""
    rules, looks = RULES, LOOKS
    report = {"upgraded": {}, "object_space_variants": {}, "skipped": []}
    materials = [UsdShade.Material(p) for p in Usd.PrimRange(stage.GetPrimAtPath(root))
                 if p.IsA(UsdShade.Material) and not str(p.GetPath()).startswith(LOOKS_ROOT)
                 and "/World/Robot/" not in str(p.GetPath())]
    users = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if not prim.IsA(UsdGeom.Gprim):
            continue
        bound = UsdShade.MaterialBindingAPI(prim).GetDirectBinding().GetMaterial()
        if bound:
            users.setdefault(bound.GetPath(), []).append(prim)
    for material in materials:
        name = material.GetPrim().GetName()
        look_name = _look_for(name, rules)
        if look_name is None:
            report["skipped"].append(name)
            continue
        look = looks[look_name]
        original = preview_inputs(material)
        shader = mdl_shader(stage, str(material.GetPath()) + "/RealismMDL")
        author_look(shader, look, original, object_space=False)
        connect_mdl(material, shader)
        report["upgraded"][name] = look_name
        if look.get("detail_normal"):
            continue
        movers = [p for p in users.get(material.GetPath(), []) if _dynamic(p)]
        if not movers:
            continue
        variant_path = f"{LOOKS_ROOT}/{name}_object"
        variant = UsdShade.Material.Define(stage, variant_path)
        variant_shader = mdl_shader(stage, variant_path + "/RealismMDL")
        author_look(variant_shader, look, original, object_space=True)
        connect_mdl(variant, variant_shader)
        for prim in movers:
            # allPurpose only: PhysX reads the separate physics-purpose binding, which stays.
            UsdShade.MaterialBindingAPI(prim).Bind(variant)
        report["object_space_variants"][name] = [str(p.GetPath()) for p in movers]
    return report
