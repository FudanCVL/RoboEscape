"""USD geometry, rigid bodies, joints and material authoring."""

import tempfile

from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, PhysxSchema

FONT = "DejaVuSans-Bold.ttf"   # covers the keypad symbol set (roboescape.tasks.generate KEYSETS)


def transform(prim, position, orientation=(1, 0, 0, 0)):
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, position)))
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(float(orientation[0]), Gf.Vec3d(*map(float, orientation[1:]))))


def material(stage, name, color, friction=0.8, roughness=0.55, metallic=0.0):
    path = "/World/Materials/" + name
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    physics = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    physics.CreateStaticFrictionAttr(friction)
    physics.CreateDynamicFrictionAttr(friction)
    physics.CreateRestitutionAttr(0.0)
    return mat


def collider(prim, mat):
    UsdPhysics.CollisionAPI.Apply(prim)
    api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    api.CreateContactOffsetAttr(0.002)
    api.CreateRestOffsetAttr(0.0)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)
    UsdShade.MaterialBindingAPI(prim).Bind(mat, materialPurpose="physics")


def box(stage, path, pos, size, mat, collision=True):
    geom = UsdGeom.Cube.Define(stage, path)
    geom.CreateSizeAttr(1.0)
    transform(geom.GetPrim(), pos)
    UsdGeom.Xformable(geom).AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(mat)
    if collision:
        collider(geom.GetPrim(), mat)
    return geom.GetPrim()


def cylinder(stage, path, pos, radius, height, axis, mat):
    geom = UsdGeom.Cylinder.Define(stage, path)
    geom.CreateRadiusAttr(radius)
    geom.CreateHeightAttr(height)
    geom.CreateAxisAttr(axis)
    transform(geom.GetPrim(), pos)
    collider(geom.GetPrim(), mat)
    return geom.GetPrim()


def prism(stage, path, outline, z0, z1, mat, top=None):
    """Convex solid from a counter-clockwise 2D outline at height z0 to ``top`` (a matching outline, default the
    same) at z1, colliding as its convex hull."""
    n = len(outline)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(float(x), float(y), float(z)) for z, ring in ((z0, outline), (z1, top or outline)) for x, y in ring])
    sides = [[k, (k + 1) % n, n + (k + 1) % n, n + k] for k in range(n)]
    faces = [list(range(n))[::-1], list(range(n, 2 * n))] + sides
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr("none")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    collider(mesh.GetPrim(), mat)
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
    return mesh.GetPrim()


def body(stage, path, pos, mass):
    prim = UsdGeom.Xform.Define(stage, path).GetPrim()
    transform(prim, pos)
    UsdPhysics.RigidBodyAPI.Apply(prim)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
    api = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    api.CreateSolverPositionIterationCountAttr(32)
    api.CreateSolverVelocityIterationCountAttr(8)
    api.CreateEnableCCDAttr(True)
    PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
    return prim


def joint(stage, cls, path, body0, body1, pos0, pos1, axis=None, limits=None):
    obj = cls.Define(stage, path)
    if body0 is not None:
        obj.CreateBody0Rel().SetTargets([body0])
    obj.CreateBody1Rel().SetTargets([body1])
    obj.CreateLocalPos0Attr(Gf.Vec3f(*map(float, pos0)))
    obj.CreateLocalPos1Attr(Gf.Vec3f(*map(float, pos1)))
    obj.CreateLocalRot0Attr(Gf.Quatf(1))
    obj.CreateLocalRot1Attr(Gf.Quatf(1))
    obj.CreateCollisionEnabledAttr(False)
    if axis is not None:
        obj.CreateAxisAttr(axis)
    if limits is not None:
        obj.CreateLowerLimitAttr(limits[0])
        obj.CreateUpperLimitAttr(limits[1])
    return obj


def drive(obj, kind, stiffness, damping, force):
    api = UsdPhysics.DriveAPI.Apply(obj.GetPrim(), kind)
    api.CreateTypeAttr("force")
    api.CreateStiffnessAttr(stiffness)
    api.CreateDampingAttr(damping)
    api.CreateMaxForceAttr(force)
    api.CreateTargetPositionAttr(0.0)
    api.CreateTargetVelocityAttr(0.0)
    return api


def sign(stage, path, center, width, height, lines, facing=(0.0, -1.0)):
    """Printed card facing ``facing`` (a horizontal unit vector): black text lines on white."""
    image = Image.new("RGBA", (round(width * 1000), round(height * 1000)), "white")
    draw = ImageDraw.Draw(image)
    size = image.height // (len(lines) + 1)
    while max(ImageFont.truetype(FONT, size).getlength(line) for line in lines) > 0.9 * image.width:
        size -= 2
    font = ImageFont.truetype(FONT, size)
    for i, line in enumerate(lines):
        draw.text((image.width / 2, image.height * (i + 1) / (len(lines) + 1)), line, "black", font, anchor="mm")
    return printed(stage, path, center, width, height, image, facing)


def printed(stage, path, center, width, height, image, facing=(0.0, -1.0)):
    """A ``width`` x ``height`` quad facing ``facing`` (horizontal unit vector, in the parent's frame) showing an RGBA
    image; transparent pixels are cut out, so a print lies on any surface behind it."""
    # one file per build: concurrent Isaac processes share TMPDIR, and rewriting a loaded texture crashes the renderer
    with tempfile.NamedTemporaryFile(prefix="roboescape-print-", suffix=".png", delete=False) as stream:
        image.save(stream, format="PNG")
    texture = stream.name
    mat = material(stage, "Print_" + path.strip("/").replace("/", "_"), (1, 1, 1), roughness=0.85)
    shader = UsdShade.Shader(stage.GetPrimAtPath(str(mat.GetPath()) + "/Shader"))
    uv = UsdShade.Shader.Define(stage, str(mat.GetPath()) + "/UV")
    uv.CreateIdAttr("UsdPrimvarReader_float2")
    uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex = UsdShade.Shader.Define(stage, str(mat.GetPath()) + "/Print")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(texture))
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
    tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    tex.CreateOutput("a", Sdf.ValueTypeNames.Float)
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(tex.ConnectableAPI(), "a")
    shader.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(0.5)
    x, y, z = center
    rx, ry = -facing[1] * width / 2, facing[0] * width / 2   # the reader's right, half a card wide
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(x - rx, y - ry, z - height / 2), Gf.Vec3f(x + rx, y + ry, z - height / 2),
                           Gf.Vec3f(x + rx, y + ry, z + height / 2), Gf.Vec3f(x - rx, y - ry, z + height / 2)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateSubdivisionSchemeAttr("none")
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                            UsdGeom.Tokens.faceVarying).Set([(0, 0), (1, 0), (1, 1), (0, 1)])
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    return mesh.GetPrim()
