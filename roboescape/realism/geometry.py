"""Rounded edges for the scene's box and cylinder primitives.

Perfectly sharp `Cube` edges never catch light, which is one of the strongest CG tells.
Each eligible Cube prim is retyped *in place* to a Mesh with the same unit extent and a
few-millimetre rounded edge, so paths, transforms, bindings, joints and contact reports are
unchanged. Colliders keep an exact box via `MeshCollisionAPI` approximation `boundingCube`
(the rounded mesh's bounds equal the original cube).
"""

import math

import numpy as np
from pxr import Gf, UsdGeom, UsdPhysics, UsdShade, Vt


def _samples(half, radius, segments):
    """1D sample positions on [-half, half] that place `segments` steps inside each rounded end."""
    inner = half - radius
    arc = [inner + radius * np.sin(np.pi / 2 * k / segments) for k in range(segments + 1)]
    return np.array([-a for a in reversed(arc)] + arc)


def rounded_box(half, radius, segments=3):
    """Points, normals, face counts and indices of a rounded box with half extents `half`."""
    points, normals, indices = [], [], []
    inner = half - radius
    for axis in range(3):
        for sign in (-1.0, 1.0):
            u_axis, v_axis = [a for a in range(3) if a != axis]
            us, vs = _samples(half[u_axis], radius, segments), _samples(half[v_axis], radius, segments)
            base = len(points)
            for v in vs:
                for u in us:
                    p = np.zeros(3)
                    p[axis], p[u_axis], p[v_axis] = sign * half[axis], u, v
                    core = np.clip(p, -inner, inner)
                    offset = p - core
                    norm = np.linalg.norm(offset)
                    direction = offset / norm if norm > 1e-9 else np.eye(3)[axis] * sign
                    points.append(core + radius * direction)
                    normals.append(direction)
            nu = len(us)
            for j in range(len(vs) - 1):
                for i in range(nu - 1):
                    a, b = base + j * nu + i, base + j * nu + i + 1
                    c, d = base + (j + 1) * nu + i + 1, base + (j + 1) * nu + i
                    quad = [a, b, c, d]
                    # Keep outward winding for every face orientation.
                    if (sign > 0) == (axis == 1):
                        quad = quad[::-1]
                    indices.extend(quad)
    count = len(indices) // 4
    return np.array(points), np.array(normals), [4] * count, indices


def smooth_cylinder(radius, height, axis, segments=48, bevel=0.0015):
    """Points, normals, counts, indices of a capped cylinder with a small rounded rim."""
    bevel = min(bevel, 0.25 * radius, 0.25 * height)
    h = height / 2
    # Profile (r, z, normal_r, normal_z) from bottom centre to top centre, rim rounded with 3 steps.
    profile = [(0.0, -h, 0.0, -1.0)]
    for k in range(4):
        a = math.pi / 2 * k / 3
        profile.append((radius - bevel + bevel * math.sin(a), -h + bevel - bevel * math.cos(a), math.sin(a), -math.cos(a)))
    for k in range(4):
        a = math.pi / 2 * k / 3
        profile.append((radius - bevel + bevel * math.cos(a), h - bevel + bevel * math.sin(a), math.cos(a), math.sin(a)))
    profile.append((0.0, h, 0.0, 1.0))
    points, normals = [], []
    for r, z, nr, nz in profile:
        for s in range(segments):
            t = 2 * math.pi * s / segments
            points.append((r * math.cos(t), r * math.sin(t), z))
            normals.append((nr * math.cos(t), nr * math.sin(t), nz))
    counts, indices = [], []
    for i in range(len(profile) - 1):
        for s in range(segments):
            a, b = i * segments + s, i * segments + (s + 1) % segments
            c, d = b + segments, a + segments
            counts.append(4)
            indices.extend([a, b, c, d])
    points, normals = np.array(points), np.array(normals)
    order = {"X": [1, 2, 0], "Y": [2, 0, 1], "Z": [0, 1, 2]}[axis]
    # Map local (r-plane, r-plane, axial) to the cylinder's axis; keep handedness for winding.
    remap = np.zeros((3, 3))
    for src, dst in enumerate(order):
        remap[dst, src] = 1.0
    if np.linalg.det(remap) < 0:
        remap[:, 0] *= -1
    return points @ remap.T, normals @ remap.T, counts, indices


def smooth_cylinders(stage, report):
    """Replace faceted implicit cylinders by smooth meshes (colliders keep their implicit shape)."""
    exclude = EXCLUDE
    for prim in list(stage.Traverse()):
        path = str(prim.GetPath())
        if prim.GetTypeName() != "Cylinder" or path.startswith(exclude):
            continue
        if UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        cylinder = UsdGeom.Cylinder(prim)
        radius, height = cylinder.GetRadiusAttr().Get() or 1.0, cylinder.GetHeightAttr().Get() or 2.0
        axis = cylinder.GetAxisAttr().Get() or "Z"
        points, normals, counts, indices = smooth_cylinder(radius, height, axis)
        half = np.abs(points).max(axis=0)
        material = UsdShade.MaterialBindingAPI(prim).GetDirectBinding().GetMaterial()
        if prim.HasAPI(UsdPhysics.CollisionAPI) or prim.HasAPI(UsdPhysics.RigidBodyAPI):
            sibling = UsdGeom.Mesh.Define(stage, path + "_Smooth")
            sibling.AddTransformOp().Set(UsdGeom.Xformable(prim).GetLocalTransformation())
            _author_mesh(sibling, points, normals, counts, indices, half)
            if material:
                UsdShade.MaterialBindingAPI.Apply(sibling.GetPrim()).Bind(material)
            UsdGeom.Imageable(prim).MakeInvisible()
        else:
            for name in ("radius", "height", "axis", "extent"):
                if prim.HasAttribute(name):
                    prim.RemoveProperty(name)
            prim.SetTypeName("Mesh")
            _author_mesh(UsdGeom.Mesh(prim), points, normals, counts, indices, half)
        report["smooth_cylinders"] = report.get("smooth_cylinders", 0) + 1


def _scale(prim):
    for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeScale:
            return np.array(op.Get(), dtype=float)
    return np.ones(3)


def _author_mesh(mesh, local_points, local_normals, counts, indices, half):
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in local_points]))
    mesh.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(*n) for n in local_normals]))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*(-half)), Gf.Vec3f(*half)]))


# Cubes between 4 mm and 2.45 m get a 6 mm rounded edge (walls and floor slabs are skipped).
RADIUS_M, MAX_DIM_M, MIN_DIM_M = 0.006, 2.45, 0.004
EXCLUDE = ("/World/Robot",)


def apply(stage):
    """Visual-only cubes are retyped in place (runtime material/visibility edits keep working).
    Collider cubes keep their analytic box for PhysX and get an invisible-to-physics rounded
    sibling with the same transform and look, so simulation is unchanged."""
    report = {"rounded_in_place": 0, "rounded_siblings": 0, "skipped": 0}
    radius_m, max_dim, min_dim, exclude = RADIUS_M, MAX_DIM_M, MIN_DIM_M, EXCLUDE
    for prim in list(stage.Traverse()):
        path = str(prim.GetPath())
        if prim.GetTypeName() != "Cube" or path.startswith(exclude):
            continue
        if UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        cube = UsdGeom.Cube(prim)
        size = cube.GetSizeAttr().Get() or 2.0
        scale = _scale(prim)
        dims = np.abs(scale) * size
        if dims.max() > max_dim or dims.min() < min_dim or prim.HasAPI(UsdPhysics.RigidBodyAPI):
            report["skipped"] += 1
            continue
        radius = min(radius_m, 0.3 * dims.min())
        points, normals, counts, indices = rounded_box(dims / 2, radius)
        # Author in the prim's local (pre-scale) space; normals follow the inverse-transpose.
        local_points = points / np.abs(scale)
        local_normals = normals * np.abs(scale)
        local_normals /= np.linalg.norm(local_normals, axis=1, keepdims=True)
        half = dims / 2 / np.abs(scale)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            sibling = UsdGeom.Mesh.Define(stage, path + "_Rounded")
            sibling.AddTransformOp().Set(UsdGeom.Xformable(prim).GetLocalTransformation())
            _author_mesh(sibling, local_points, local_normals, counts, indices, half)
            material = UsdShade.MaterialBindingAPI(prim).GetDirectBinding().GetMaterial()
            if material:
                UsdShade.MaterialBindingAPI.Apply(sibling.GetPrim()).Bind(material)
            UsdGeom.Imageable(prim).MakeInvisible()
            report["rounded_siblings"] += 1
            continue
        for name in ("size", "extent"):
            if prim.HasAttribute(name):
                prim.RemoveProperty(name)
        prim.SetTypeName("Mesh")
        _author_mesh(UsdGeom.Mesh(prim), local_points, local_normals, counts, indices, half)
        report["rounded_in_place"] += 1
    smooth_cylinders(stage, report)
    return report
