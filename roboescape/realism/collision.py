"""Colliders that match what the cameras see: every visible prim outside the robot collides as it is drawn.

props.py draws mechanism templates as render-only Look meshes and hides the primitives they replace (tagged
REPLACED); dressing references props without colliders. Run after props,
geometry and dressing, this pass makes the visible geometry the collision geometry:

- a hidden collider tagged REPLACED stops colliding;
- every visible Gprim without an enabled collider gets one, except prints no thicker than FLAT_M lying on an enabled
  collider of the same body (within GAP_M = 2 mm of it, inside that collider's outline), and
  geometry.py's rounded twins, whose hidden primitive keeps the exact box:
  - a solid, static or under a rigid body: its convex hull, or a convex decomposition when the mesh fills less than
    CONVEX of its hull (rims, gears, horseshoes, key bows, lathe handles, furniture);
  - an open sheet: the triangle mesh itself;
  with the physics material of the nearest original collider of the same body (static decoration: of the nearest
  part) and the project's contact offsets (roboescape.sim.primitives.collider);
- a jointed mechanism body whose colliders change gets explicit centre of mass and inertia computed from its
  original primitives, as PhysX computed them before, so joint drives and the bridge's thresholds see the same
  dynamics; a portable keeps its authored mass and PhysX derives its centre of mass and inertia from the new shape
  (a round lamp or roll balanced on its old box's centre would roll away);
- jointed mechanism bodies and the static decoration under /World/Realism/Props are collision groups that ignore
  each other: hinge pins, gear cases and doorway linings overlap or graze the moving parts they dress, which never
  touched them. The robot and portable objects collide with both.
"""

import numpy as np
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .props import ROOT as PROPS

REPLACED = "realism:replaced"   # customData key props.py sets on the primitives it hides
GROUPS = "/World/Realism/Collision"
FLAT_M = 0.002                  # only flat prints at or below the project's 2 mm exception are exempt
GAP_M = 0.002                   # a print may be at most 2 mm from its enabled backing collider
CONVEX = 0.95                   # mesh volume / hull volume below this: convex decomposition
SKIP = ("/World/Robot",)


def _enabled(prim):
    return prim.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False


def _visible(prim):
    image = UsdGeom.Imageable(prim)
    return image.ComputeVisibility() != UsdGeom.Tokens.invisible and image.ComputePurpose() in (UsdGeom.Tokens.default_,
                                                                                               UsdGeom.Tokens.render)


def body_of(prim):
    """The nearest enabled rigid body at or above prim, or None (static)."""
    while prim.GetPath() != prim.GetPath().absoluteRootPath:
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) and UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get() is not False:
            return prim
        prim = prim.GetParent()
    return None


def triangles(mesh):
    """Points (local) and triangle vertex indices of a polygon mesh (fan triangulation)."""
    points = np.array(mesh.GetPointsAttr().Get(), float)
    counts, indices = mesh.GetFaceVertexCountsAttr().Get(), np.array(mesh.GetFaceVertexIndicesAttr().Get())
    tris, start = [], 0
    for n in counts:
        tris += [(indices[start], indices[start + k], indices[start + k + 1]) for k in range(1, n - 1)]
        start += n
    return points, np.array(tris, int).reshape(-1, 3)


def _box(prim, cache):
    r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    return np.array(r.GetMin()), np.array(r.GetMax())


def _thin(prim, cache):
    return min(cache.ComputeLocalBound(prim).ComputeAlignedRange().GetSize()) <= FLAT_M


def _flat_mesh(prim, cache):
    """A zero-volume sheet, as used by a printed quad.

    Thin closed meshes such as a screwdriver blade remain three-dimensional
    solids and must use a convex collider even when their smallest extent is
    below the paper exception.
    """
    if not prim.IsA(UsdGeom.Mesh) or not _thin(prim, cache):
        return False
    points, _ = triangles(UsdGeom.Mesh(prim))
    return len(points) < 4 or np.linalg.matrix_rank(points - points[0]) < 3


def printed(prim, cache, solids):
    """A flat print attached to a real collider of the same body.

    ``solids`` contains only enabled collider bounds.  In particular, a moving body's
    aggregate AABB is not a valid backing surface because it can span an empty recess.
    """
    if not _flat_mesh(prim, cache):
        return False
    lo, hi = _box(prim, cache)
    normal = np.argmin(hi - lo)
    face = np.arange(3) != normal
    body = body_of(prim)
    return any(b == body and (lo[face] >= a[face] - GAP_M).all() and (hi[face] <= z[face] + GAP_M).all()
               and lo[normal] <= z[normal] + GAP_M and hi[normal] >= a[normal] - GAP_M for b, a, z in solids)


def twin_covered(stage, prim):
    """geometry.py's rounded/smooth sibling of a primitive that keeps the exact collider."""
    path = str(prim.GetPath())
    for suffix in ("_Rounded", "_Smooth"):
        if path.endswith(suffix):
            twin = stage.GetPrimAtPath(path[: -len(suffix)])
            return twin.IsValid() and _enabled(twin)
    return False


def uncovered(stage):
    """Visible Gprims outside the robot that nothing makes collide (flat prints excluded)."""
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render,
                                                       UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide])
    prims = [p for p in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Gprim)]
    # The exception is limited to a print resting on an actual enabled collider.
    # A union AABB of a moving body would incorrectly turn an empty recess into a
    # backing surface and allow a visible solid with no collider to pass coverage.
    solids = [(body_of(p), *_box(p, cache)) for p in prims if _enabled(p)]
    return [prim for prim in prims if not str(prim.GetPath()).startswith(SKIP) and _visible(prim)
            and not _enabled(prim) and not printed(prim, cache, solids) and not twin_covered(stage, prim)]


def concave(mesh):
    points, tris = triangles(mesh)
    # A print or open sheet has no three-dimensional hull.  Keep it as a
    # triangle mesh instead of passing coplanar points to Qhull.
    if len(points) < 4 or np.linalg.matrix_rank(points - points[0]) < 3:
        return False
    a, b, c = points[tris[:, 0]], points[tris[:, 1]], points[tris[:, 2]]
    volume = abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6
    return volume < CONVEX * ConvexHull(points).volume


def _moments(prim, to_body):
    """Volume, centroid and central second moment (body frame) of a Cube or Cylinder collider."""
    m = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * to_body)
    a, t = m[:3, :3], m[3, :3]
    if prim.IsA(UsdGeom.Cube):
        s = UsdGeom.Cube(prim).GetSizeAttr().Get()
        volume, second = s ** 3, np.eye(3) * s ** 5 / 12
    else:
        cylinder = UsdGeom.Cylinder(prim)
        r, h = cylinder.GetRadiusAttr().Get(), cylinder.GetHeightAttr().Get()
        volume = np.pi * r * r * h
        second = np.eye(3) * volume * r * r / 4
        axis = "XYZ".index(cylinder.GetAxisAttr().Get())
        second[axis, axis] = volume * h * h / 12
    det = abs(np.linalg.det(a))
    return volume * det, t, det * a.T @ second @ a


def mass_properties(body, colliders):
    """Centre of mass, diagonal inertia and principal axes PhysX derives from `colliders` at uniform density."""
    to_body = UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
    parts = [_moments(prim, to_body) for prim in colliders]
    volume = sum(v for v, _, _ in parts)
    mass_api = UsdPhysics.MassAPI(body)
    authored = mass_api.GetCenterOfMassAttr().HasAuthoredValue()
    com = np.array(mass_api.GetCenterOfMassAttr().Get(), float) if authored else sum(v * t for v, t, _ in parts) / volume
    second = sum(s + v * np.outer(t - com, t - com) for v, t, s in parts)
    inertia = mass_api.GetMassAttr().Get() / volume * (np.trace(second) * np.eye(3) - second)
    values, axes = np.linalg.eigh(inertia)
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    x, y, z, w = Rotation.from_matrix(axes).as_quat()
    return com, values, Gf.Quatf(float(w), float(x), float(y), float(z))


def _material(prim):
    return UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")[0]


def _origin(prim):
    return np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation())


def _collide(prim, material):
    # a referenced prop may carry its own collision API on the drawn mesh, disabled by realism.library.make_static
    UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr().Set(True)
    api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    api.CreateContactOffsetAttr(0.002)
    api.CreateRestOffsetAttr(0.0)
    if material:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")


def apply(stage):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy])
    originals = [p for p in stage.Traverse() if _enabled(p) and str(p.GetPath()).startswith("/World/Parts/")]
    stand_ins = [p for p in stage.Traverse() if _enabled(p) and not _visible(p) and p.GetCustomDataByKey(REPLACED)]
    for prim in stand_ins:   # first, so no print counts as lying on a face that stops colliding
        UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)
    # Build the solid collision layer first.  A flat print may only be exempted
    # after its actual backing primitive has an enabled collider.  This also
    # keeps a newly dressed solid from being mistaken for an unsupported print.
    candidates = [prim for prim in stage.Traverse()
                  if prim.IsA(UsdGeom.Gprim) and not str(prim.GetPath()).startswith(SKIP)
                  and _visible(prim) and not _enabled(prim) and not twin_covered(stage, prim)]
    solids = [prim for prim in candidates if not _flat_mesh(prim, cache)]
    jointed = {stage.GetPrimAtPath(path) for joint in stage.Traverse() if joint.IsA(UsdPhysics.Joint)
               for rel in (UsdPhysics.Joint(joint).GetBody0Rel(), UsdPhysics.Joint(joint).GetBody1Rel())
               for path in rel.GetTargets() if str(path).startswith("/World/Parts/")}
    changed = {body_of(p) for p in solids + stand_ins} & jointed
    for body in changed:   # mass properties from the original primitives
        com, inertia, axes = mass_properties(body, [p for p in originals if body_of(p) == body])
        mass = UsdPhysics.MassAPI(body)
        mass.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, com)))
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, inertia)))
        mass.CreatePrincipalAxesAttr(axes)
    centres = {p: _origin(p) for p in originals}

    def add_collision(prim):
        body = body_of(prim)
        here = np.array(cache.ComputeWorldBound(prim).ComputeAlignedRange().GetMidpoint())
        nearby = [p for p in originals if body_of(p) == body] if body else (
            originals if str(prim.GetPath()).startswith(PROPS) else [])
        source = min(nearby, key=lambda p: np.linalg.norm(centres[p] - here)) if nearby else None
        _collide(prim, _material(source) if source else None)
        if not prim.IsA(UsdGeom.Mesh):
            return
        mesh = UsdGeom.Mesh(prim)
        points, _ = triangles(mesh)
        degenerate = len(points) < 4 or np.linalg.matrix_rank(points - points[0]) < 3
        if degenerate:
            # Zero-thickness and other open sheets do not have a valid convex
            # hull.  PhysX consumes their authored triangle surface directly.
            # Solids, static ones included, collide as volumes: a hand pushed
            # through a triangle surface meets no resistance inside it.
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")
        elif concave(UsdGeom.Mesh(prim)):
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexDecomposition")
            api = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(prim)
            api.CreateMaxConvexHullsAttr(64)
            api.CreateHullVertexLimitAttr(64)
            api.CreateVoxelResolutionAttr(500000)
            api.CreateErrorPercentageAttr(1.0)
            api.CreateShrinkWrapAttr(True)
        else:
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
            PhysxSchema.PhysxConvexHullCollisionAPI.Apply(prim).CreateHullVertexLimitAttr(255)

    for prim in solids:
        add_collision(prim)

    # Recompute after solid meshes are enabled.  Only prints that are not within
    # 2 mm of those actual collider bounds receive their own triangle collider.
    enabled_solids = [(body_of(prim), *_box(prim, cache))
                      for prim in stage.Traverse() if prim.IsA(UsdGeom.Gprim) and _enabled(prim)]
    prints = [prim for prim in candidates if _flat_mesh(prim, cache)
              and not printed(prim, cache, enabled_solids)]
    for prim in prints:
        add_collision(prim)

    targets = solids + prints
    mechanisms = UsdPhysics.CollisionGroup.Define(stage, GROUPS + "/Mechanisms")
    decor = UsdPhysics.CollisionGroup.Define(stage, GROUPS + "/Decor")
    decor.GetCollidersCollectionAPI().CreateIncludesRel().AddTarget(PROPS)
    for body in jointed:
        mechanisms.GetCollidersCollectionAPI().CreateIncludesRel().AddTarget(body.GetPath())
    mechanisms.CreateFilteredGroupsRel().AddTarget(decor.GetPath())
    return {"colliders": len(targets), "solid_colliders": len(solids), "print_colliders": len(prints),
            "stand_ins": len(stand_ins), "bodies": len(changed)}
