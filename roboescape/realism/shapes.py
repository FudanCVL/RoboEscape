"""Small mesh kit for visual props: lathes, tori, slabs, rounded boxes and printed quads.

Every builder returns a Shape in its own frame (lathes and tori run along +Z; quads and discs face -Y),
moved into place with `Shape.at`. Points are authored directly in the parent prim's frame, so a shape
under a rigid body moves with it.
"""

import math
from dataclasses import dataclass

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

from .geometry import rounded_box


@dataclass
class Shape:
    points: np.ndarray
    normals: np.ndarray
    counts: list
    indices: list
    uvs: np.ndarray | None = None

    def at(self, position=(0, 0, 0), rotation=None):
        r = np.eye(3) if rotation is None else rotation
        return Shape(self.points @ r.T + np.asarray(position, float), self.normals @ r.T, self.counts, self.indices, self.uvs)


def rot(axis, degrees):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


TO_ROOM = rot("x", 90)      # +Z -> -Y: a lathe or torus axis pointing into the room from a +Y wall
ALONG_X = rot("y", 90)      # +Z -> +X


def lathe(profile, segments=48, phase=0.0):
    """Surface of revolution about Z of a (radius, z) polyline; a repeated point makes a crease. UV: (angle, arc length)."""
    profile = [tuple(map(float, p)) for p in profile]
    n = len(profile)
    seg_normals = []
    for (r0, z0), (r1, z1) in zip(profile, profile[1:]):
        d = math.hypot(r1 - r0, z1 - z0)
        seg_normals.append(None if d < 1e-9 else ((z1 - z0) / d, -(r1 - r0) / d))
    normals2 = []
    for i in range(n):
        before = seg_normals[i - 1] if i > 0 else None
        after = seg_normals[i] if i < n - 1 else None
        if i < n - 1 and after is None:        # first copy of a crease point
            around = [before]
        elif i > 0 and before is None:         # second copy
            around = [after]
        else:
            around = [v for v in (before, after) if v is not None]
        nr, nz = np.sum(around, axis=0)
        length = math.hypot(nr, nz)
        normals2.append((nr / length, nz / length))
    arc = np.concatenate([[0.0], np.cumsum([math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(profile, profile[1:])])])
    points, normals, uvs = [], [], []
    for (r, z), (nr, nz), v in zip(profile, normals2, arc):
        for s in range(segments + 1):
            t = phase + 2 * math.pi * s / segments
            points.append((r * math.cos(t), r * math.sin(t), z))
            normals.append((nr * math.cos(t), nr * math.sin(t), nz))
            uvs.append((s / segments, v))
    indices = []
    row = segments + 1
    for i in range(n - 1):
        for s in range(segments):
            a, b = i * row + s, i * row + s + 1
            indices += [a, b, b + row, a + row]
    return Shape(np.array(points), np.array(normals), [4] * (len(indices) // 4), indices, np.array(uvs))


def cylinder(radius, z0, z1, bevel=0.001, segments=48):
    """Capped cylinder along Z from z0 to z1 with a small rounded rim."""
    b = min(bevel, radius / 3, (z1 - z0) / 3)
    if b <= 0:
        return lathe([(0, z0), (radius, z0), (radius, z0), (radius, z1), (radius, z1), (0, z1)], segments)
    rim = [(radius - b + b * math.sin(a), z0 + b - b * math.cos(a)) for a in np.linspace(0, math.pi / 2, 3)]
    top = [(radius - b + b * math.cos(a), z1 - b + b * math.sin(a)) for a in np.linspace(0, math.pi / 2, 3)]
    return lathe([(0, z0)] + rim + top + [(0, z1)], segments)


def torus(major, minor, segments=64, sides=16, sweep=360.0):
    """Ring in the XY plane about Z; `sweep` < 360 gives an arc starting on +X."""
    points, normals, indices = [], [], []
    closed = sweep >= 360.0
    count = segments if closed else segments + 1
    for i in range(count):
        t = math.radians(sweep) * i / segments
        for j in range(sides):
            p = 2 * math.pi * j / sides
            n = (math.cos(p) * math.cos(t), math.cos(p) * math.sin(t), math.sin(p))
            points.append(((major + minor * math.cos(p)) * math.cos(t), (major + minor * math.cos(p)) * math.sin(t),
                           minor * math.sin(p)))
            normals.append(n)
    for i in range(segments):
        i1 = (i + 1) % count
        for j in range(sides):
            j1 = (j + 1) % sides
            indices += [i * sides + j, i1 * sides + j, i1 * sides + j1, i * sides + j1]
    return Shape(np.array(points), np.array(normals), [4] * (len(indices) // 4), indices)


def box(size, radius=0.004, segments=3):
    """Rounded box centred at the origin."""
    half = np.asarray(size, float) / 2
    p, n, counts, indices = rounded_box(half, min(radius, 0.45 * half.min()), segments)
    return Shape(p, n, counts, indices)


def _faces(polys):
    """Flat-shaded mesh from polygons (lists of 3D points, counter-clockwise seen from outside)."""
    points, normals, counts, indices = [], [], [], []
    for poly in polys:
        poly = np.asarray(poly, float)
        normal = np.zeros(3)
        for a, b in zip(poly, np.roll(poly, -1, axis=0)):
            normal += ((a[1] - b[1]) * (a[2] + b[2]), (a[2] - b[2]) * (a[0] + b[0]), (a[0] - b[0]) * (a[1] + b[1]))
        normal /= np.linalg.norm(normal)
        counts.append(len(poly))
        indices += list(range(len(points), len(points) + len(poly)))
        points += list(poly)
        normals += [normal] * len(poly)
    return Shape(np.array(points), np.array(normals), counts, indices)


def slab(outer, inner, depth, closed=True):
    """Prism over the band between two matching 2D paths (XY) from z=-depth/2 to +depth/2, e.g. a gear with a bore
    (both closed) or a horseshoe (open; the ends are capped). `outer` must run counter-clockwise."""
    outer, inner = np.asarray(outer, float), np.asarray(inner, float)
    h = depth / 2
    lift = lambda p, z: (p[0], p[1], z)
    polys = []
    pairs = range(len(outer)) if closed else range(len(outer) - 1)
    for i in pairs:
        j = (i + 1) % len(outer)
        polys.append([lift(outer[i], h), lift(outer[j], h), lift(inner[j], h), lift(inner[i], h)])
        polys.append([lift(outer[j], -h), lift(outer[i], -h), lift(inner[i], -h), lift(inner[j], -h)])
        polys.append([lift(outer[i], -h), lift(outer[j], -h), lift(outer[j], h), lift(outer[i], h)])
        polys.append([lift(inner[j], -h), lift(inner[i], -h), lift(inner[i], h), lift(inner[j], h)])
    if not closed:
        polys.append([lift(inner[0], -h), lift(outer[0], -h), lift(outer[0], h), lift(inner[0], h)])
        polys.append([lift(outer[-1], -h), lift(inner[-1], -h), lift(inner[-1], h), lift(outer[-1], h)])
    return _faces(polys)


def circle(radius, count, phase=0.0):
    return [(radius * math.cos(phase + 2 * math.pi * k / count), radius * math.sin(phase + 2 * math.pi * k / count))
            for k in range(count)]


def gear(tip, root, teeth, depth, bore):
    """Spur gear about Z with a bore."""
    outer = []
    for k in range(teeth):
        a = 2 * math.pi * k / teeth
        step = 2 * math.pi / teeth
        for f, r in ((0.0, root), (0.18, root), (0.3, tip), (0.6, tip), (0.72, root)):
            outer.append((r * math.cos(a + f * step), r * math.sin(a + f * step)))
    return slab(outer, circle(bore, len(outer)), depth)


def quad(width, height):
    """Face toward -Y in the XZ plane, UV (0,0) at its lower left as seen from the front."""
    w, h = width / 2, height / 2
    points = np.array([(-w, 0, -h), (w, 0, -h), (w, 0, h), (-w, 0, h)])
    return Shape(points, np.array([(0, -1, 0)] * 4), [4], [0, 1, 2, 3], np.array([(0, 0), (1, 0), (1, 1), (0, 1)]))


def disc(radius, segments=64):
    """Disc facing -Y with planar UVs (centre at UV 0.5, 0.5)."""
    points = [(0, 0, 0)] + [(radius * math.cos(2 * math.pi * k / segments), 0, radius * math.sin(2 * math.pi * k / segments))
                            for k in range(segments)]
    uvs = [(0.5 + p[0] / (2 * radius), 0.5 + p[2] / (2 * radius)) for p in points]
    indices = []
    for k in range(segments):
        indices += [0, 1 + k, 1 + (k + 1) % segments]
    return Shape(np.array(points, float), np.array([(0, -1, 0)] * len(points)), [3] * segments, indices, np.array(uvs))


def author(stage, path, shape, material):
    """A render-only Mesh prim at `path` (no collider) bound to `material`."""
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(shape.points.astype(np.float32)))
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(shape.normals.astype(np.float32)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(list(map(int, shape.counts))))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(list(map(int, shape.indices))))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    lo, hi = shape.points.min(axis=0), shape.points.max(axis=0)
    mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))]))
    if shape.uvs is not None:
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
            Vt.Vec2fArray.FromNumpy(shape.uvs.astype(np.float32)))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh.GetPrim()
