"""Geometry and ray tests for the physical laser-mirror mechanism.

The source and target are part of each mirror's own optical assembly.  A hit is
computed from the current rigid-body pose, then checked against the target's
finite face and the scene's collision geometry.  The target size supplies the
physical tolerance; no angle threshold is used.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


MIRROR_WIDTH = 0.34
MIRROR_HEIGHT = 0.28
# The source ray travels through the mirror centre.  Put the grasp below the
# optical aperture so its collider cannot become a hidden ray stop.
HANDLE_OFFSET = (0.0, -0.06, -0.20)
SOURCE_OFFSET_Y = -0.42
TARGET_OFFSET_X = 0.22
TARGET_WIDTH = 0.28
TARGET_HEIGHT = 0.18
TARGET_DEPTH = 0.04
MIRROR_THICKNESS = 0.018
SOURCE_HALF_SIZE = 0.04
RAY_CLEARANCE = 0.002


@dataclass(frozen=True)
class Spec:
    pivot: tuple
    source: tuple
    target: tuple
    target_plane_y: float
    target_width: float
    target_height: float
    final_angle_deg: float
    handle_offset: tuple


def _unit(vector):
    return vector / np.linalg.norm(vector)


def layout(position):
    """Return one independent source/target layout for a mirror at ``position``."""
    x, y, z = position
    pivot = np.array((x, y, z), dtype=float)
    source = np.array((x, y + SOURCE_OFFSET_Y, z), dtype=float)
    target = np.array((x + TARGET_OFFSET_X, y + SOURCE_OFFSET_Y, z), dtype=float)
    # The reflected beam strikes the target's +Y face, facing the mirror.
    target_plane_y = float(target[1] + TARGET_DEPTH / 2)
    incoming = _unit(pivot - source)
    outgoing = _unit(np.array((target[0], target_plane_y, target[2])) - pivot)
    normal = _unit(incoming - outgoing)
    final_angle = math.degrees(math.atan2(-normal[0], normal[1]))
    return Spec(tuple(pivot), tuple(source), tuple(target), target_plane_y, TARGET_WIDTH, TARGET_HEIGHT,
                final_angle, HANDLE_OFFSET)


def _blocked(origin, direction, length, raycast):
    return length > 0.0 and raycast(tuple(origin), tuple(direction), float(length))


def hit(spec, position, quaternion_wxyz, raycast):
    """Return ``(True, point)`` only when the current mirror sends its source ray to the target.

    ``raycast`` is the PhysX scene query callback.  The short clearances leave
    the mirror and target faces out of their own occlusion tests.
    """
    mirror = np.asarray(position, dtype=float)
    rotation = Rotation.from_quat(np.asarray(quaternion_wxyz)[[1, 2, 3, 0]])
    normal = rotation.apply((0.0, 1.0, 0.0))
    source = np.asarray(spec.source, dtype=float)
    incoming = _unit(np.asarray(spec.pivot) - source)
    incidence = float(np.dot(incoming, normal))
    if incidence <= 0.0:
        return False, None
    source_face = source + SOURCE_HALF_SIZE * incoming
    incoming_length = (float(np.dot(mirror - source_face, normal)) - MIRROR_THICKNESS / 2) / incidence
    if incoming_length <= RAY_CLEARANCE:
        return False, None
    surface = source_face + incoming_length * incoming
    local = rotation.inv().apply(surface - mirror)
    if abs(local[0]) > MIRROR_WIDTH / 2 or abs(local[2]) > MIRROR_HEIGHT / 2:
        return False, None
    outgoing = incoming - 2.0 * incidence * normal
    if outgoing[1] >= 0.0:
        return False, None
    distance_to_plane = (spec.target_plane_y - surface[1]) / outgoing[1]
    if distance_to_plane <= RAY_CLEARANCE:
        return False, None
    point = surface + distance_to_plane * outgoing
    target = np.asarray(spec.target, dtype=float)
    if abs(point[0] - target[0]) > spec.target_width / 2 or abs(point[2] - target[2]) > spec.target_height / 2:
        return False, None
    if _blocked(source_face + RAY_CLEARANCE * incoming, incoming, incoming_length - 2 * RAY_CLEARANCE, raycast):
        return False, None
    if _blocked(surface + RAY_CLEARANCE * outgoing, outgoing, distance_to_plane - 2 * RAY_CLEARANCE, raycast):
        return False, None
    return True, tuple(point)
