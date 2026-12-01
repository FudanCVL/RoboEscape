"""Set dressing: the services a real plant room has and furnishings.

Walls come from the scene's room layout. Wall props and decor hang in rectangles no existing prim projects onto
(signs and parts are prims; decor also keeps out of the full-height column above and below a part), so they never
collide. What decorates each room is the level's staging (scripts.stage_levels): CATALOGUE pieces hung on a named
wall near a given position, low pieces in the side-wall bays between the travel and wall rows (the floor-part row in
the middle of the room stays clear of decor), furniture in the entrance band (clear of the doorway lane, the table
and the robot's table station) and desk things at the table's free end; a piece that does not fit where it is staged
raises LayoutError. The services (extinguisher, panel, alarm, outlets) and a conduit high on one side wall go wherever
they fit. Every prop is a static reference; collision.py makes its meshes collide as drawn.
"""

from dataclasses import dataclass, field
import math
import random
import re

from pxr import Gf, Usd, UsdGeom, UsdShade

from roboescape.scenes.procedural import (DOOR_W, DOOR_X, HEIGHT, ROOM_X, ROOM_Y, TABLE_Y, TABLE_Z, TRAVEL_ROW,
                                          LayoutError)

from . import library
from .materials import author_look, connect_mdl, mdl_shader

ROOT = "/World/Realism/Dressing"
WAREHOUSE = "assets_mirror/Isaac/5.1/NVIDIA/Assets/DigitalTwin/Assets/Warehouse/"
OFFICE = "assets_mirror/Isaac/5.1/Isaac/Environments/Office/Props/SM_"
NV = "assets_hf/nvidia/"
# (name, asset, mount height, model axis facing the room, clear margin, copies per room)
WALL_PROPS = [
    ("FireExtinguisher", WAREHOUSE + "Safety/Fire_Protection/ABCFireExtinguisher_A/ABCFireExtinguisher_A01_01.usd", 0.75, "-y", 0.25, 1),
    ("ElectricPanel", NV + "warehouse_EF_electricPanel_a01/simready_usd/sm_warehouse_EF_electricPanel_a01_01.usda", 1.35, "+x", 0.35, 1),
    ("FireAlarmSwitch", NV + "warehouse_fireAlarm_wallSwitch_a01/simready_usd/sm_warehouse_fireAlarm_wallSwitch_a01_01.usda", 1.25, "+x", 0.3, 1),
    ("FireAlarmLight", NV + "warehouse_fireAlarmLight_a01/simready_usd/sm_warehouse_fireAlarmLight_a01_01.usda", 2.05, "+x", 0.2, 1),
    ("Outlet", NV + "equipment_powerOutlet_wallMount_b01/simready_usd/sm_equipment_powerOutlet_wallMount_b01_01.usd", 0.32, "+x", 0.4, 2),
]
LOCKER = ((NV + "facilityFurniture_lockerUnit_multiDoor_a01/simready_usd/sm_facilityFurniture_lockerUnit_multiDoor_a01_01.usd",), "+x")
BIN = ((WAREHOUSE + "Facilities/Trash_Cans/FireResistTrashCan_A/FireResistTrashCan_A01_01.usd",), "-y")
CUBE_L = WAREHOUSE + "Shipping/Cardboard_Boxes/Cube_A/CubeBox_A06_42cm_PR_NVD_01.usd"
CUBE_M = WAREHOUSE + "Shipping/Cardboard_Boxes/Cube_A/CubeBox_A05_32cm_PR_NVD_01.usd"
DRUM = WAREHOUSE + "Storage/Drums/Plastic_A/PlasticDrum_A01_PR_V_NVD_01.usd"
PAIL = WAREHOUSE + "Storage/Pails/LiquidScrewTop_A/LiquidScrewTopPail_A01_PR_NVD_01.usd"
SMALL_PAIL = WAREHOUSE + "Storage/Pails/ClosedHead_A/ClosedHeadPail_A01_PR_V_NVD_01.usd"
TOTE = WAREHOUSE + "Storage/Bins/Bin_B/Bin_B04_20x35x14cm_PR_V_NVD_01.usd"
# What a staging may name. wall: (asset, bottom height), hung facing the room; floor (side bays) and furniture (the entrance band): (stack of assets bottom to top, model axis
# facing the room); table: desk things.
CATALOGUE = {
    "wall": {"clock": (OFFICE + "Clock_A.usd", 1.75), "station_clock": (OFFICE + "Clock_B.usd", 1.75),
             "calendar": (OFFICE + "Calendar.usd", 1.3), "landscape_picture": (OFFICE + "Picture_01.usd", 1.3),
             "abstract_picture": (OFFICE + "Picture_03.usd", 1.3), "framed_print": (OFFICE + "Picture_05.usd", 1.3),
             "photo_collage": (OFFICE + "PictureCollage_A.usd", 1.45), "small_photo_collage": (OFFICE + "PictureCollage_C.usd", 1.4),
             "whiteboard": (OFFICE + "MarkerBoard.usd", 0.95), "fire_escape_plan": (OFFICE + "FireEscapePlan.usd", 1.35),
             "notice_board": (OFFICE + "Board.usd", 1.05), "extinguisher_sign": (OFFICE + "SignExtinguisher.usd", 1.5)},
    "floor": {"waste_bin": ((OFFICE + "TrashCan_01.usd",), "-y"), "storage_box": ((OFFICE + "BoxBig.usd",), "-y"),
              "open_box": ((OFFICE + "BoxBigOpen.usd",), "-y"), "storage_boxes": ((OFFICE + "BoxBig.usd", OFFICE + "BoxBigOpen.usd"), "-y"),
              "carton": ((CUBE_L,), "-y"), "carton_pair": ((CUBE_L, CUBE_M), "-y"), "plastic_drum": ((DRUM,), "-y"),
              "screw_top_pail": ((PAIL,), "-y"), "pail_pair": ((SMALL_PAIL, SMALL_PAIL), "-y"), "drum_and_pail": ((DRUM, SMALL_PAIL), "-y")},
    "furniture": {"locker": LOCKER, "file_cabinet": ((OFFICE + "FileCabinet_01.usd",), "-y"),
                  "low_file_cabinet": ((OFFICE + "FileCabinet_02.usd",), "-y"), "printer": ((OFFICE + "Printer.usd",), "-y"),
                  "office_chair": ((OFFICE + "ChairOffice.usd",), "-y"), "chair": ((OFFICE + "Chair.usd",), "-y"),
                  "potted_plant": ((OFFICE + "Plant03.usd",), "-y"), "water_cooler": ((OFFICE + "WaterCooler.usd",), "-y"),
                  "shelf_rack": ((OFFICE + "Rack1m.usd",), "-y"),
                  "fiber_drum": ((WAREHOUSE + "Storage/Drums/Fiber_A/FiberDrum_A01_PR_NVD_01.usd",), "-y"),
                  "flat_box_and_carton": ((WAREHOUSE + "Shipping/Cardboard_Boxes/Flat_A/FlatBox_A15_51x63x33cm_PR_NVD_01.usd", CUBE_M), "-y"),
                  "fire_safe_bin": BIN, "carton_tower": ((CUBE_L, CUBE_L, CUBE_M), "-y")},
    "table": {"books": OFFICE + "BooksSet_01.usd", "book_row": OFFICE + "BooksSet_05.usd", "coffee_cup": OFFICE + "Cup_full.usd",
              "paper_stack": OFFICE + "PaperStack_A.usd", "document": OFFICE + "Document.usd", "laptop": OFFICE + "Laptop.usd",
              "desk_phone": OFFICE + "Phone.usd", "pencil_cup": OFFICE + "PencilCup.usd", "binders": OFFICE + "RingBinderStackA.usd",
              "photo_frame": OFFICE + "Frame05.usd", "vase": OFFICE + "Vase.usd", "desk_lamp": OFFICE + "Lamp02.usd",
              "parts_tote": TOTE, "small_carton": CUBE_M,
              "plastic_pail": WAREHOUSE + "Storage/Pails/Plastic_A/PlasticPail_A01_PR_V_NVD_01.usd"},
}
SIDE_BAY = (2.15, 2.75, 0.4)   # room-relative y span and depth of the side-wall floor strip between the travel and wall rows
SIDE_DEPTH = 0.75      # how far a piece backed onto a side wall in the entrance band may stand out
TABLE_STEP = 0.15      # portables stand this far apart from the table's inner end (scenes.procedural)
# (name, asset, room-relative (x, y) spots); the LED panels run along the room's centre line
CEILING_PROPS = [
    ("SmokeDetector", WAREHOUSE + "Safety/Fire_Protection/SmokeDetector_A/SmokeDetector_A01_01.usd", [(0.5, 0.25)]),
    ("Sprinkler", WAREHOUSE + "Safety/Fire_Protection/FireSprinkler_A/FireSprinkler_A01_01.usd",
     [(0.2, 0.25), (0.8, 0.25), (0.2, 0.75), (0.8, 0.75)]),
    ("Speaker", WAREHOUSE + "Safety/Fire_Protection/CeilingSpeaker_A/CeilingSpeaker_A01_01.usd", [(0.5, 0.75)]),
]
# The detector's LED shader names an MDL missing upstream (FRP_FiberGlass_White_Glossy_A, 404 on the NVIDIA content
# server): point it at the mirrored red plastic instead.
LED_SHADER = "Looks/opaque__emissive__red_smokedetector_a/Shader"
LED_MDL = "assets_mirror/Isaac/5.1/NVIDIA/Assets/DigitalTwin/Materials/Base/Plastics/Plastic_Red_A.mdl"
CONDUIT_Z = HEIGHT - 0.1
ENTRANCE_BAND = TRAVEL_ROW - 0.55   # floor props stay this close to the entrance wall
LANE_HALF = DOOR_W                  # and this far from the doorway centre line
FRONTS = {"+x": (1, 0), "-x": (-1, 0), "+y": (0, 1), "-y": (0, -1)}


@dataclass
class Wall:
    room: str
    axis: int          # 0: wall plane is x = const (runs along y); 1: y = const (runs along x)
    offset: float      # plane coordinate
    inward: float      # +1 / -1: direction of the room interior along the normal axis
    u0: float
    u1: float
    corners: list = field(default_factory=list)

    def point(self, u, z, depth=0.0):
        n = self.offset + self.inward * depth
        return Gf.Vec3d(n, u, z) if self.axis == 0 else Gf.Vec3d(u, n, z)

    def normal(self):
        return (self.inward, 0.0) if self.axis == 0 else (0.0, self.inward)


def room_walls(scene, room):
    """Side walls, the entrance wall and the far wall, split at their doorways."""
    x0, y0 = scene.rooms[room]
    walls = []
    for axis, offset, inward, u0, u1 in ((0, x0, 1.0, y0, y0 + ROOM_Y), (0, x0 + ROOM_X, -1.0, y0, y0 + ROOM_Y),
                                         (1, y0, 1.0, x0, x0 + ROOM_X), (1, y0 + ROOM_Y, -1.0, x0, x0 + ROOM_X)):
        gaps = sorted((a, b) for ax, plane, a, b in scene.doorways[room] if ax == axis and abs(plane - offset) < 1e-6)
        ends = [u0, *[u for gap in gaps for u in gap], u1]
        walls += [Wall(room, axis, offset, inward, a, b, [u for u in (a, b) if u in (u0, u1)])
                  for a, b in zip(ends[::2], ends[1::2])]
    return walls


def _bound_name(prim):
    material = UsdShade.MaterialBindingAPI(prim).GetDirectBinding().GetMaterial()
    return material.GetPrim().GetName() if material else ""


def obstacles(stage):
    """World AABBs of every prim props must not overlap (walls, floor and ceilings excluded)."""
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    boxes = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Gprim) or str(prim.GetPath()).startswith(("/World/Realism/", "/World/Robot/")):
            continue
        if re.fullmatch(r"wall|floor", _bound_name(prim)):
            continue
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if not box.IsEmpty():
            boxes.append((box.GetMin(), box.GetMax()))
    return boxes


def wall_free(wall, u0, u1, z0, z1, boxes, depth):
    n0, n1 = sorted((wall.offset, wall.offset + wall.inward * depth))
    other = 1 - wall.axis
    return all(hi[wall.axis] < n0 or lo[wall.axis] > n1 or hi[other] < u0 or lo[other] > u1 or hi[2] < z0 or lo[2] > z1
               for lo, hi in boxes)


def _box(wall, u0, u1, z0, z1, depth):
    lo, hi = wall.point(u0, z0, 0.0), wall.point(u1, z1, depth)
    return Gf.Vec3d(*map(min, lo, hi)), Gf.Vec3d(*map(max, lo, hi))


def _floor_clear(zone, boxes):
    (x0, y0, _), (x1, y1, _) = zone
    return all(hi[0] < x0 or lo[0] > x1 or hi[1] < y0 or lo[1] > y1 for lo, hi in boxes)


def footprint(asset, front):
    """(width along the wall, depth from the wall, height) once the asset faces the room."""
    size = library.asset_bounds(asset)[0]
    return (size[1], size[0], size[2]) if FRONTS[front][0] else (size[0], size[1], size[2])


def stack_footprint(stack, front):
    sizes = [footprint(asset, front) for asset in stack]
    return max(s[0] for s in sizes), max(s[1] for s in sizes), sum(s[2] for s in sizes)


def place(stage, path, asset, front, wall, u, z, standoff):
    """Reference `asset` with its `front` facing into the room, back on the wall, bottom at z."""
    size, center, low, unit = library.asset_bounds(asset)
    depth = footprint(asset, front)[1]
    yaw = math.degrees(math.atan2(*reversed(wall.normal())) - math.atan2(*reversed(FRONTS[front])))
    library.reference(stage, path, asset, wall.point(u, z, standoff + depth / 2), yaw,
                      (center[0] / unit, center[1] / unit, low[2] / unit))


def place_stack(stage, path, stack, front, wall, u, standoff):
    """Assets stood on one another (bottom first), centred on one vertical axis, backs towards the wall."""
    depth, z = stack_footprint(stack, front)[1], 0.0
    for k, asset in enumerate(stack):
        own = footprint(asset, front)[1]
        place(stage, f"{path}/Piece{k}", asset, front, wall, u, z, standoff + (depth - own) / 2)
        z += footprint(asset, front)[2]


def _grid(lo, hi, step=0.05):
    return [lo + step * i for i in range(int((hi - lo) / step) + 1)] if hi >= lo else []


def _spots(rng, lo, hi, step=0.05):
    spots = _grid(lo, hi, step)
    rng.shuffle(spots)
    return spots


def wall_name(wall):
    return ("west" if wall.inward > 0 else "east") if wall.axis == 0 else ("entrance" if wall.inward > 0 else "far")


def _target(scene, room, wall, at):
    """The point a fraction ``at`` along the named wall, from its west or entrance end."""
    x0, y0 = scene.rooms[room]
    return y0 + at * ROOM_Y if wall in ("east", "west") else x0 + at * ROOM_X


def _nearest(scene, room, wall, at, spots):
    """Spots (wall, u) ordered by distance from the staged point."""
    target = _target(scene, room, wall, at)
    return sorted(spots, key=lambda spot: abs(spot[1] - target))


def _free_text(scene, room, wall, fits):
    """Where along the named wall (as at fractions) a piece would fit, for the staging model to retry with."""
    x0, y0 = scene.rooms[room]
    start, length = (y0, ROOM_Y) if wall in ("east", "west") else (x0, ROOM_X)
    ats = sorted(round((u - start) / length, 2) for _, u in fits)
    if not ats:
        return f"nothing fits on the {wall} wall"
    runs, first = [], ats[0]
    for a, b in zip(ats, ats[1:] + [None]):
        if b is None or b - a > 0.03:
            runs.append(f"{first:.2f}-{a:.2f}")
            first = b
    return f"it fits on the {wall} wall at {', '.join(runs)}"


def wall_props(stage, room, walls, boxes, rng):
    """Services on the side and entrance walls, longest wall first."""
    walls = sorted((w for w in walls if not (w.axis == 1 and w.inward < 0)), key=lambda w: -(w.u1 - w.u0))
    for name, asset, z0, front, margin, count in WALL_PROPS:
        width, depth, height = footprint(asset, front)
        for copy in range(count):
            for wall in walls:
                u = next((u for u in _spots(rng, wall.u0 + margin + width / 2, wall.u1 - margin - width / 2)
                          if wall_free(wall, u - width / 2 - margin, u + width / 2 + margin,
                                       z0 - margin / 2, z0 + height + margin / 2, boxes, 0.6)), None)
                if u is not None:
                    place(stage, f"{ROOT}/{room}/{name}{copy}", asset, front, wall, u, z0, 0.002)
                    boxes.append(_box(wall, u - width / 2, u + width / 2, z0, z0 + height, depth + 0.05))
                    break


def wall_decor(stage, scene, room, walls, boxes, staged, errors):
    """Clocks, boards, pictures and plans on a named wall, nearest their staged position, clear of what is there (on
    the far wall, of the full-height column above and below each part the robot works)."""
    for k, piece in enumerate(staged):
        asset, z0 = CATALOGUE["wall"][piece["item"]]
        width, depth, height = footprint(asset, "+x")
        z = (0.0, HEIGHT) if piece["wall"] == "far" else (z0 - 0.15, z0 + height + 0.15)
        spots = [(w, u) for w in walls if wall_name(w) == piece["wall"] for u in _grid(w.u0 + 0.25 + width / 2, w.u1 - 0.25 - width / 2)]
        fits = [(wall, u) for wall, u in _nearest(scene, room, piece["wall"], piece["at"], spots)
                if wall_free(wall, u - width / 2 - 0.15, u + width / 2 + 0.15, *z, boxes, 0.6)]
        if not fits:
            errors.append(f"room {room}: wall_decor {piece['item']} ({width:.2f} m wide) finds no free stretch of the "
                          f"{piece['wall']} wall (doorways, parts, services and earlier pieces take it)")
            continue
        if abs(fits[0][1] - _target(scene, room, piece["wall"], piece["at"])) > 0.5:   # not near where it was staged
            errors.append(f"room {room}: wall_decor {piece['item']} at {piece['at']} on the {piece['wall']} wall is "
                          f"taken; {_free_text(scene, room, piece['wall'], fits)}")
            continue
        wall, u = fits[0]
        place(stage, f"{ROOT}/{room}/Decor{k}", asset, "+x", wall, u, z0, 0.001)
        boxes.append(_box(wall, u - width / 2, u + width / 2, z0, z0 + height, depth + 0.05))


def side_decor(stage, scene, room, walls, boxes, staged, errors):
    """A low piece backed onto a side wall between the travel row and the wall row, where the robot never drives."""
    _, y0 = scene.rooms[room]
    lo, hi, deep = SIDE_BAY
    for piece in staged:
        bay = [w for w in walls if wall_name(w) == piece["wall"] and w.u0 <= y0 + lo and w.u1 >= y0 + hi]
        if not bay:
            errors.append(f"room {room}: side_decor on the {piece['wall']} wall: a doorway crosses its bay")
            continue
        stack, front = CATALOGUE["floor"][piece["item"]]
        width, depth, height = stack_footprint(stack, front)
        if width > hi - lo or depth > deep:
            errors.append(f"room {room}: side_decor {piece['item']} ({width:.2f} x {depth:.2f} m) exceeds the "
                          f"{hi - lo:.2f} x {deep:.2f} m bay")
            continue
        u = y0 + (lo + hi) / 2
        zone = _box(bay[0], u - width / 2 - 0.05, u + width / 2 + 0.05, 0.0, height, depth + 0.05)
        if not _floor_clear(zone, boxes):
            errors.append(f"room {room}: side_decor {piece['item']} on the {piece['wall']} wall overlaps another piece")
            continue
        place_stack(stage, f"{ROOT}/{room}/Side{wall_name(bay[0]).title()}", stack, front, bay[0], u, 0.02)
        boxes.append(zone)


def entrance_decor(stage, scene, room, walls, boxes, staged, errors):
    """Furniture in the entrance band, backed onto the entrance wall (clear of the doorway lane, the table and the
    robot's table station) or onto a side wall, nearest its staged position."""
    x0, y0 = scene.rooms[room]
    lane, table = x0 + DOOR_X, x0 + scene.tables[room]

    def fits(name, width, depth, height):
        named = [w for w in walls if wall_name(w) == name]
        if name == "entrance":
            spots = [(w, u) for w in named for u in _grid(w.u0 + 0.05 + width / 2, w.u1 - 0.05 - width / 2)
                     if depth + 0.02 <= ENTRANCE_BAND and abs(u - lane) >= LANE_HALF + width / 2
                     and abs(u - table) >= 0.6 + 0.35 + width / 2]
        else:
            spots = [(w, u) for w in named if w.u0 == y0 for u in _grid(y0 + 0.05 + width / 2, y0 + ENTRANCE_BAND - width / 2)
                     if depth <= SIDE_DEPTH]
        return [(w, u) for w, u in spots
                if _floor_clear(_box(w, u - width / 2 - 0.05, u + width / 2 + 0.05, 0.0, height, depth + 0.05), boxes)]

    for k, piece in enumerate(staged):
        stack, front = CATALOGUE["furniture"][piece["item"]]
        size = stack_footprint(stack, front)
        found = _nearest(scene, room, piece["wall"], piece["at"], fits(piece["wall"], *size))
        if not found:
            errors.append(f"room {room}: entrance_decor {piece['item']} ({size[0]:.2f} m wide, {size[1]:.2f} m deep) "
                          f"finds no free spot on the {piece['wall']} wall in the entrance band (clear of the doorway "
                          f"lane, the table, its robot station and earlier pieces); "
                          + "; ".join(_free_text(scene, room, name, fits(name, *size)) for name in ("entrance", "east", "west")))
            continue
        wall, u = found[0]
        place_stack(stage, f"{ROOT}/{room}/Entrance{k}", stack, front, wall, u, 0.02)
        boxes.append(_box(wall, u - size[0] / 2, u + size[0] / 2, 0.0, size[2], size[1] + 0.02))


def table_decor(stage, scene, room, staged, errors, rng):
    """Desk things in a row from the table's outer end, short of the portables laid out from its inner end."""
    x0, y0 = scene.rooms[room]
    centre = scene.tables[room]
    inward = 1.0 if centre < ROOM_X / 2 else -1.0
    used = scene.on_table[room]
    limit = 0.6 if used == 0 else 0.45 - TABLE_STEP * (used - 1) - 0.12   # table-local, towards the room's middle
    s = -0.6 + 0.03
    for k, item in enumerate(staged):
        asset = CATALOGUE["table"][item]
        size, center, low, unit = library.asset_bounds(asset)
        # long side along the table, either way round, a little askew
        yaw = (0.0 if size[0] >= size[1] else 90.0) + rng.choice((0.0, 180.0)) + rng.uniform(-8, 8)
        along = abs(size[0] * math.cos(math.radians(yaw))) + abs(size[1] * math.sin(math.radians(yaw)))
        across = abs(size[0] * math.sin(math.radians(yaw))) + abs(size[1] * math.cos(math.radians(yaw)))
        if across > 0.36 or s + along > limit:
            errors.append(f"room {room}: table_decor {item} ({along:.2f} m along the table) does not fit: the table's "
                          f"free end is {limit + 0.57:.2f} m long, {s + 0.57:.2f} m taken by the pieces before it")
            continue
        x = x0 + centre + inward * (s + along / 2)
        library.reference(stage, f"{ROOT}/{room}/Table{k}", asset, (x, y0 + TABLE_Y - 0.02, TABLE_Z + 0.0005), yaw,
                          (center[0] / unit, center[1] / unit, low[2] / unit))
        s += along + 0.04


def conduit(stage, room, wall, boxes, steel):
    """A horizontal conduit with clamps along the longest free stretch high on a side wall."""
    radius, best, u = 0.014, None, wall.u0 + 0.15
    while u < wall.u1 - 0.15:
        end = u
        while end + 0.05 < wall.u1 - 0.15 and wall_free(wall, u, end + 0.05, CONDUIT_Z - 0.1, CONDUIT_Z + 0.06, boxes, 0.3):
            end += 0.05
        if best is None or end - u > best[1] - best[0]:
            best = (u, end)
        u = end + 0.1
    if best[1] - best[0] < 1.0:
        return
    u0, u1 = best
    pipe = UsdGeom.Cylinder.Define(stage, f"{ROOT}/{room}/Conduit/Pipe")
    pipe.CreateRadiusAttr(radius)
    pipe.CreateHeightAttr(u1 - u0)
    pipe.CreateAxisAttr("Y" if wall.axis == 0 else "X")
    UsdGeom.Xformable(pipe).AddTranslateOp().Set(wall.point((u0 + u1) / 2, CONDUIT_Z, 0.035))
    UsdShade.MaterialBindingAPI.Apply(pipe.GetPrim()).Bind(steel)
    count = max(2, int((u1 - u0) / 0.8) + 1)
    for k in range(count):
        clamp = UsdGeom.Cube.Define(stage, f"{ROOT}/{room}/Conduit/Clamp{k}")
        clamp.CreateSizeAttr(1.0)
        xf = UsdGeom.Xformable(clamp)
        xf.AddTranslateOp().Set(wall.point(u0 + (u1 - u0) * k / (count - 1), CONDUIT_Z, 0.025))
        xf.AddScaleOp().Set(Gf.Vec3f(*((0.05, 0.03, 0.045) if wall.axis == 0 else (0.03, 0.05, 0.045))))
        UsdShade.MaterialBindingAPI.Apply(clamp.GetPrim()).Bind(steel)


def ceiling_props(stage, room, x0, y0):
    for name, asset, spots in CEILING_PROPS:
        size, center, low, unit = library.asset_bounds(asset)
        for k, (fx, fy) in enumerate(spots):
            library.reference(stage, f"{ROOT}/{room}/{name}{k}", asset, (x0 + fx * ROOM_X, y0 + fy * ROOM_Y, HEIGHT - 0.001),
                              0.0, (center[0] / unit, center[1] / unit, (low[2] + size[2]) / unit))
            if name == "SmokeDetector":
                led = UsdShade.Shader(stage.GetPrimAtPath(f"{ROOT}/{room}/{name}{k}/{LED_SHADER}"))
                led.SetSourceAsset(library.asset_path(LED_MDL), "mdl")
                led.SetSourceAssetSubIdentifier("Plastic_Red_A", "mdl")


def apply(stage, scene, level):
    boxes = obstacles(stage)
    steel = UsdShade.Material.Define(stage, f"{ROOT}/Looks/ConduitSteel")
    shader = mdl_shader(stage, f"{ROOT}/Looks/ConduitSteel/RealismMDL")
    author_look(shader, {"texture": "brushed_steel", "detail_contrast": 0.3, "scale_m": 0.3, "normal": 0.4,
                         "metallic": 0.9, "roughness": 0.35},
                {"color": (0.62, 0.63, 0.64), "roughness": 0.4, "metallic": 0.0, "texture": None, "texture_scale": None},
                object_space=False)
    connect_mdl(steel, shader)
    errors = []   # every staged piece that does not fit, so the staging model can fix them all at once
    # a room whose clue is a stopped clock (clock_reveal) hangs no other clock: it would show another time
    timed = {f[2] for f in level.initial if f[0] == "at" and scene.kinds.get(f[1]) == "clock"}
    for room, (x0, y0) in scene.rooms.items():
        rng = random.Random(f"{level.id}:{room}:dressing")
        staged = level.staging[room]
        walls = room_walls(scene, room)
        ceiling_props(stage, room, x0, y0)
        conduit(stage, room, walls[0], boxes, steel)
        wall_props(stage, room, walls, boxes, rng)
        side_decor(stage, scene, room, walls, boxes, staged["side_decor"], errors)
        entrance_decor(stage, scene, room, walls, boxes, staged["entrance_decor"], errors)
        table_decor(stage, scene, room, staged["table_decor"], errors, rng)
        if room in timed:
            errors += [f"room {room}: wall_decor {piece['item']}: this room's clue is a stopped clock, so it hangs no "
                       "other clock" for piece in staged["wall_decor"] if "clock" in piece["item"]]
        wall_decor(stage, scene, room, walls, boxes, staged["wall_decor"], errors)
    if errors:
        raise LayoutError("\n".join(errors))
