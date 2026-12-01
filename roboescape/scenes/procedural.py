"""Lay out a symbolic level (roboescape.tasks) as a physical scene.

Rooms sit on the level's grid (layout: room -> column, row), each ROOM_X by ROOM_Y metres
and all facing +Y; connected neighbours share a doorway in their common wall (at DOOR_X in
a wall along X, on the travel row in a wall along Y). Inside a room, every part with an anchor stands along the far
(+Y) wall, one per slot: wall-mounted parts on the wall, floor parts on plinths or pedestals backed onto it; loose
portable objects lie on a table beside the entrance, by the east or the west wall. The level's staging
(scripts.stage_levels: a language model stages each room) says which side the table is on and which slot every part
takes; anchor_requests lists the parts that need one. Objects that start inside a container are seated near its front.
The room's middle, the strip in front of the table (TRAVEL_ROW) and the doorway lane (LANE_X) keep a driving robot
clear of every part; it reaches each part straight from the travel row. A door's keypad, lever
or fob reader is mounted in the room the door belongs to: beside the doorway when the door is
in that room's far wall, otherwise on a free far-wall anchor; a door bar lies across its doorway, and a door
that close_door shuts gets a closer button on a free far-wall anchor in each room it joins.
"""

import hashlib
import math
import random
from dataclasses import dataclass

import numpy as np
from pxr import PhysxSchema

from roboescape.mechanisms import parts, plug, weigh
from roboescape.mechanisms import unscrew
from roboescape.tasks import information
from roboescape.tasks.generate import KEYSETS
from roboescape.sim.primitives import box, material, sign

ROOM_X, ROOM_Y, WALL, HEIGHT = 4.4, 4.0, 0.1, 2.4
DOOR_X, DOOR_W = 2.2, 1.0
TABLE_X, TABLE_Y, TABLE_Z = 3.7, 0.45, 0.8   # entrance table beside (not in front of) the doorway, or mirrored
SLOTS = {"W1": 0.5, "W2": 1.1, "W3": 1.7, "W4": 2.7, "W5": 3.3, "W6": 3.9}   # along the far wall
FLOOR_SLOTS = ("W2", "W3", "W4", "W5")          # inset, so a floor part's side-offset station clears the side walls
MIDDLE_SLOTS = ("W3", "W4")                     # where a far-wall doorway and its controls would be
OPENING = {"cabinet", "drawer"}                 # floor openings reach into a neighbouring wall part's station
FLOOR_ROW, STAND_Z = ROOM_Y - 0.22, 0.6         # floor parts on 0.4 m deep, 0.6 m high plinths backed onto the far wall
WALL_Z = {"lever": 0.6, "latch_lever": 0.6, "flip": 0.8, "keypad": 0.85, "dial": 0.85, "bar": 0.85, "slider": 0.9, "reader": 1.1, "display": 1.1, "unscrew": 0.8,
          "uv_sheet": 1.1, "laser_mirror": 1.1, "viewpoint": 1.1, "clock": 1.1}   # others 1.0; heights keep every grasp in the arm's reach
LANE_X, TRAVEL_ROW, WALL_ROW = 2.15, 1.5, ROOM_Y - 0.62   # travel row clears an open door leaf (0.96 m)
WALL_MOUNTED = {"clock", "flip", "crank", "lever", "button", "keypad", "fixture", "dial", "display", "reader", "scale", "unscrew", "counter", "slider", "outlet",
                "viewpoint", "uv_sheet", "laser_mirror"}
# Fixture template per (atom, role) that uses it. Reveal fixtures print the content they uncover: a dial-like part
# behind a shutter, a screen lit when the atom fires (a "reader" adds the pad a held tool is presented to).
FIXTURES = {("flip_reveal", "plate"): "flip", ("crank_power", "crank"): "crank", ("ratchet_open", "handle"): "crank",
            ("dial_reveal", "dial"): "dial", ("gauge_reveal", "valve"): "dial", ("drum_reveal", "drum"): "dial",
            ("set_knob", "knob"): "dial", ("gear_power", "device"): "gearbox", ("plug_power", "outlet"): "outlet",
            ("board_unlock", "board"): "board",
            ("remote_switch", "switch"): "lever", ("shift_open", "lever"): "lever", ("count_reveal", "counter"): "counter",
            ("window_clue", "window"): "display", ("receipt_reveal", "board"): "display",
            ("terminal_reveal", "terminal"): "display", ("powered_window", "viewer"): "display",
            ("uv_reveal", "sheet"): "uv_sheet", ("apply_reveal", "surface"): "reader", ("scan_reveal", "scanner"): "reader",
            ("slide_reveal", "scope"): "reader", ("filter_reveal", "card"): "reader", ("overlay_reveal", "board"): "reader",
            ("stencil_reveal", "wall"): "reader", ("fiddle", "device"): "dial", ("pipe_power", "manifold"): "dial",
            ("periscope_reveal", "periscope"): "dial", ("laser_reveal", "mirror"): "laser_mirror", ("rack_count", "rack"): "dial",
            ("binder_reveal", "binder"): "flip", ("unscrew_reveal", "panel"): "unscrew", ("pour_reveal", "panel"): "reader",
            ("weigh_reveal", "scale"): "scale", ("shadow_reveal", "stage"): "reader", ("slider_power", "track"): "slider",
            ("balance_open", "beam"): "slider", ("parallax_reveal", "mark"): "viewpoint",
            ("clock_reveal", "clock"): "clock"}
# Containers opened by a mechanism, not by hand, are latched cabinets the granted ``open`` releases.
RELEASED = {("ratchet_open", "grate"), ("shift_open", "platform"), ("set_knob", "target"), ("powered_lift", "lift"),
            ("balance_open", "basket")}
# Per-instance controls mounted beside (or away from) the lockable they open: (template, role of the lockable).
CONTROLS = {"keypad_open": ("keypad", "target"), "lever_unlock": ("lever", "door"), "bookcase_door": ("lever", "door"),
            "winch_door": ("crank", "door"), "remove_bar": ("bar", "door"), "latch_lever": ("latch_lever", "door")}
COLORS = {"wood": (0.42, 0.27, 0.14), "metal": (0.16, 0.18, 0.2), "white": (0.85, 0.87, 0.88),
          "red": (0.8, 0.08, 0.04), "yellow": (0.95, 0.63, 0.05), "blue": (0.05, 0.2, 0.6),
          "rubber": (0.04, 0.05, 0.06), "wall": (0.46, 0.43, 0.37),
          "floor": (0.2, 0.21, 0.2), "green": (0.05, 0.65, 0.22),
          # lockable marks (roboescape.tasks.generate MARKS)
          "orange": (0.95, 0.4, 0.02), "purple": (0.45, 0.1, 0.6), "cyan": (0.05, 0.75, 0.85), "pink": (0.95, 0.45, 0.7),
          "lime": (0.6, 0.9, 0.1), "brown": (0.35, 0.18, 0.06), "navy": (0.02, 0.05, 0.3), "teal": (0.0, 0.45, 0.42)}
TOOL_COLORS = {"item": "white", "lamp": "purple", "tool": "orange", "filter": "cyan", "slide": "teal",
               "overlay": "pink", "stencil": "brown", "can": "navy", "block": "wood"}   # held tools that reveal content
CLASS_LOOKS = {"weight": {"mass": 1.0, "color": "red"}, "cell": {"mass": 0.3, "color": "blue"},
               "cartridge": {"mass": 0.3, "color": "white"}}   # item classes (roboescape.tasks.generate)
SHAPE_COLORS = {"star": "yellow", "square": "blue", "circle": "red", "triangle": "green", "hexagon": "orange"}   # shape pieces


PITCH_X, PITCH_Y = ROOM_X + WALL, ROOM_Y + WALL


class LayoutError(ValueError):
    """The level's staging does not fit its rooms."""


@dataclass
class Scene:
    parts: dict        # object name or "<instance>:<role>" -> Part
    rooms: dict        # room -> (x0, y0), its interior's south-west corner
    kinds: dict        # object name -> template kind
    materials: dict
    doorways: dict     # room -> [(axis, offset, u0, u1)]: gaps in its walls (axis 0: wall x = offset, along y)
    tables: dict       # room -> the entrance table's centre x, room-relative
    on_table: dict     # room -> how many portables lie on its table


def door_sides(level):
    """door -> (its room, the room behind it)."""
    return {via: (a, b) if level.objects[via]["at"] == a else (b, a) for a, b, via, _ in level.connections if via}


def far_doors(level):
    """Rooms with a doorway in their far wall."""
    return {room for a, b, via, _ in level.connections for room, other in ((a, b), (b, a))
            if level.layout[other] == (level.layout[room][0], level.layout[room][1] + 1)}


def beside_door(level, sides):
    """door -> whether its controls sit beside it (it is in its own room's far wall and not remotely mounted)."""
    return {via: level.layout[b] == (level.layout[a][0], level.layout[a][1] + 1)
            and level.objects[via].get("mount") != "remote" for via, (a, b) in sides.items()}


def anchor_requests(level):
    """room -> [(request, row, template kind)]: every part that takes an anchor slot, in the order build places them."""
    sides = door_sides(level)
    beside = beside_door(level, sides)
    kinds = {name: template(level, name) for name in level.objects}
    location = {f[1]: f[2] for f in level.initial if f[0] == "at"}
    requests = {room: [] for room in level.rooms}
    for name, kind in kinds.items():
        if kind == "door":
            if not beside[name] and has_reader(level, name):
                requests[sides[name][0]].append((f"{name} reader", "wall", "reader"))
        elif location[name] not in level.objects and kind != "portable":
            requests[location[name]].append((name, "wall" if kind in WALL_MOUNTED else "floor", kind))
    for inst in level.instances:
        if inst.atom in CONTROLS:
            kind, role = CONTROLS[inst.atom]
            target = dict(inst.bind)[role]
            if kind != "bar" and not (kinds[target] == "door" and beside[target]):
                room = sides[target][0] if kinds[target] == "door" else location[target]
                requests[room].append((f"{inst.id} {kind}", "wall", kind))
    for inst in level.instances:
        if inst.atom == "close_door":
            for room in sides[dict(inst.bind)["door"]]:
                requests[room].append((f"{inst.id} button", "wall", "button"))
    return requests


def slot_errors(room, requests, staged, far):
    """Why the anchor assignment {request: slot} of one room breaks the far-wall rules (empty when it fits)."""
    taken = [staged[name] for name, _, _ in requests]
    errors = [f"room {room}: two parts share a slot ({taken})"] if len(set(taken)) != len(taken) else []
    order = list(SLOTS)
    rows = {staged[name]: row for name, row, _ in requests}
    for name, row, kind in requests:
        slot = staged[name]
        if row == "floor" and slot not in FLOOR_SLOTS:
            errors.append(f"room {room}: {name} is a floor part, slot {slot} is not one of {list(FLOOR_SLOTS)}")
        elif room in far and slot in MIDDLE_SLOTS:
            errors.append(f"room {room}: slot {slot} is taken by the far-wall doorway and its controls")
        elif kind in OPENING and any(rows.get(order[i]) == "wall" for i in (order.index(slot) - 1, order.index(slot) + 1)
                                     if 0 <= i < len(order)):
            errors.append(f"room {room}: {name} ({kind}) in {slot} stands beside a wall part, whose station its open "
                          f"{'leaf' if kind == 'cabinet' else 'drawer'} would block")
    return errors


def anchor_slots(level):
    """(room, request) -> room-relative x from the staging, checked against the rooms' free slots (a door-closer
    button is requested in both rooms of its door)."""
    far = far_doors(level)
    slots, errors = {}, []
    for room, requests in anchor_requests(level).items():
        staged = level.staging[room]["anchors"]
        errors += slot_errors(room, requests, staged, far)
        slots.update({(room, name): SLOTS[staged[name]] for name, _, _ in requests})
    if errors:
        raise LayoutError("\n".join(errors))
    return slots


def _wall(stage, path, axis, offset, u0, u1, gap, mat):
    """A full-height wall along X (axis 1, at y = offset) or along Y (axis 0), with an optional doorway gap."""
    spans = [(u0, u1)] if gap is None else [(u0, gap - DOOR_W / 2), (gap + DOOR_W / 2, u1)]
    for k, (a, b) in enumerate(spans):
        centre, size = [(a + b) / 2, offset], [b - a, WALL]
        if axis == 0:
            centre, size = centre[::-1], size[::-1]
        box(stage, f"{path}{k}", [*centre, HEIGHT / 2], [*size, HEIGHT], mat)
    if gap is not None:   # lintel above the 2.1 m leaf
        centre, size = [gap, offset], [DOOR_W, WALL]
        if axis == 0:
            centre, size = centre[::-1], size[::-1]
        box(stage, f"{path}Lintel", [*centre, (HEIGHT + 2.15) / 2], [*size, HEIGHT - 2.15], mat)


def template(level, name):
    """Which physical template realises an object, from its type and the atoms using it."""
    kind = level.objects[name]["type"]
    uses = {(i.atom, role) for i in level.instances for role, obj in i.bind if obj == name}
    vias = {via for _, _, via, _ in level.connections}
    if ("unscrew_reveal", "panel") in uses:
        return "unscrew"
    if kind == "lockable":
        return "door" if name in vias else "cabinet"
    if kind == "container":
        return "cabinet" if uses & RELEASED else "drawer"
    if uses & {("board_unlock", role) for role in ("first", "second", "third")}:   # a pocket in its shape board
        return "pocket"
    if kind == "slot" and not uses & FIXTURES.keys():   # a screwed-on panel (unscrew_reveal) is a reader
        return "plate" if ("plate_door", "plate") in uses else "socket"
    if kind == "button":
        return "button"
    if kind in ("fixture", "slot"):
        found = {FIXTURES[use] for use in uses if use in FIXTURES}
        if len(found) > 1:
            raise LayoutError(f"{level.id}: {name} would need templates {sorted(found)}")
        return found.pop() if found else "fixture"
    if ("portable", name) in level.static:
        return "portable"
    raise ValueError(f"{level.id}: no physical template for {name} ({kind})")


def lit(level, name):
    """A window clue's screen is lit from the start; other screens light when their atom fires."""
    return any(i.atom == "window_clue" and i.evidence == name for i in level.instances)


def build(stage, level, atoms):
    mats = {name: material(stage, name, color) for name, color in COLORS.items()}
    order = level.rooms
    rooms = {room: (c * PITCH_X, r * PITCH_Y) for room, (c, r) in level.layout.items()}
    cells = {cell: room for room, cell in level.layout.items()}
    linked = {frozenset((a, b)) for a, b, _, _ in level.connections}
    xs, ys = [x for x, _ in rooms.values()], [y for _, y in rooms.values()]
    lo, hi = (min(xs) - WALL, min(ys) - WALL), (max(xs) + PITCH_X, max(ys) + PITCH_Y)
    table = {room: TABLE_X if level.staging[room]["table"] == "east" else ROOM_X - TABLE_X for room in order}
    slots = anchor_slots(level)
    floor = box(stage, "/World/Floor", [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, -0.1],
                [hi[0] - lo[0], hi[1] - lo[1], 0.2], mats["floor"])
    # A tool dropped from hand height can travel almost 2 cm per 240 Hz step.
    PhysxSchema.PhysxCollisionAPI(floor).GetContactOffsetAttr().Set(0.020)
    doorways = {room: [] for room in order}
    for room, (x0, y0) in rooms.items():
        c, r = level.layout[room]
        x1, y1 = x0 + ROOM_X, y0 + ROOM_Y
        north, east = cells.get((c, r + 1)), cells.get((c + 1, r))
        gap = x0 + DOOR_X if north and frozenset((room, north)) in linked else None
        _wall(stage, f"/World/Rooms/{room}/North", 1, y1 + WALL / 2, x0 - WALL, x1 + WALL, gap, mats["wall"])
        if gap is not None:
            doorways[room].append((1, y1, gap - DOOR_W / 2, gap + DOOR_W / 2))
            doorways[north].append((1, y1 + WALL, gap - DOOR_W / 2, gap + DOOR_W / 2))
        gap = y0 + TRAVEL_ROW if east and frozenset((room, east)) in linked else None
        _wall(stage, f"/World/Rooms/{room}/East", 0, x1 + WALL / 2, y0, y1, gap, mats["wall"])
        if gap is not None:
            doorways[room].append((0, x1, gap - DOOR_W / 2, gap + DOOR_W / 2))
            doorways[east].append((0, x1 + WALL, gap - DOOR_W / 2, gap + DOOR_W / 2))
        if (c - 1, r) not in cells:
            _wall(stage, f"/World/Rooms/{room}/West", 0, x0 - WALL / 2, y0, y1, None, mats["wall"])
        if (c, r - 1) not in cells:
            _wall(stage, f"/World/Rooms/{room}/South", 1, y0 - WALL / 2, x0 - WALL, x1 + WALL, None, mats["wall"])
        box(stage, f"/World/Rooms/{room}/Table", [x0 + table[room], y0 + TABLE_Y, TABLE_Z / 2], [1.2, 0.4, TABLE_Z], mats["wood"])

    kinds = {name: template(level, name) for name in level.objects}
    built = {}
    pockets = {}   # a shape board's pockets, built with it
    on_table = {room: 0 for room in order}
    # controls sit beside a door in its room's far wall, else on that wall
    sides = door_sides(level)
    beside = beside_door(level, sides)
    marks = information.marks(level)

    def door_face(name):
        """The doorway's centre on its own room's side, and the direction facing into that room."""
        a, b = sides[name]
        (xa, ya), (xb, yb) = rooms[a], rooms[b]
        if xa == xb:
            return (xa + DOOR_X, ya + (ROOM_Y if yb > ya else 0.0)), (0.0, -1.0 if yb > ya else 1.0)
        return (xa + (ROOM_X if xb > xa else 0.0), ya + TRAVEL_ROW), (-1.0 if xb > xa else 1.0, 0.0)

    def hint_sign(name, base, centre, facing, width, mark, depth):
        """What a lockable needs, as its hint allows, as a card at ``base``Hint; a marked one adds a patch of its mark
        ``depth`` thick at ``mark``."""
        obj = level.objects[name]
        if obj["hint"] == "none":
            return
        cues = sorted({atoms[i.atom].cue["en"] for i in information.openers(level, name) if atoms[i.atom].cue})
        sign(stage, base + "Hint", centre, width, 0.14, [" / ".join(cues)], facing)
        if obj["hint"] == "marked":
            tag(base + "Mark", mark, facing, obj["mark"], depth)

    def tag(path, centre, facing, mark, depth):
        """A colour code: the realism layer draws it as an enamel badge facing ``facing``."""
        size = [depth if facing[0] else 0.08, depth if facing[1] else 0.08, 0.08]
        box(stage, path, list(centre), size, mats[mark], False).GetPrim().SetCustomDataByKey("roboescape:facing", tuple(facing))

    def location(name):
        return next(f[2] for f in level.initial if f[0] == "at" and f[1] == name)

    def anchor(room, name):
        return rooms[room][0] + slots[room, name]

    def place(name):
        if name in built:
            return built[name]
        kind, loc = kinds[name], location(name)
        if kind == "door":
            a, b = sides[name]
            (xa, ya), (xb, yb) = rooms[a], rooms[b]
            if level.layout[a][0] == level.layout[b][0]:   # in a wall along X; the leaf swings north
                x0, y0 = rooms[a if ya < yb else b]
                style = door_style(level, name, (ya < yb, sides[name], True))
                part = parts.hinged(stage, name, (x0 + DOOR_X, y0 + ROOM_Y + WALL + 0.015, 0.0), mats,
                                    beside[name] and has_reader(level, name), (DOOR_W - 0.04, 0.0, 2.1), "door",
                                    "green" if "outside" in sides[name] else "metal", style)
            else:                                           # in a wall along Y; the leaf swings east
                x0, y0 = rooms[a if xa < xb else b]
                part = parts.side_door(stage, name, (x0 + ROOM_X + WALL - 0.017, y0 + TRAVEL_ROW, 0.0), mats,
                                       DOOR_W - 0.04, 2.1, door_style(level, name, (xa < xb, sides[name], False)))
            (cx, cy), facing = door_face(name)
            if "outside" in sides[name]:   # the goal: a green leaf under an EXIT sign on a green plate
                sign(stage, f"/World/Parts/{name}Exit", (cx + 0.01 * facing[0], cy + 0.01 * facing[1], 2.25),
                     0.5, 0.16, ["EXIT"], facing)
                box(stage, f"/World/Parts/{name}ExitPlate", [cx + 0.005 * facing[0], cy + 0.005 * facing[1], 2.25],
                    [0.01 if facing[0] else 0.6, 0.01 if facing[1] else 0.6, 0.24], mats["green"], False)
            # printed on the leaf's panel facing this room (leaf frame: centred, 30 mm thick), so it swings with the
            # leaf; the card at 1.45 m, its mark and the chain's colour patch above it
            n = np.array([facing[0], facing[1], 0.0])
            hint_sign(name, part.root + "/", n * 0.016 + [0, 0, 1.45 - 1.05], facing, 0.5, n * 0.017 + [0, 0, 0.53], 0.002)
            if "link" in level.objects[name]:
                tag(part.root + "/Link", n * 0.017 + [0, 0, 0.63], facing, level.objects[name]["link"], 0.002)
            # status lamps over the doorway on both wall faces, beside an EXIT sign: red locked, green unlocked
            along = np.array([abs(facing[1]), abs(facing[0])]) * 0.4
            faces = (((cx, cy), facing), ((cx - facing[0] * WALL, cy - facing[1] * WALL), (-facing[0], -facing[1])))
            part.lamps = tuple(parts.door_lamp(stage, f"/World/Parts/{name}Lamp{k}", np.array(c) + along, out, mats)
                               for k, (c, out) in enumerate(faces))
            if part.style == "oneway":   # it opens from its own room only: ONE WAY there, NO ENTRY on the far side
                part.entry = location(name)
                for k, (c, out) in enumerate(faces):
                    sign(stage, f"/World/Parts/{name}OneWay{k}", (c[0] + 0.01 * out[0], c[1] + 0.01 * out[1], 2.25),
                         0.6, 0.16, ["ONE WAY" if k == 0 else "NO ENTRY"], out)
                    box(stage, f"/World/Parts/{name}OneWayPlate{k}", [c[0] + 0.005 * out[0], c[1] + 0.005 * out[1], 2.25],
                        [0.01 if out[0] else 0.7, 0.01 if out[1] else 0.7, 0.24], mats["red"], False)
            if not beside[name] and has_reader(level, name):   # a wall reader in the door's room
                x, y1 = anchor(a, f"{name} reader"), rooms[a][1] + ROOM_Y
                box(stage, f"/World/Parts/{name}Reader", [x, y1 - 0.01, 0.75], [0.06, 0.02, 0.08], mats["red"])
                part.point = (x, y1 - 0.04, 0.75)
        elif kind == "pocket":
            place(loc)
            part = pockets[name]
        elif loc in level.objects:
            seat = place(loc).seat
            index = sum(1 for n in built if location(n) == loc)
            shape = portable_shape(level, name)
            # a cabinet is reached through its front at an angle: keep its items centred, just inside the opening;
            # an installed item sits in its socket's cup
            dx, dy = {"cabinet": (0.12 * index, -0.15), "socket": (0.0, 0.0)}.get(kinds[loc], (-0.1 + 0.1 * index, -0.08))
            part = parts.portable(stage, name, (seat[0] + dx, seat[1] + dy, seat[2] + shape["size"][2] / 2 + 0.002),
                                  mats, **shape)
        elif kind == "portable":
            spot = on_table[loc]
            on_table[loc] += 1
            shape = portable_shape(level, name)
            inward = 1.0 if table[loc] < ROOM_X / 2 else -1.0   # from the table's end nearer the room's middle outwards
            part = parts.portable(stage, name, (rooms[loc][0] + table[loc] + inward * (0.45 - 0.15 * spot), rooms[loc][1] + TABLE_Y + 0.1,
                                                TABLE_Z + shape["size"][2] / 2 + 0.002),
                                  mats, **shape)
        else:
            row = "wall" if kind in WALL_MOUNTED else "floor"
            x = anchor(loc, name)
            y = rooms[loc][1] + (ROOM_Y - 0.06 if row == "wall" else FLOOR_ROW)
            z = WALL_Z.get(kind, 1.0) if row == "wall" else (0.0 if kind in ("socket", "gearbox") else STAND_Z)
            if row == "floor" and z == STAND_Z:
                box(stage, f"/World/Parts/{name}Stand", [x, y, STAND_Z / 2], [0.4, 0.4, STAND_Z], mats["wood"])
            if kind == "board":
                held = [n for n in level.objects if location(n) == name]
                part, made = parts.shape_board(stage, name, (x, y, z), mats,
                                               [(n, level.objects[n]["accepts"], [f[2] for f in level.static if f[:2] == ("accepts", n)]) for n in held])
                pockets.update(made)
            else:
                part = _fixed(stage, level, name, kind, (x, y, z), mats)
            if kind == "cabinet" and level.objects[name]["type"] == "lockable":
                hint_sign(name, f"/World/Parts/{name}", (x, y - 0.24, STAND_Z + 0.7), (0.0, -1.0), 0.36,
                          (x + 0.25, y - 0.24, STAND_Z + 0.7), 0.01)
            if name in marks:   # flush on the wall above a wall part (beside a lever, clear of the top-down hand), on the
                # front of a stand or pedestal
                spot = ((x + 0.16, y + 0.055, z + 0.2) if kind == "lever" else (x, y + 0.055, z + 0.32)) if row == "wall" else \
                    (x, y - 0.11, 0.3) if z == 0.0 else (x, y - 0.21, STAND_Z / 2)
                tag(f"/World/Parts/{name}Mark", spot, (0.0, -1.0), marks[name], 0.01)
        built[name] = part
        return part

    for name in level.objects:
        place(name)
    for inst in level.instances:
        if inst.atom not in CONTROLS:
            continue
        kind, role = CONTROLS[inst.atom]
        target = dict(inst.bind)[role]
        room = sides[target][0] if kinds[target] == "door" else location(target)
        x0, y0 = rooms[room]
        if kind == "bar":   # a bar lies across its doorway, hinged beside the left jamb
            if not (kinds[target] == "door" and beside[target]):
                raise LayoutError(f"{level.id}: {inst.id} needs its door in its room's far wall, with its controls beside it")
            x = x0 + DOOR_X - DOOR_W / 2 - 0.1
        elif kinds[target] == "door" and beside[target]:
            x = x0 + DOOR_X + (0.75 if kind == "keypad" else -0.75)
        else:
            x = anchor(room, f"{inst.id} {kind}")
        pos = (x, y0 + ROOM_Y - 0.06, WALL_Z.get(kind, 1.0))
        if kind == "keypad":   # its key set follows from the code; key order and look are drawn per level and keypad
            code = dict(inst.params)["code"]
            look = random.Random(f"{level.id}:{inst.id}")
            keys = look.sample(next(k for k in KEYSETS.values() if set(code) <= set(k)), 10)
            built[f"{inst.id}:keypad"] = parts.keypad(stage, f"{inst.id}Control", pos, keys,
                                                     look.choice(sorted(parts.KEYPAD_STYLES)), look.choice(sorted(parts.KEYPAD_LAYOUTS)))
        else:
            built[f"{inst.id}:{kind}"] = getattr(parts, kind)(stage, f"{inst.id}Control", pos, mats)
    for inst in level.instances:   # a door-closer button in each room the door joins: it is shut from either side
        if inst.atom == "close_door":
            for room in sides[dict(inst.bind)["door"]]:
                x, y = anchor(room, f"{inst.id} button"), rooms[room][1] + ROOM_Y
                built[f"{inst.id}:button:{room}"] = parts.button(stage, f"{inst.id}Close{room}", (x, y - 0.06, 1.0), mats)
                sign(stage, f"/World/Parts/{inst.id}Close{room}Sign", (x, y - 0.005, 1.16), 0.24, 0.06, ["CLOSE DOOR"])
    return Scene(built, rooms, kinds, mats, doorways, table, on_table)


AT_DOOR = {"key_unlock", "keypad_open", "magnet_unlock", "remove_bar"}   # fired standing in the door's own room
MOTORISED = {"interlock_open", "powered_door", "winch_door", "bookcase_door", "board_unlock"}


def door_style(level, name, away):
    """How an unlocked door opens (parts.Part.unlock): motor, auto, push, handle or oneway, fixed per level and door.

    A one-way door (a one-way connection) is ``oneway``. A door with a mechanism of its own (airlock, powered, winch, bookcase), one that starts open or is shut again
    keeps its motor. Push and handle doors are opened by hand from the side the leaf swings away from, so they need
    ``away`` (the door's own room is south or west of it) and openers fired standing in that room; a handle (a lever
    on the leaf's south face) only on a door in a wall along X. The goal door, when it can, is a push door."""
    if any(oneway and via == name for _, _, via, oneway in level.connections):
        return "oneway"
    openers = {i.atom for i in information.openers(level, name)}
    if openers & MOTORISED or any(f[0] == "open" and f[1] == name for f in level.initial) \
            or any(i.atom == "close_door" and ("door", name) in i.bind for i in level.instances):
        return "motor"
    hand = away[0] and openers <= AT_DOOR
    if hand and "outside" in away[1]:
        return "push"
    options = ["motor", "auto"] + (["push"] if hand else []) + (["handle"] if hand and away[2] else [])
    return options[int(hashlib.sha256(f"{level.id}/{name}".encode()).hexdigest(), 16) % len(options)]


def has_reader(level, name):
    """Whether a key or magnet opens this lockable."""
    return any(i.atom in ("key_unlock", "magnet_unlock") and ("target", name) in i.bind for i in level.instances)


def _fixed(stage, level, name, kind, pos, mats):
    if kind == "drawer":
        return parts.drawer(stage, name, pos, mats)
    if kind == "cabinet":
        return parts.hinged(stage, name, pos, mats, has_reader(level, name))
    accepts = [f[2] for f in level.static if f[0] == "accepts" and f[1] == name]
    if kind == "socket":   # its rim shows the class it takes; one that starts filled is shallow, so fingers reach its item
        return parts.socket(stage, name, pos, mats, accepts, CLASS_LOOKS[level.objects[name]["accepts"]]["color"],
                            0.03 if ("filled", name) in level.initial else 0.08)
    if kind == "plate":
        return parts.plate(stage, name, pos, mats, accepts)
    if kind == "unscrew":
        content = next(dict(i.params)["content"] for i in level.instances if i.evidence == name)
        return unscrew.panel(stage, name, pos, mats, content)
    # a reveal fixture prints the content its instance uncovers (a knob dial uncovers none)
    content = next((dict(i.params)["content"] for i in level.instances if i.evidence == name), None)
    if kind == "flip":
        return parts.flip_panel(stage, name, pos, mats, content)
    if kind == "dial":
        return parts.dial(stage, name, pos, mats, content)
    if kind == "laser_mirror":
        return parts.laser_mirror(stage, name, pos, mats, content)
    if kind == "counter":
        return parts.counter(stage, name, pos, mats, content)
    if kind == "clock":
        return parts.clock(stage, name, pos, mats, content)
    if kind == "scale":
        inst = next(i for i in level.instances if i.atom == "weigh_reveal" and dict(i.bind)["scale"] == name)
        item = dict(inst.bind)["item"]
        shape = portable_shape(level, item)
        return weigh.scale(stage, name, pos, mats, content, item, shape["mass"], shape["size"][2] / 2)
    if kind == "outlet":
        held = next(dict(i.bind)["plug"] for i in level.instances if i.atom == "plug_power" and dict(i.bind)["outlet"] == name)
        return plug.outlet(stage, name, pos, mats, held, portable_shape(level, held)["size"])
    if kind == "uv_sheet":
        return parts.uv_sheet(stage, name, pos, mats, content)
    if kind == "viewpoint":   # its floor mark is on the wall row in front of it
        return parts.viewpoint(stage, name, pos, mats, content, (pos[0], pos[1] - (ROOM_Y - 0.06 - WALL_ROW)))
    if kind in ("display", "reader"):
        return parts.display(stage, name, pos, mats, content, lit(level, name), kind == "reader")
    maker = {"crank": parts.crank, "button": parts.button, "fixture": parts.fixture, "gearbox": parts.gearbox,
             "lever": parts.lever, "slider": parts.slider}[kind]
    return maker(stage, name, pos, mats)


def portable_shape(level, name):
    """A key is an access card standing in its holder, a magnet a small block, gears green; an item looks like its
    class (a weight is heavy and red). Items are cubes, so a grasp that turns them over (e.g. out of a cabinet) leaves
    them insertable. A card that opens a marked lockable takes its mark's colour."""
    obj = level.objects[name]
    if obj["type"] == "key":
        return {"size": (0.086, 0.03, 0.066), "mass": 0.05, "color": information.marks(level).get(name, "yellow")}
    if obj["type"] == "magnet":
        return {"size": (0.04, 0.04, 0.04), "mass": 0.2, "color": information.marks(level).get(name, "metal")}
    if obj["type"] == "gear":
        return {"size": (0.06, 0.06, 0.06), "mass": 0.3, "color": "green"}
    if obj["type"] == "plug":
        return {"size": (0.06, 0.06, 0.06), "mass": 0.3, "color": "yellow", "prong": plug.PRONG}
    if obj.get("class") in SHAPE_COLORS:   # a plate with a knob; its size spans the outline
        reach = 2 * max(math.hypot(*p) for p in parts.shape_outline(obj["class"]))
        return {"size": (reach, reach, parts.PIECE_HEIGHT), "mass": 0.12, "color": SHAPE_COLORS[obj["class"]], "shape": obj["class"]}
    if "class" in obj:
        return {"size": (0.06, 0.06, 0.06), **CLASS_LOOKS[obj["class"]]}
    return {"size": (0.05, 0.05, 0.05), "mass": 0.2, "color": TOOL_COLORS[obj["type"]]}
