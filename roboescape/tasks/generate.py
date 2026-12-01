"""Generate random levels by backward chaining from the exit, keeping only solvable ones.

    python -m roboescape.tasks.generate --count 20 --rooms 6 --branching 0.5 --loops 1 --min-l 6 --max-l 12 \
        --output runs/generated

Rooms sit on a grid (``layout``: room -> [column, row]); a connection joins grid neighbours and
the exit leaves its room northwards. The room graph is drawn per level (``room_graph``): a tree
grown from the start room, where --branching sets how often a new room hangs off an earlier room
instead of the newest one (0: a winding corridor, 1: a bushy tree), plus --loops extra doors between
neighbouring rooms, each closing a cycle; only those cycle connections may be one-way, so the way back
goes round the cycle. The exit leaves the room farthest from the start.

What a mechanism needs (its key, the item for its slot, the box holding them) goes to a room drawn with
weight (1 + distance from the mechanism's room) ** --spread, so a positive spread sends the agent across
the map; an item may also start installed in another slot of its class, taken out by remove_item;
--min-visited drops levels whose reference plan leaves most rooms unentered. With --reuse-rate a
lock may be opened by a key or magnet the level already has, so the agent must keep it and remember where
else it fits; marked locks that one tool opens share its colour.

Each requirement (open a door, carry an item, know a code, fill a slot) is met by a
randomly chosen atom whose own preconditions become new requirements, until the
atom budget runs out; after that the cheapest producer is used. The solver then
rejects unsolvable draws (e.g. a key placed behind its own door) and computes metrics.

Information knobs: every lockable draws a ``hint`` (none / type / marked, weighted by --hints);
a slot accepts a class of items (plates take weights, sockets one of SOCKET_CLASSES), and
--spare-rate adds an extra item of the class, so the agent matches items by what they are;
--remote-rate mounts a door's keypad or lever away from the doorway; a keypad code is three keys of a
set drawn by --keysets (digits, letters, symbols or colours).

Evidence knobs: --code-rate makes a lock a keypad, so its code has to be found first; with --split-rate a
code is cut into two or three pieces, each shown by its own clue with the other positions blanked ("7__",
"_31"), so the agent gathers them, usually from several rooms, and assembles the code. A clue's own needs
(a lamp in a locked box, a powered screen) chain further back, so clues gate clues; --min-clues and
--min-chain keep levels with that many clue objects and that many clues on one dependency path (metric E).
--decoys adds that many decoy clues: fixtures read like a real clue (one look, flip or turn away) showing a code of a
real code's key set and shape ("_52" when that code is split) that no keypad takes. Every keypad is then marked, its
clues carrying its colour, and a decoy carries a colour no keypad has, so the agent pairs clues with keypads by colour.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import yaml

from roboescape.tasks import information, metrics
from roboescape.tasks.check import ATOMS
from roboescape.tasks.schema import HINTS, ground, load_atoms, load_level
from roboescape.tasks.solver import World, solve, top_literals

SOCKET_CLASSES = ("cell", "cartridge")
# a shape board (board_unlock) has one pocket per shape, and a piece of another shape lies about that fits none
BOARD_SHAPES, BOARD_DECOYS = ("star", "square", "circle"), ("triangle", "hexagon")
MARKS = ("orange", "purple", "cyan", "pink", "lime", "brown", "navy", "teal")
# Keypad key sets, ten keys each and pairwise disjoint, so a code names its keypad's set.
KEYSETS = {"digits": "1234567890", "letters": "ABCDEFGHJK", "symbols": "★▲●■◆♥♣♠✚♪", "colours": "红橙黄绿青蓝紫白黑粉"}
# Atoms whose cause and effect are fixed objects that may sit far apart: (cause roles, effect role).
LINKS = {"plate_door": (("plate",), "door"), "powered_door": (("device",), "door"), "lever_unlock": (("first", "second"), "door"),
         "remote_switch": (("switch",), "target"), "ratchet_open": (("handle",), "grate"), "shift_open": (("lever",), "platform"),
         "set_knob": (("knob",), "target"), "powered_lift": (("device",), "lift"), "crank_power": (("crank",), "device"),
         "gear_power": ((), "device"), "plug_power": ((), "outlet"), "powered_window": (("socket",), "viewer"), "receipt_reveal": (("trigger",), "board"),
         "pipe_power": (("manifold",), "device"), "slider_power": (("track",), "device"), "balance_open": (("beam",), "basket")}
def clock_time(code):
    """Whether a code reads as a clock time h:mm (3:45 -> "345"), so a stopped clock can show it."""
    return code.isdigit() and len(code) == 3 and code[0] != "0" and code[1] in "012345"


CHEAPEST = {"lockable": "key_unlock", "container": "drawer_open", "slot": "unscrew_reveal",
            "exposed": "flip_reveal", "filled": "insert_item", "powered": "crank_power"}


class Draft:
    def __init__(self, atoms, rng, rooms, budget, container_rate, spare_rate, spread, reuse_rate, keysets, code_rate, split_rate):
        self.keysets, self.code_rate, self.split_rate = keysets, code_rate, split_rate
        self.codes, self.fragments = set(), {}
        self.atoms, self.rng, self.budget, self.container_rate = atoms, rng, budget, container_rate
        self.spare_rate, self.spread, self.reuse_rate = spare_rate, spread, reuse_rate
        self.rooms = [f"R{i + 1}" for i in range(rooms)]
        self.within = self.rooms   # rooms new objects may go to (see build)
        self.objects, self.instances, self.connections, self.count = {}, [], [], Counter()
        self.producers, self.doors, self.opened, self.closed = {}, [], set(), set()
        # clue atoms a lone fixture shows by being looked at, flipped or turned: what a decoy clue is built from
        self.decoyable = [name for name, atom in atoms.items() if atom.evidence and len(top_literals(atom.pre)) == 1]
        self.portable = {"item"} | {atom.roles[lit[2]] for atom in atoms.values()
                                    for lit in _literals(atom.pre) if lit[0] == "holding"} - {"any"}
        for atom in atoms.values():
            for lit in atom.add:
                if lit[0] in ("open", "filled", "pressed", "powered"):
                    key = lit[0] if lit[0] != "open" else atom.roles[lit[1]]
                    self.producers.setdefault(key, []).append((atom.name, lit[1]))
            if atom.evidence:
                self.producers.setdefault("exposed", []).append((atom.name, atom.evidence["content"]))

    def new(self, kind, at=None, **extra):
        self.count[kind] += 1
        name = f"{kind}_{self.count[kind]}"
        self.objects[name] = {"type": kind, "at": at, **extra}
        if kind in self.portable:
            self.objects[name]["portable"] = True
        return name

    def room(self, site=None):
        """A room for a new fixed object or loose item, among the rooms ``within`` allows: weighted against the fixed
        objects a room already holds (each room has only a few wall slots), and with a use site by
        (1 + distance from it) ** spread."""
        load = Counter(o["at"] for o in self.objects.values() if not o.get("portable"))
        return self.rng.choices(self.within, [(1 + self.distance[site][r] if site else 1) ** self.spread / (1 + load[r]) ** 2
                                              for r in self.within])[0]

    def where(self, name):
        """The room an object ends up in (through its containers), or None while it is unplaced."""
        while name not in self.distance:
            name = self.objects[name]["at"]
            if name is None:
                return None
        return name

    def choose(self, key, exclude=None, content=None):
        """A producer of key; for an exposed ``content``, only one that can show it (a clock shows only a time)."""
        options = [o for o in self.producers[key]
                   if (not _existing_doors(self.atoms[o[0]]) or self.airlock(exclude))
                   and (o[0] != "clock_reveal" or clock_time(content))]
        if self.budget <= 0:
            return next((o for o in options if o[0] == CHEAPEST[key]), options[0])
        if key == "lockable" and self.rng.random() < self.code_rate:
            return next(o for o in options if o[0] == "keypad_open")
        return self.rng.choice(options)

    def add(self, atom_name, fixed):
        """Instantiate an atom with some roles/params fixed; create the rest and require its preconditions."""
        self.budget -= 1
        atom = self.atoms[atom_name]
        bind, params = {}, {}
        site = next((self.where(v) for v in fixed.values() if v in self.objects and self.where(v)), None)
        for role, kind in atom.roles.items():
            if role in fixed:
                bind[role] = fixed[role]
            elif role in _existing_doors(atom):
                bind[role] = self.rng.choice(self.airlock(next(v for v in fixed.values() if v in self.doors)))
            else:
                kind = "item" if kind == "any" else kind
                bind[role] = self.new(kind, None if kind in self.portable else self.room(site))
        if atom_name == "board_unlock":
            for role, shape in zip(("first", "second", "third"), BOARD_SHAPES):
                self.objects[bind[role]].update(at=bind["board"], accepts=shape)
            self.place(self.new("item", **{"class": self.rng.choice(BOARD_DECOYS)}), site)
        for name in atom.params:
            params[name] = fixed.get(name) or self.secret(name)
        self.instances.append({"id": f"{atom_name}_{len(self.instances) + 1}", "atom": atom_name,
                               "bind": bind, "params": params})
        pre = top_literals(ground(atom.pre, {**bind, **params}))
        for lit in pre:
            if isinstance(lit, tuple) and lit[0] in ("locked", "closed") and lit[1] not in fixed.values():
                self.objects[lit[1]]["state"] = lit[0]
        for lit in pre:
            self.require(lit, site)

    def airlock(self, door):
        """Doors whose doorway shares a room with ``door``'s: candidates for its other airlock door, which starts
        open, so never the exit door."""
        rooms = {r for c in self.connections if c["via"] == door for r in (c["from"], c["to"])}
        return [c["via"] for c in self.connections if c["via"] not in (None, door) and c["to"] != "outside"
                and not c.get("oneway") and rooms & {c["from"], c["to"]}]

    def secret(self, name):
        """Three keys of a keypad code (its key set drawn by weight) or digits of any other revealed content."""
        if name != "code":
            return "".join(self.rng.choices(KEYSETS["digits"], k=3))
        code = "".join(self.rng.choices(KEYSETS[self.rng.choices(list(self.keysets), list(self.keysets.values()))[0]], k=3))
        self.codes.add(code)
        return code

    def split(self, code):
        """Two or three pieces of a code, each keeping its own positions and blanking the rest; None when a piece
        would read the same as one of another code's."""
        cuts = self.rng.choice([(1,), (2,), (1, 2)])
        spans = list(zip((0,) + cuts, cuts + (len(code),)))
        pieces = tuple("_" * a + code[a:b] + "_" * (len(code) - b) for a, b in spans)
        taken = {p for others in self.fragments.values() for p in others}
        return None if taken & set(pieces) else pieces

    def decoy(self):
        """A decoy clue fixture in a random room: content of a real code's key set and shape that matches no code or
        piece of the level."""
        code = self.rng.choice(sorted(self.codes))
        keys = next(k for k in KEYSETS.values() if code[0] in k)
        shape = self.rng.choice(self.fragments[code]) if code in self.fragments else code
        taken = self.codes | {p for pieces in self.fragments.values() for p in pieces}
        content = shape
        while content in taken:
            content = "".join(c if c == "_" else self.rng.choice(keys) for c in shape)
        atom = self.atoms[self.rng.choice([a for a in self.decoyable if a != "clock_reveal" or clock_time(content)])]
        fixture = self.new("fixture", self.room())
        self.instances.append({"id": f"{atom.name}_{len(self.instances) + 1}", "atom": atom.name,
                               "bind": {atom.evidence["object"]: fixture}, "params": {atom.evidence["content"]: content}})
        return fixture

    def require(self, lit, site):
        if isinstance(lit, dict):
            body = lit.get("not")
            if body and body[0] == "open" and body[1] not in self.closed:
                # the other airlock door starts open, so the robot has to shut it first; its opener (from
                # close_door's own precondition) lets it through again afterwards
                self.closed.add(body[1])
                self.objects[body[1]]["state"] = "open"
                self.add("close_door", {"door": body[1]})
            return
        pred = lit[0]
        if pred == "holding":
            self.place(lit[2], site)
        elif pred == "accessible" and self.objects[lit[1]]["at"] is None:   # a new item the atom uses without holding it
            self.place(lit[1], site)
        elif pred == "open" and lit[1] not in self.opened:
            name = lit[1]
            self.opened.add(name)
            self.objects[name].setdefault("state", "locked" if self.objects[name]["type"] == "lockable" else "closed")
            atom, role = self.choose(self.objects[name]["type"], exclude=name)
            fixed = {role: name}
            for tool in _kept_tools(self.atoms[atom]):   # a key already in the level may open this lock too
                owned = [n for n, o in self.objects.items() if o["type"] == self.atoms[atom].roles[tool]]
                if owned and self.rng.random() < self.reuse_rate:
                    fixed[tool] = self.rng.choice(owned)
            self.add(atom, fixed)
        elif pred == "exposed":
            pieces = lit[1] in self.codes and self.rng.random() < self.split_rate and self.split(lit[1])
            if pieces:
                self.fragments[lit[1]] = pieces
            for content in pieces or (lit[1],):
                atom, param = self.choose("exposed", content=content)
                self.add(atom, {param: content})
        elif pred == "filled" and "accepts" in self.objects[lit[1]]:   # a shape-board pocket takes the piece of its shape
            self.add("insert_item", {"slot": lit[1], "item": self.new("item", **{"class": self.objects[lit[1]]["accepts"]})})
        elif pred == "filled":
            atom, role = self.choose("filled")
            plate = any(i["atom"] == "plate_door" and i["bind"]["plate"] == lit[1] for i in self.instances)
            kind = "weight" if plate else self.rng.choice(SOCKET_CLASSES)
            self.objects[lit[1]]["accepts"] = kind
            self.add(atom, {role: lit[1], "item": self.new("item", **{"class": kind})})
            if self.rng.random() < self.spare_rate:   # a second item that fits as well
                self.place(self.new("item", **{"class": kind}), self.where(lit[1]))
        elif pred == "powered":
            atom, role = self.choose("powered")
            self.add(atom, {role: lit[1]})
        elif pred == "pressed":
            self.add("press_button", {"button": lit[1]})

    def place(self, name, site):
        if self.budget > 0 and self.rng.random() < self.container_rate:
            # an item of a class may instead start installed in another slot of its class, for remove_item to take out
            installable = self.objects[name].get("class") in ("weight",) + SOCKET_CLASSES and "remove_item" in self.atoms
            kind = self.rng.choice(["container", "lockable"] + ["slot"] * installable)
            if kind == "slot":
                slot = self.new("slot", self.room(site), state="filled", accepts=self.objects[name]["class"])
                self.objects[name]["at"] = slot
                self.add("remove_item", {"item": name, "slot": slot})
                return
            box = self.new(kind, self.room(site), state="closed" if kind == "container" else "locked")
            self.objects[name]["at"] = box
            self.require(("open", box), site)
        else:
            self.objects[name]["at"] = self.room(site)

    def build(self, graph, door_rate, oneway_rate, trap_rate, distractors, decoys, hints, remote_rate, level_id):
        cells, edges, exit_room = graph
        self.distance = distances(self.rooms + ["outside"], edges + [(exit_room, "outside")])
        layout = {**cells, "outside": [cells[exit_room][0], cells[exit_room][1] + 1]}
        # tree edges on the way from the start to the exit: the robot has to pass them
        parent = {b: a for a, b in edges[:len(self.rooms) - 1]}
        on_path, room = set(), exit_room
        while room in parent:
            on_path.add((parent[room], room))
            room = parent[room]
        for index, (a, b) in enumerate(edges + [(exit_room, "outside")]):
            # a cycle edge may be one-way (the way back goes round the cycle), and a tree edge on the way to the exit a
            # trap: a one-way door with no way back, so what the far side needs must be carried or done before it.
            # Off that path a one-way door would only lead into a dead end. A one-way passage is always a door: it
            # closes behind the robot.
            loop = len(self.rooms) - 1 <= index < len(edges)
            oneway = b != "outside" and self.rng.random() < (oneway_rate if loop else trap_rate if (a, b) in on_path else 0.0)
            door = self.new("lockable", a, state="locked") if b == "outside" or oneway or self.rng.random() < door_rate else None
            self.connections.append({"from": a, "to": b, "via": door, **({"oneway": True} if oneway else {})})
            if door:
                self.doors.append(door)
        confirm = self.new("button", "outside")
        self.add("press_button", {"button": confirm})
        # Rooms grow from the start, each off an earlier one, so the rooms before a tree door's far room are reached
        # without it: what opens that door goes there, never behind it. A loop door or the exit may draw on every room.
        entered = {c["via"]: c["to"] for c in self.connections[:len(self.rooms) - 1] if c["via"]}
        for door in list(self.doors):
            self.within = self.rooms[:self.rooms.index(entered[door])] if door in entered else self.rooms
            self.require(("open", door), None)
        self.within = self.rooms
        for _ in range(distractors):
            self.add("fiddle", {"device": self.new("fixture", self.room())})
        decoys = [self.decoy() for _ in range(decoys)] if self.codes else []
        # any item of a slot's class fits it, not only the one the chain was built around
        inserted = {(i["bind"]["item"], i["bind"]["slot"]) for i in self.instances if i["atom"] == "insert_item"}
        for slot, obj in list(self.objects.items()):
            for item, other in list(self.objects.items()):
                if "accepts" in obj and other.get("class") == obj["accepts"] and (item, slot) not in inserted:
                    self.instances.append({"id": f"insert_item_{len(self.instances) + 1}", "atom": "insert_item",
                                           "bind": {"item": item, "slot": slot}, "params": {}})
        marks, tool_marks = list(MARKS), {}
        keypads = {i["bind"]["target"] for i in self.instances if i["atom"] == "keypad_open"}
        for name, obj in sorted(self.objects.items(), key=lambda item: item[0] not in keypads):   # keypads take colours first
            if obj["type"] == "lockable":
                # locks one tool opens share its colour, so the pairing shows on every lock it fits; once the colours
                # run out (large levels), a lock with no shared colour gets another kind of hint. With decoys every
                # keypad is marked.
                tools = {v for i in self.instances if name in i["bind"].values() for v in i["bind"].values()
                         if v != name and self.objects.get(v, {}).get("portable")}
                shared = next((tool_marks[t] for t in tools if t in tool_marks), None)
                options = {h: w for h, w in hints.items() if h != "marked" or shared or marks}
                obj["hint"] = "marked" if decoys and name in keypads else self.rng.choices(list(options), list(options.values()))[0]
                if obj["hint"] == "marked":
                    obj["mark"] = shared or marks.pop(0)
                    tool_marks |= {t: obj["mark"] for t in tools}
                if any(c["via"] == name for c in self.connections) and self.rng.random() < remote_rate:
                    obj["mount"] = "remote"
        for name in decoys:
            keypad_marks = {self.objects[keypad]["mark"] for keypad in keypads}
            self.objects[name]["mark"] = self.rng.choice([m for m in MARKS if m not in keypad_marks])
        # linked fixed objects (a plate and the door it holds, a crank, the device it powers and what that drives)
        # share a colour, one per chain, while colours last; a marked lockable keeps its own mark
        chains = {}
        def root(name):
            while chains.get(name, name) != name:
                name = chains[name]
            return name
        for inst in self.instances:
            if inst["atom"] in LINKS:
                causes, effect = LINKS[inst["atom"]]
                for cause in causes:
                    chains[root(inst["bind"][cause])] = root(inst["bind"][effect])
                chains.setdefault(inst["bind"][effect], inst["bind"][effect])
        for top in sorted({root(n) for n in chains}):
            members = [n for n in chains if root(n) == top and "mark" not in self.objects[n]]
            if len(members) > 1 and marks:
                colour = marks.pop(0)
                for name in members:
                    self.objects[name]["link"] = colour
        return {"id": level_id, "rooms": self.rooms + ["outside"], "layout": layout,
                "connections": self.connections, "objects": self.objects,
                "instances": self.instances, "initial": [["in", "robot", self.rooms[0]]],
                "goal": {"all": [["in", "robot", "outside"], ["pressed", confirm]]},
                **({"fragments": {c: list(p) for c, p in self.fragments.items()}} if self.fragments else {})}


NEIGHBOURS = ((0, 1), (1, 0), (0, -1), (-1, 0))


def room_graph(rng, rooms, branching, loops):
    """(grid cells, connections (from, to), exit room), or None when the draw cannot hold the loops."""
    cells = {rooms[0]: (0, 0)}
    taken = {(0, 0): rooms[0]}
    edges = []
    for room in rooms[1:]:
        growing = [r for r in cells if any((cells[r][0] + dx, cells[r][1] + dy) not in taken for dx, dy in NEIGHBOURS)]
        newest = list(cells)[-1]
        parent = newest if newest in growing and rng.random() >= branching else rng.choice(growing)
        x, y = cells[parent]
        cell = rng.choice([(x + dx, y + dy) for dx, dy in NEIGHBOURS if (x + dx, y + dy) not in taken])
        cells[room], taken[cell] = cell, room
        edges.append((parent, room))
    joined = {frozenset(e) for e in edges}
    spare = [(a, taken[(cells[a][0] + dx, cells[a][1] + dy)]) for a in rooms for dx, dy in NEIGHBOURS[:2]
             if (cells[a][0] + dx, cells[a][1] + dy) in taken
             and frozenset((a, taken[(cells[a][0] + dx, cells[a][1] + dy)])) not in joined]
    if len(spare) < loops:
        return None
    edges += [tuple(rng.sample(pair, 2)) for pair in rng.sample(spare, loops)]   # loop edges come last
    start = distances(rooms, edges)[rooms[0]]
    exits = [r for r in rooms if (cells[r][0], cells[r][1] + 1) not in taken]
    far = max(start[r] for r in exits)
    return {r: list(c) for r, c in cells.items()}, edges, rng.choice([r for r in exits if start[r] == far])


def distances(rooms, edges):
    """Door counts between every pair of rooms, ignoring locks and one-way passages."""
    out = {}
    for source in rooms:
        out[source], frontier = {source: 0}, [source]
        while frontier:
            here = frontier.pop(0)
            for a, b in edges:
                for other in ((b,) if a == here else (a,) if b == here else ()):
                    if other not in out[source]:
                        out[source][other] = out[source][here] + 1
                        frontier.append(other)
    return out


def graph_stats(data, plan):
    """Room count, cycles, dead-end rooms (one door, neither start nor exit), the exit's distance from the
    start and the share of rooms the reference plan enters."""
    inner = [(c["from"], c["to"]) for c in data["connections"] if c["to"] != "outside"]
    degree = Counter(r for edge in inner for r in edge)
    rooms = [r for r in data["rooms"] if r != "outside"]
    exit_room = next(c["from"] for c in data["connections"] if c["to"] == "outside")
    entered = {rooms[0]} | {step[2] for step in plan if step[0] == "move"}
    return {"rooms": len(rooms), "cycles": len(inner) - len(rooms) + 1,
            "dead_ends": sum(1 for r in rooms if degree[r] == 1 and r not in (rooms[0], exit_room)),
            "exit_distance": distances(rooms, inner)[rooms[0]][exit_room],
            "visited": round(len(entered & set(rooms)) / len(rooms), 2)}


def _literals(cond):
    if isinstance(cond, dict):
        (op, body), = cond.items()
        for child in (body if op in ("all", "any") else [body]):
            yield from _literals(child)
    else:
        yield cond


def _kept_tools(atom):
    """Roles the robot holds for an atom and keeps afterwards (a key, a magnet), so one can serve several locks."""
    return [lit[2] for lit in top_literals(atom.pre) if not isinstance(lit, dict) and lit[0] == "holding"
            and ("holding", "robot", lit[2]) not in {tuple(d) for d in atom.delete}]


def _existing_doors(atom):
    """Roles that only appear negated (e.g. the other airlock door): bound to an existing door."""
    return {lit["not"][1] for lit in top_literals(atom.pre) if isinstance(lit, dict) and "not" in lit
            and lit["not"][0] == "open" and atom.roles.get(lit["not"][1]) == "lockable"}


def signature(level_data, m):
    kinds = {i["id"]: i["atom"] for i in level_data["instances"]}
    return json.dumps([sorted(Counter(kinds.values()).items()),
                       sorted([kinds[a], kinds[b]] for a, b in m["edges"])])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--rooms", type=int, required=True)
    parser.add_argument("--branching", type=float, default=0.5, help="chance a new room hangs off an earlier room, not the newest")
    parser.add_argument("--loops", type=int, default=0, help="extra doors between neighbouring rooms, each closing a cycle")
    parser.add_argument("--spread", type=float, default=0.0,
                        help="bias placing what a mechanism needs away from it: room weight (1 + distance) ** spread")
    parser.add_argument("--reuse-rate", type=float, default=0.0,
                        help="chance a lock is opened by a key or magnet the level already has, not a new one")
    parser.add_argument("--min-visited", type=float, default=0.0, help="least share of rooms the reference plan enters")
    parser.add_argument("--budget", type=int, default=8, help="atoms chosen freely before falling back to the cheapest")
    parser.add_argument("--door-rate", type=float, default=0.5, help="chance an inner connection has a locked door")
    parser.add_argument("--oneway-rate", type=float, default=0.2, help="chance a cycle (--loops) connection is a one-way door")
    parser.add_argument("--trap-rate", type=float, default=0.0,
                        help="chance an inner tree connection is a one-way door away from the start (no way back)")
    parser.add_argument("--min-traps", type=int, default=0,
                        help="least one-way doors whose crossing can strand the robot (metrics.traps)")
    parser.add_argument("--container-rate", type=float, default=0.4, help="chance a carried item starts inside a box")
    parser.add_argument("--distractors", type=int, default=1)
    parser.add_argument("--decoys", type=int, default=0, help="decoy clues: codes no keypad takes, told apart by colour")
    parser.add_argument("--hints", default="none:1,type:1,marked:1", help="weights of lockable hints")
    parser.add_argument("--keysets", default="digits:1,letters:1,symbols:1,colours:1", help="weights of keypad key sets")
    parser.add_argument("--spare-rate", type=float, default=0.3, help="chance a slot's class gets a second item")
    parser.add_argument("--remote-rate", type=float, default=0.5, help="chance a door's keypad or lever is mounted away from it")
    parser.add_argument("--code-rate", type=float, default=0.0, help="chance a lock is a keypad whose code is found elsewhere")
    parser.add_argument("--split-rate", type=float, default=0.0, help="chance a keypad code is split across 2-3 clues")
    parser.add_argument("--min-clues", type=int, default=0, help="least clue objects the reference plan reveals (H)")
    parser.add_argument("--min-chain", type=int, default=0, help="least clues on one dependency path (E)")
    parser.add_argument("--min-l", type=int, default=1)
    parser.add_argument("--max-l", type=int, default=99)
    parser.add_argument("--attempts", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--atoms", help="comma-separated subset of atoms to build from (default: all)")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "levels").mkdir()
    atoms = load_atoms(ATOMS)
    if args.atoms:
        subset = args.atoms.split(",")
        missing = [a for a in subset if a not in atoms]
        if missing:
            parser.error(f"unknown atoms: {missing}")
        atoms = {a: atoms[a] for a in subset + ["press_button", "fiddle", "close_door"]}
    hints = {k: float(v) for k, v in (pair.split(":") for pair in args.hints.split(","))}
    if set(hints) - set(HINTS):
        parser.error(f"--hints takes weights for {HINTS}")
    keysets = {k: float(v) for k, v in (pair.split(":") for pair in args.keysets.split(","))}
    if set(keysets) - set(KEYSETS):
        parser.error(f"--keysets takes weights for {tuple(KEYSETS)}")
    rng = random.Random(args.seed)
    kept, seen, outcomes = [], set(), Counter()
    for attempt in range(args.attempts):
        if len(kept) == args.count:
            break
        level_id = f"gen-{args.seed}-{attempt:04d}"
        draft = Draft(atoms, rng, args.rooms, args.budget, args.container_rate, args.spare_rate, args.spread, args.reuse_rate,
                      keysets, args.code_rate, args.split_rate)
        graph = room_graph(rng, draft.rooms, args.branching, args.loops)
        if graph is None:
            outcomes["no_loop"] += 1
            continue
        data = draft.build(graph, args.door_rate, args.oneway_rate, args.trap_rate, args.distractors, args.decoys, hints,
                           args.remote_rate, level_id)
        path = args.output / "levels" / f"{level_id}.yaml"
        path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False))
        level = load_level(path, atoms)
        result = solve(level)
        if result.status != "solvable":
            outcomes[result.status] += 1
            path.unlink()
            continue
        if information.public(level, atoms, result.plan):
            outcomes["not_public"] += 1
            path.unlink()
            continue
        m = metrics.compute(World(level), result.plan)
        stats = graph_stats(data, result.plan)
        sig = signature(data, m)
        if not args.min_l <= m["L"] <= args.max_l or stats["visited"] < args.min_visited or sig in seen \
                or m["H"] < args.min_clues or m["E"] < args.min_chain:
            outcomes["out_of_range" if sig not in seen else "duplicate"] += 1
            path.unlink()
            continue
        traps = metrics.traps(World(level, knowledge=False), result.plan) if args.min_traps else None
        if args.min_traps and len(traps) < args.min_traps:
            outcomes["few_traps"] += 1
            path.unlink()
            continue
        seen.add(sig)
        outcomes["kept"] += 1
        info = information.compute(level, atoms)
        kept.append({"level": level_id, "steps": len(result.plan), **{k: m[k] for k in "LDWRHMEX"},
                     **({"traps": traps} if args.min_traps else {}),
                     "A": info["A"], "T": info["T"], "hints": info["hints"], **stats})
        print(f"{level_id}  steps={len(result.plan):>3}  " + "  ".join(f"{k}={m[k]}" for k in "LDWRHMEX")
              + f"  A={info['A']}  T={info['T']}  " + "  ".join(f"{k}={v}" for k, v in stats.items()))
    summary = {"args": {k: str(v) for k, v in vars(args).items()}, "outcomes": dict(outcomes), "levels": kept}
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"保留 {len(kept)} 关；尝试 {sum(outcomes.values())} 次：{dict(outcomes)}")


if __name__ == "__main__":
    main()
