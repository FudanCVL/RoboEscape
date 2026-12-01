"""Atom and level definitions loaded from YAML, with binding checks at load time.

An atom's optional ``while`` condition limits its effects to while it holds: once it fails,
the effects are undone (added facts removed, deleted facts restored).

A slot ``accepts`` a class: every portable object of that ``class`` fits it. A lockable's
``hint`` says what its obstacle shows: ``none``, its requirement ``type`` (which kind of
mechanism opens it) or ``marked`` (the type plus a ``mark`` colour shared with the objects
that open it). ``mount: remote`` puts a door's keypad or lever away from the doorway.

An atom's ``verb`` is the generic action command that triggers it (one of VERBS): agents name the motion and the
objects they handle, not the mechanism, so how each mechanism works is theirs to find out.

An atom gives exactly one of ``physical`` (how the Isaac pipeline builds it) or ``unsupported`` (why it cannot
be built physically); unsupported atoms are left out of physical levels (scripts.make_levels).

A condition is a literal ``[pred, term, ...]`` or a dict ``{all: [...]}``,
``{any: [...]}`` or ``{not: cond}``. Atom terms are role names, parameter names
or ``robot``; grounding replaces them with object names and parameter values.
"""

from dataclasses import dataclass
from pathlib import Path

import yaml

ATOM_KEYS = {"name", "description", "verb", "cue", "objects", "params", "pre", "effects", "while", "evidence", "physical",
             "family", "status", "claim", "unsupported", "difficulty", "knobs"}
STATUSES = ("faithful", "proxy")   # the physical trigger is the cause the description names / a stand-in, see claim
OBJECT_KEYS = {"type", "at", "state", "portable", "accepts", "class", "hint", "mark", "mount", "link"}
HINTS = ("none", "type", "marked")
# Generic action commands, each with the usage line agents are shown: <物品> is something carried, [值] a value to set.
VERBS = {"拉开": "拉开 <物体>：拉开抽屉或柜门", "按": "按 <物体>：按下按钮", "关门": "关门 <物体>：按门边的关门按钮",
         "拉": "拉 <物体> [值]：拉动拉杆、把手、开关或书", "推": "推 <物体> [值]：推动滑块、配重或拨杆",
         "抬": "抬 <物体>：抬起挡住门的横梁", "开": "开 <物体>：打开门或装置",
         "转": "转 <物体> [值 ...]：转动旋钮、转筒、阀门、镜子、货架或接头", "摇": "摇 <物体> [值]：摇动摇柄、绞盘或手柄",
         "翻": "翻 <物体> [值]：翻开翻板或资料册", "看": "看 <物体>：凑近查看", "站到": "站到 <物体> [值]：把底盘停到地面标记上",
         "放入": "放入 <物品> <物体>：把携带的物品放进插槽、底座或板上", "取出": "取出 <物体>：取出插槽里的物品",
         "用": "用 <物品> <物体> [值]：拿携带的物品作用于某物", "输入": "输入 <物体> <密码>：在密码锁上输入密码"}


@dataclass(frozen=True)
class Atom:
    name: str
    description: str
    verb: str
    roles: dict
    params: tuple
    pre: object
    add: tuple
    delete: tuple
    hold: object        # ``while`` condition, or None
    evidence: dict | None
    physical: str | None       # how the Isaac pipeline builds it; exactly one of physical and unsupported is given
    unsupported: str | None    # why it cannot be built physically; such atoms are left out of physical levels
    cue: dict | None    # {zh, en}: the mechanism a lockable it opens shows as its hint
    family: str | None  # the physical mechanism family it is built on (counted instead of atom names)
    status: str | None  # one of STATUSES
    claim: str | None   # for a proxy: what its physical trigger actually requires


@dataclass(frozen=True)
class Instance:
    id: str
    atom: str
    pre: object
    add: tuple
    delete: tuple
    hold: object
    evidence: str | None
    bind: tuple = ()    # (role, object) pairs
    params: tuple = ()  # (name, value) pairs


@dataclass(frozen=True)
class Level:
    id: str
    rooms: tuple
    layout: dict       # room -> (column, row) on the floor grid
    connections: tuple
    objects: dict
    instances: tuple
    initial: frozenset
    static: frozenset
    goal: object
    fragments: dict    # code -> the pieces clues show (each with the other positions blanked); the code is known once all are
    staging: dict      # room -> how a language model staged it for the physical scene (scripts.stage_levels); none before


def terms(cond):
    if isinstance(cond, dict):
        (op, body), = cond.items()
        for child in (body if op in ("all", "any") else [body]):
            yield from terms(child)
    else:
        yield from cond[1:]


def ground(cond, sub):
    if isinstance(cond, dict):
        (op, body), = cond.items()
        if op == "not":
            return {"not": ground(body, sub)}
        return {op: [ground(child, sub) for child in body]}
    return (cond[0], *(sub.get(term, term) for term in cond[1:]))


def _check_cond(cond, where):
    if isinstance(cond, dict):
        if len(cond) != 1 or next(iter(cond)) not in ("all", "any", "not"):
            raise ValueError(f"{where}: condition must be a literal or one of all/any/not, got {cond}")
        (op, body), = cond.items()
        for child in (body if op in ("all", "any") else [body]):
            _check_cond(child, where)
    elif not (isinstance(cond, list) and len(cond) >= 2 and all(isinstance(t, str) for t in cond)):
        raise ValueError(f"{where}: literal must be [pred, term, ...] of strings, got {cond!r}")


def load_atom(path):
    data = yaml.safe_load(Path(path).read_text())
    unknown = set(data) - ATOM_KEYS
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
    if data["name"] != Path(path).stem:
        raise ValueError(f"{path}: name {data['name']!r} must match the file name")
    roles = data["objects"]
    params = tuple(data.get("params") or ())
    effects = data["effects"]
    known = set(roles) | set(params) | {"robot"}
    _check_cond(data["pre"], f"{path} pre")
    hold = data.get("while")
    if hold is not None:
        _check_cond(hold, f"{path} while")
    literals = [*effects.get("add", []), *effects.get("delete", [])]
    for lit in literals:
        _check_cond(lit, f"{path} effects")
    bad = {t for t in [*terms(data["pre"]), *(terms(hold) if hold is not None else []),
                       *(t for lit in literals for t in lit[1:])] if t not in known}
    if bad:
        raise ValueError(f"{path}: undeclared terms {sorted(bad)}; declare them under objects or params")
    if data["verb"] not in VERBS:
        raise ValueError(f"{path}: verb {data['verb']!r} must be one of {list(VERBS)}")
    if (data.get("physical") is None) == (data.get("unsupported") is None):
        raise ValueError(f"{path}: give exactly one of physical (its implementation) or unsupported (why it cannot be built)")
    if data.get("physical") is not None and (data.get("family") is None or data.get("status") not in STATUSES
                                              or (data["status"] == "proxy") != (data.get("claim") is not None)):
        raise ValueError(f"{path}: a physical atom gives its family and a status in {STATUSES}, and a claim exactly when a proxy")
    evidence = data.get("evidence")
    if evidence and (evidence["object"] not in roles or evidence["content"] not in params):
        raise ValueError(f"{path}: evidence must name a role and a param")
    return Atom(data["name"], data["description"], data["verb"], roles, params, data["pre"],
                tuple(tuple(l) for l in effects.get("add", [])),
                tuple(tuple(l) for l in effects.get("delete", [])), hold,
                evidence, data.get("physical"), data.get("unsupported"), data.get("cue"), data.get("family"),
                data.get("status"), data.get("claim"))


def load_atoms(directory):
    return {atom.name: atom for atom in map(load_atom, sorted(Path(directory).glob("*.yaml")))}


def room_of(objects, name):
    seen = []
    while name in objects:
        if name in seen:
            raise ValueError(f"containment cycle: {' -> '.join(seen + [name])}")
        seen.append(name)
        name = objects[name]["at"]
    return name


def passable(connections, start, without):
    """Rooms reachable from ``start`` along connections (one-way ones forwards only, ``without`` left out), locks
    ignored."""
    seen, todo = {start}, [start]
    while todo:
        room = todo.pop()
        for a, b, _, oneway in connections:
            for src, dst in ((a, b),) if oneway else ((a, b), (b, a)):
                if src == room and dst not in seen and (a, b) != without:
                    seen.add(dst)
                    todo.append(dst)
    return seen


def load_level(path, atoms):
    data = yaml.safe_load(Path(path).read_text())
    rooms = tuple(data["rooms"])
    objects = data["objects"]
    for name, obj in objects.items():
        unknown = set(obj) - OBJECT_KEYS
        if unknown:
            raise ValueError(f"{path}: object {name} has unknown keys {sorted(unknown)}")
        if obj["at"] not in rooms and obj["at"] not in objects:
            raise ValueError(f"{path}: object {name} is at {obj['at']!r}, which is neither a room nor an object")
        if "accepts" in obj and not any(o.get("class") == obj["accepts"] for o in objects.values()):
            raise ValueError(f"{path}: object {name} accepts class {obj['accepts']!r}, which no object has")
        if obj["type"] == "lockable" and (obj.get("hint") not in HINTS or (obj["hint"] == "marked") != ("mark" in obj)):
            raise ValueError(f"{path}: lockable {name} needs a hint in {HINTS}, and a mark exactly when marked")
        room_of(objects, name)

    connections = []
    for c in data["connections"]:
        if c["from"] not in rooms or c["to"] not in rooms:
            raise ValueError(f"{path}: connection {c} uses an unknown room")
        if c["via"] is not None and c["via"] not in objects:
            raise ValueError(f"{path}: connection {c} goes through unknown door {c['via']!r}")
        connections.append((c["from"], c["to"], c["via"], bool(c.get("oneway", False))))
    layout = {room: tuple(cell) for room, cell in data["layout"].items()}
    if set(layout) != set(rooms) or len(set(layout.values())) != len(rooms):
        raise ValueError(f"{path}: layout must give every room its own grid cell")
    for a, b, _, _ in connections:
        if abs(layout[a][0] - layout[b][0]) + abs(layout[a][1] - layout[b][1]) != 1:
            raise ValueError(f"{path}: connected rooms {a} and {b} are not grid neighbours")
    for a, b, via, oneway in connections:   # the rules tell the agent a one-way door never leads into a dead end
        if oneway and "outside" not in passable(connections, b, (a, b)):
            raise ValueError(f"{path}: one-way door {via} ({a} -> {b}) leads into a dead end")

    initial = {tuple(f) for f in data["initial"]}
    static = set()
    for name, obj in objects.items():
        initial.add(("at", name, obj["at"]))
        states = obj.get("state", [])
        for s in [states] if isinstance(states, str) else states:
            initial.add((s, name))
        if obj.get("portable"):
            static.add(("portable", name))
        if "accepts" in obj:
            static |= {("accepts", name, item) for item, o in objects.items() if o.get("class") == obj["accepts"]}
    robot_rooms = [f[2] for f in initial if f[:2] == ("in", "robot")]
    if len(robot_rooms) != 1 or robot_rooms[0] not in rooms:
        raise ValueError(f"{path}: initial must place the robot in exactly one known room")

    instances = []
    for inst in data["instances"]:
        where = f"{path}: instance {inst['id']}"
        if inst["atom"] not in atoms:
            raise ValueError(f"{where}: unknown atom {inst['atom']!r}")
        atom = atoms[inst["atom"]]
        bind, params = inst.get("bind", {}), inst.get("params", {})
        if any(not isinstance(v, str) for v in params.values()):   # YAML reads 39_ as 39 and 0415 as 269: quote them
            raise ValueError(f"{where}: params {params} must all be quoted strings")
        if set(bind) != set(atom.roles):
            raise ValueError(f"{where}: bind {sorted(bind)} must cover exactly the roles {sorted(atom.roles)}")
        if set(params) != set(atom.params):
            raise ValueError(f"{where}: params {sorted(params)} must be exactly {sorted(atom.params)}")
        for role, kind in atom.roles.items():
            obj = bind[role]
            if obj not in objects:
                raise ValueError(f"{where}: role {role} bound to unknown object {obj!r}")
            if kind != "any" and objects[obj]["type"] != kind:
                raise ValueError(f"{where}: role {role} needs type {kind}, {obj} is {objects[obj]['type']}")
        sub = {**bind, **params}
        evidence = atom.evidence and bind[atom.evidence["object"]]
        instances.append(Instance(inst["id"], atom.name, ground(atom.pre, sub),
                                  tuple(ground(l, sub) for l in atom.add),
                                  tuple(ground(l, sub) for l in atom.delete),
                                  None if atom.hold is None else ground(atom.hold, sub), evidence,
                                  tuple(bind.items()), tuple(params.items())))
    ids = [i.id for i in instances]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate instance ids")
    for name, obj in objects.items():
        if obj["type"] == "lockable" and obj["hint"] != "none" and not any(
                ("open", name) in i.add and atoms[i.atom].cue for i in instances):
            raise ValueError(f"{path}: lockable {name} has hint {obj['hint']} but no opening atom with a cue")
    _check_cond(data["goal"], f"{path} goal")
    fragments = data.get("fragments", {})
    if any(not isinstance(v, str) for code, pieces in fragments.items() for v in [code, *pieces]):
        raise ValueError(f"{path}: fragments {fragments} must all be quoted strings")
    for code, pieces in fragments.items():   # each piece shows some positions of the code and blanks the rest with _
        shown = [{i for i, c in enumerate(piece) if c != "_"} for piece in pieces]
        if (any(len(piece) != len(code) or any(piece[i] != code[i] for i in pos) for piece, pos in zip(pieces, shown))
                or set().union(*shown) != set(range(len(code)))):
            raise ValueError(f"{path}: fragments {pieces} do not overlay to the code {code!r}")
    fragments = {code: tuple(pieces) for code, pieces in fragments.items()}
    return Level(data["id"], rooms, layout, tuple(connections), objects, tuple(instances),
                 frozenset(initial), frozenset(static), ground(data["goal"], {}), fragments, data.get("staging", {}))
