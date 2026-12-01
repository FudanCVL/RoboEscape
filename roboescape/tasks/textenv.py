"""Text environment over a symbolic level: the interface used to screen levels, with or without physics behind it.

Each step the agent sees what the physical scene shows: its room, the visible objects (type, what a fixture or slot
looks like, the states a camera would show, item class, what a slot accepts, a door's sign as far as its ``hint``
allows, colour marks), the exits and what it carries. It acts with one command line:

    move <room>
    pick <object>
    <verb> <object> ... [<value> ...]

A verb names a motion (schema.VERBS: pull, turn, crank, put in, use, type a code ...), not a mechanism: which motion
works on which object, and what has to be done first, are for the agent to find out. A verb command names the objects
the motion handles (those the robot holds or stands next to), in any order, then the values it sets (a code, a
position). A command that matches no instance of the level, or whose preconditions fail, has no effect, with the same
reply either way. What a command uncovers (a code read off a clue) appears once, in that command's reply; the agent
has to remember it. The right code opens a keypad whether or not its clue was read, but a keypad jams for good after
KEYPAD_TRIES wrong codes.
"""

from roboescape.interface import KEYPAD_TRIES
from roboescape.scenes.procedural import lit, template
from roboescape.tasks import information
from roboescape.tasks.schema import VERBS, terms
from roboescape.tasks.solver import World, top_literals

# States a camera shows (lamps, doors and lids, filled sockets, a turned-up clue); powered and switched_on show nothing.
STATE_PREDICATES = ("closed", "locked", "open", "revealed", "filled", "pressed")
HIDDEN = ("active", "powered", "switched_on")
# What a fixture or slot looks like: its physical template (roboescape.scenes.procedural.template), as a camera shows it;
# a window clue's screen is lit from the start.
LOOKS = {"flip": "翻板", "crank": "摇柄", "dial": "旋钮表盘", "gearbox": "齿轮座", "outlet": "墙上的电源插座", "lever": "拉杆", "counter": "计数器",
         "laser_mirror": "可转动的镜面、光源和靶面", "uv_sheet": "墙上的纸片", "display": "屏幕", "reader": "带感应台的面板", "slider": "滑轨滑块", "viewpoint": "暗屏和地面停车标记",
         "unscrew": "用螺丝固定的面板", "clock": "挂钟", "scale": "弹簧秤台和读数屏", "fixture": "设备箱", "socket": "插座", "plate": "压力板",
         "board": "带三个形状凹槽的拼板", "pocket": "拼板上的形状凹槽"}


class TextEnv:
    def __init__(self, level, atoms):
        self.level, self.atoms = level, atoms
        self.world = World(level, knowledge=False)
        self.state = level.initial
        self.discovered = set(self.visible())
        self.marks = information.marks(level)
        self.wrong = {}   # keypad lock -> wrong codes typed
        commands = [self.command(("atom", i.id)) for i in level.instances]
        twice = {c for c in commands if commands.count(c) > 1}
        if twice:
            raise ValueError(f"{level.id}: one command would trigger several instances: {sorted(twice)}")

    def done(self):
        return self.world.holds(self.state, self.level.goal)

    def visible(self):
        here = self.world.robot_room(self.state)
        return [name for name in self.level.objects
                if self.world.room(self.state, name) == here and self.world.accessible(self.state, name)
                and ("holding", "robot", name) not in self.state]

    def local(self, kind):
        """Roles an atom's command names: objects the robot holds or must stand next to (a door it stands beside)."""
        lits = top_literals(self.atoms[kind].pre)
        return [role for role in self.atoms[kind].roles if any(l[0] in ("same_room", "holding", "beside_door")
                                                               and l[1] == "robot" and l[2] == role for l in lits if isinstance(l, list))]

    def inputs(self, kind):
        """Parameters a command gives: those the atom's preconditions use, not those it uncovers."""
        atom = self.atoms[kind]
        return [p for p in atom.params if p in set(terms(atom.pre))]

    def commands(self):
        """The command forms, the same for every level."""
        return ["move <房间>：走到相邻房间", "pick <物体>：拿起可搬动的物体", *VERBS.values()]

    def hint(self, name):
        obj = self.level.objects[name]
        if obj["hint"] == "none":
            return ""
        cues = sorted({self.atoms[i.atom].cue["zh"] for i in self.level.instances
                       if ("open", name) in i.add and self.atoms[i.atom].cue})
        return "或".join(cues) + (f"，色标 {obj['mark']}" if obj["hint"] == "marked" else "")

    def describe(self, name):
        obj = self.level.objects[name]
        look = LOOKS[template(self.level, name)] if obj["type"] in ("fixture", "slot") else None
        notes = [f"外观：{'亮着的屏幕' if lit(self.level, name) else look}"] if look else []
        notes += [p for p in STATE_PREDICATES if (p, name) in self.state]
        if "class" in obj:
            notes.append(f"类别 {obj['class']}")
        if "accepts" in obj:
            notes.append(f"接受类别 {obj['accepts']}")
        if obj["type"] == "lockable" and self.hint(name):
            notes.append("门牌：" + self.hint(name))
        if name in self.marks:
            notes.append(f"标记 {self.marks[name]}")
        return f"- {name}（{obj['type']}）" + (f"：{'，'.join(notes)}" if notes else "")

    def observe(self):
        here = self.world.robot_room(self.state)
        lines = [f"你在房间 {here}。", *map(self.describe, self.visible())]
        exits = [f"{b if a == here else a}" + (f"（经过 {via}{'，单向门：过去后回不来' if oneway else ''}）" if via else "")
                 for a, b, via, oneway in self.level.connections if here == a or (here == b and not oneway)]
        lines.append("出口：" + "、".join(exits))
        behind = [f"{via}（通往 {a}）" for a, b, via, oneway in self.level.connections if oneway and here == b]
        if behind:
            lines.append("身后的单向门（从这一侧打不开）：" + "、".join(behind))
        carried = sorted(n for n in self.level.objects if ("holding", "robot", n) in self.state)
        lines.append("携带：" + ("、".join(carried) if carried else "无"))
        return "\n".join(lines)

    def parse(self, command):
        """The solver actions a command may name (empty if none), or an error text."""
        words = command.split()
        if not words:
            return "空命令"
        verb, rest = words[0], words[1:]
        if verb == "move" and len(rest) == 1:
            return {("move", self.world.robot_room(self.state), rest[0])}
        if verb == "pick" and len(rest) == 1:
            return {("pick", rest[0])} if rest[0] in self.discovered else f"没见过 {rest[0]}"
        if verb not in VERBS:
            return f"无法解析：{command}"
        names = {w for w in rest if w in self.level.objects}
        values = [w for w in rest if w not in self.level.objects]
        unseen = sorted(names - self.discovered)
        if unseen:
            return f"没见过 {'、'.join(unseen)}"
        return {("atom", i.id) for i in self.level.instances if self.atoms[i.atom].verb == verb
                and {o for r, o in i.bind if r in self.local(i.atom)} == names
                and [dict(i.params)[p] for p in self.inputs(i.atom)] == values}

    def command(self, action):
        """The command for a solver action, as an agent seeing only this interface would write it."""
        if action[0] == "move":
            return f"move {action[2]}"
        if action[0] == "pick":
            return f"pick {action[1]}"
        inst = self.world.instances[action[1]]
        return " ".join([self.atoms[inst.atom].verb] + [o for r, o in inst.bind if r in self.local(inst.atom)]
                        + [v for p, v in inst.params if p in self.inputs(inst.atom)])

    def attempt(self, command):
        """The legal solver action a command names, or the reply refusing it. A code that opens nothing on a keypad the
        robot stands at counts towards jamming that keypad."""
        action = self.parse(command.strip())
        if isinstance(action, str):
            return action
        words = command.split()
        if words[0] == "输入":
            locks = [o for o in words[1:] if o in self.level.objects]
            keypads = [i for i in self.level.instances if self.atoms[i.atom].verb == "输入"
                       and {o for r, o in i.bind if r in self.local(i.atom)} == set(locks)]
            if any(self.wrong.get(lock, 0) >= KEYPAD_TRIES for lock in locks):
                return "密码锁已锁死"
            here = self.world.robot_room(self.state)
            if keypads and not action and all(self.world.room(self.state, lock) == here for lock in locks):
                for lock in locks:
                    self.wrong[lock] = self.wrong.get(lock, 0) + 1
        return next((label for label, _ in self.world.successors(self.state) if label in action), "没有效果")

    def apply(self, label):
        """Take the legal solver action ``label``; the reply lists what the robot sees change."""
        before = self.state
        self.state = next(new for action, new in self.world.successors(self.state) if action == label)
        here = set(self.visible()) | {n for n in self.level.objects if ("holding", "robot", n) in self.state}
        changes = sorted(f"看到 {f[1]}" if f[0] == "exposed" else " ".join(f) for f in self.state - before
                         if f[0] == "exposed" or f[0] not in HIDDEN and (f[1] in here or f[-1] in here))
        self.discovered |= set(self.visible())
        return "成功" + (f"：{'；'.join(changes)}" if changes else "")

    def step(self, command):
        """Apply a command; returns a one-line outcome ("成功…" when it changed the state)."""
        label = self.attempt(command)
        return label if isinstance(label, str) else self.apply(label)
