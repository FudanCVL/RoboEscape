"""Couple a physical scene to its symbolic level.

Observed facts (container open, slot filled, button pressed, panel revealed, robot
room, carried objects, object locations) come from the physics sample through the
parts. Granted facts (lockable open, exposed information, powered devices) are
added when an atom instance's symbolic preconditions hold *and* its physical
trigger happened, e.g. the key reached the keyhole or the code was typed. Exposed information is not a
precondition here (World(knowledge=False)): a keypad opens on the right code whether or not its clue was seen. Granting
``open`` on a lockable frees its hinge; the robot still has to swing it. Granting ``locked``
(close_door) swings a door shut and latches it. A level counts as solved only if the robot never changed rooms
except through an unlocked door or open passage, one-way ones forwards only: squeezing past a door relocking or shutting
behind it is a bypass.
"""

from collections import Counter

from roboescape.interface import KEYPAD_TRIES
from roboescape.mechanisms import parts as P
from roboescape.mechanisms import unscrew as U
from roboescape.scenes.procedural import CONTROLS, ROOM_X, ROOM_Y
from roboescape.tasks.solver import World

OBSERVED = {"closed", "open", "filled", "pressed", "revealed", "at", "in", "holding"}
SCREENS = {"display", "reader", "counter", "viewpoint", "scale"}   # their ``revealed`` (and a screwed panel's ``open``) is granted
# Physical trigger per atom, by the role of the part acted on.
PRESENTED = {"key_unlock": ("key", "target"), "magnet_unlock": ("magnet", "target"),
             "apply_reveal": ("tool", "surface"), "scan_reveal": ("item", "scanner"), "slide_reveal": ("slide", "scope"),
             "filter_reveal": ("filter", "card"), "overlay_reveal": ("sheet", "board"), "stencil_reveal": ("stencil", "wall"),
             "pour_reveal": ("can", "panel"),
             "shadow_reveal": ("block", "stage")}
TURNED = {"dial_reveal": "dial", "gauge_reveal": "valve", "drum_reveal": "drum", "set_knob": "knob", "flip_reveal": "plate",
          "fiddle": "device", "pipe_power": "manifold", "periscope_reveal": "periscope", "laser_reveal": "mirror",
          "rack_count": "rack", "binder_reveal": "binder"}
PULLED = {"remote_switch": "switch", "shift_open": "lever", "lever_unlock": None, "bookcase_door": None, "remove_bar": None,
          "latch_lever": None}
CRANKED = {"crank_power": "crank", "ratchet_open": "handle", "winch_door": None}   # None: the instance's own control
SLID = {"slider_power": "track", "balance_open": "beam"}
SHUT = 2.0   # degrees: a relocked leaf within this of its frame is latched
GRANTED = {"plate_door", "powered_door", "powered_lift", "window_clue", "receipt_reveal", "terminal_reveal", "powered_window",
           "clock_reveal", "board_unlock"}


class Bridge:
    def __init__(self, level, scene):
        self.level, self.scene = level, scene
        self.world = World(level, knowledge=False)
        self.granted = set()
        self.locked = {f[1] for f in level.initial if f[0] == "locked"}
        self.fired = []
        self.lit_sheets = set()
        self.unscrew = {inst.id: U.State(self.scene.parts[dict(inst.bind)["panel"]], dict(inst.bind)["tool"])
                        for inst in level.instances if inst.atom == "unscrew_reveal"}
        self.entries = {}     # keypad instance -> indices of the keys entered since its last reset
        self.wrong = Counter()   # keypad instance -> wrong codes entered
        self.closing = set()   # relocked leaves swinging shut, latched once closed
        self.room = next(f[2] for f in level.initial if f[:2] == ("in", "robot"))
        self.bypass = []   # (from, to, time step) of every passage not through an unlocked door: the level is then not solved
        self.steps = 0

    def room_of(self, position):
        x, y = position[:2]
        return next(room for room, (x0, y0) in self.scene.rooms.items()
                    if x0 - 0.1 <= x <= x0 + ROOM_X + 0.1 and y0 - 0.1 <= y <= y0 + ROOM_Y + 0.1)

    def observe(self, sample):
        """Symbolic state for a sample: robot room, carried items, part facts, item locations."""
        state = {("in", "robot", self.room_of(sample["robot"]))}
        state |= {("holding", "robot", n) for n in sample["carried"]}
        state |= {("revealed", sheet) for sheet in sample["lit_sheets"]}
        seated = set()
        for name, part in self.scene.parts.items():
            facts = part.facts(sample)
            state |= facts
            seated |= {f[1] for f in facts if f[0] == "at"}
        for name, kind in self.scene.kinds.items():
            if kind == "portable" and name not in sample["carried"] and name not in seated:
                state.add(("at", name, self._container_or_room(name, sample)))
            elif kind != "portable":
                state.add(("at", name, next(f[2] for f in self.level.initial if f[:2] == ("at", name))))
            if (kind == "drawer" or self.level.objects[name]["type"] == "container" or ("closed", name) in self.level.initial) \
                    and ("open", name) not in state | self.granted:
                state.add(("closed", name))
        state |= {("locked", n) for n in self.locked}
        return frozenset(state | self.granted)

    def _container_or_room(self, name, sample):
        pos = sample["bodies"][P._body(name)]
        for box, kind in self.scene.kinds.items():
            if kind in ("drawer", "cabinet"):
                seat = self.scene.parts[box].seat
                if abs(pos[0] - seat[0]) < 0.25 and abs(pos[1] - seat[1]) < 0.25 and pos[2] < seat[2] + 0.5:
                    return box
        return self.room_of(pos)

    def part(self, inst, role):
        """The part an instance acts on: the object bound to ``role``, or with no role its own control."""
        return self.scene.parts[dict(inst.bind)[role] if role else f"{inst.id}:{CONTROLS[inst.atom][0]}"]

    def triggered(self, inst, sample, state):
        atom = inst.atom
        if atom == "unscrew_reveal":
            screw = self.unscrew[inst.id]
            if not screw.released and screw.update(sample):
                screw.released = True
                screw.part.unlock()
            return screw.released and sample["joints"][screw.part.joint] >= P.DOOR_OPEN
        if atom == "laser_reveal":
            return inst.id in sample["laser_hits"]
        if atom == "uv_reveal":
            return dict(inst.bind)["sheet"] in sample["lit_sheets"]
        if atom == "weigh_reveal":
            return self.part(inst, "scale").correct(sample)
        if atom in PRESENTED:
            held, target = PRESENTED[atom]
            reach = P.CARD_REACH if atom == "key_unlock" else P.KEY_REACH
            return P._near(sample["bodies"][P._body(dict(inst.bind)[held])], self.part(inst, target).point, reach)
        if atom in TURNED:
            return ("revealed", dict(inst.bind)[TURNED[atom]]) in state
        if atom in PULLED:
            return abs(sample["joints"][self.part(inst, PULLED[atom]).joint]) >= P.LEVER_PULLED   # a bar lifts to negative angles
        if atom in CRANKED:
            return sample["turns"].get(self.part(inst, CRANKED[atom]).joint, 0.0) >= P.CRANK_TURNS
        if atom in SLID:
            part = self.part(inst, SLID[atom])
            return sample["joints"][part.joint] >= P.SLIDER_SET * part.travel
        if atom == "parallax_reveal":
            return P._near(sample["robot"][:2], self.part(inst, "mark").seat[:2], P.VIEW_REACH)
        if atom == "close_door":   # either of its door-closer buttons
            return any(part.root in sample["pressed"] for key, part in self.scene.parts.items()
                       if key.startswith(inst.id + ":button:"))
        if atom == "count_reveal":
            return ("pressed", dict(inst.bind)["counter"]) in state
        if atom == "gear_power":
            bind = dict(inst.bind)
            return P._seated(sample["bodies"][P._body(bind["gear"])], self.scene.parts[bind["device"]].seat)
        if atom == "plug_power":
            return self.part(inst, "outlet").retained
        if atom == "interlock_open":   # the other door is relocked and has latched shut, not just swung under 60 degrees
            other = dict(inst.bind)["other"]
            return other in self.locked and other not in self.closing
        if atom == "keypad_open":
            keys = self.scene.parts[f"{inst.id}:keypad"].keys
            return "".join(keys[k][0] for k in self.entries.get(inst.id, [])) == _code(inst)
        return atom in GRANTED   # GRANTED: the precondition itself is the physical event (plate loaded, device powered,
        # screen in view); the rest (drawer_open, insert_item, press_button) are observed only

    def press(self, button_root):
        """A keypad key's press edge (the simulator calls this): a glyph key joins the entry and lights up until the
        entry is as long as the code, after which only RESET (clearing entry and lights) is taken. A full entry that is
        not the code counts as a wrong code; after KEYPAD_TRIES of them the keypad jams and takes no key again. A
        level's own button (not a door-closer) lights up and stays lit, so a press can be told from a near miss."""
        for name, part in self.scene.parts.items():
            if part.kind == "button" and ":" not in name and part.root == button_root:
                part.glow()
            if name.endswith(":keypad") and button_root.startswith(part.root + "Key"):
                inst = next(i for i in self.level.instances if i.id == name.split(":")[0])
                if self.wrong[inst.id] >= KEYPAD_TRIES:
                    continue
                key = int(button_root[len(part.root + "Key"):])
                entry = self.entries.setdefault(inst.id, [])
                code = _code(inst)
                if part.keys[key][0] == P.RESET:
                    for k in entry:
                        part.light(k, False)
                    entry.clear()
                elif len(entry) < len(code):
                    entry.append(key)
                    part.light(key, True)
                    if len(entry) == len(code) and "".join(part.keys[k][0] for k in entry) != code:
                        self.wrong[inst.id] += 1
                part.show_entry(entry)
                if self.wrong[inst.id] >= KEYPAD_TRIES:
                    part.jam()

    def step(self, sample):
        """Grant effects of every newly triggered atom; returns the symbolic state after granting."""
        self.steps += 1
        # The acquired clue stays known; its ink is visible only under the torch.
        lit = sample["lit_sheets"]
        for name in lit - self.lit_sheets:
            self.scene.parts[name].show()
        for name in self.lit_sheets - lit:
            self.scene.parts[name].hide()
        self.lit_sheets = lit
        room = self.room_of(sample["robot"])
        if room != self.room:
            if not any((a, b) == (self.room, room) or (b, a) == (self.room, room) and not oneway
                       for a, b, via, oneway in self.level.connections if via not in self.locked):
                self.bypass.append((self.room, room, self.steps))
            self.room = room
        state = self.observe(sample)
        for inst in self.level.instances:
            # an instance with a while condition is undone once it fails (the solver's settle)
            if inst.hold is not None and inst.id in self.fired and not self.world.holds(state, inst.hold):
                self.fired.remove(inst.id)
                for fact in inst.add:
                    if fact[0] == "open" and self.scene.kinds[fact[1]] in ("door", "cabinet", "unscrew"):
                        self.locked.add(fact[1])
                        self.scene.parts[fact[1]].lock()
                        self.closing.add(fact[1])
                    else:
                        self.granted.discard(fact)
        for door in list(self.closing):
            if abs(sample["joints"][self.scene.parts[door].joint]) < SHUT:
                self.scene.parts[door].latch()
                self.closing.discard(door)
        state = self.observe(sample)
        for inst in self.level.instances:
            if inst.id in self.fired:
                continue
            released = inst.id in self.unscrew and self.unscrew[inst.id].released
            if not released and not self.world.holds(state, inst.pre):
                if inst.id in self.unscrew:
                    # A newly held blade starts a fresh stroke after release or transport.
                    self.unscrew[inst.id].previous = None
                continue
            if not self.triggered(inst, sample, state):
                continue
            self.fired.append(inst.id)
            for fact in inst.add:
                kind = self.scene.kinds.get(fact[1])
                if fact[0] == "revealed" and kind == "flip":
                    self.scene.parts[fact[1]].catch()
                if fact[0] == "revealed" and kind == "laser_mirror":
                    self.scene.parts[fact[1]].show()
                    self.granted.add(fact)
                    continue
                if fact[0] in OBSERVED and not (fact[0] == "open" and kind in ("door", "cabinet", "unscrew")) \
                        and not (fact[0] in ("revealed", "open") and (kind in SCREENS or kind == "unscrew")):
                    continue
                if fact[0] == "revealed":
                    self.scene.parts[fact[1]].show()
                if fact[0] == "open" and kind in ("door", "cabinet", "unscrew"):
                    self.locked.discard(fact[1])
                    self.closing.discard(fact[1])
                    if kind != "unscrew":
                        self.scene.parts[fact[1]].unlock()
                elif fact[0] == "locked":   # close_door: the leaf swings shut and latches; what opened it may fire again
                    self.locked.add(fact[1])
                    self.scene.parts[fact[1]].lock()
                    self.closing.add(fact[1])
                    self.fired = [i for i in self.fired if ("open", fact[1]) not in self.world.instances[i].add]
                else:
                    self.granted.add(fact)
            state = self.observe(sample)
        return state

    def solved(self, state):
        return not self.bypass and self.world.holds(state, self.level.goal)


def _code(inst):
    """The code a keypad_open instance needs: the content its precondition has exposed."""
    return next(f[1] for f in inst.pre["all"] if f[0] == "exposed")
