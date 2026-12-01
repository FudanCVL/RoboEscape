"""Exhaustive symbolic search over a level, with an explanation when no plan exists.

Built-in robot actions are ``move`` (between connected rooms, through an open
door; a ``oneway`` connection only allows from -> to; a door is unlocked only
from the room it belongs to, where its keypad, lever or reader is mounted, while
``beside_door`` holds on either side of it) and ``pick`` (put an
accessible portable object into the robot's carry; v0 carry capacity is
unlimited). Items installed in a slot are taken out only by an atom such as
``remove_item``. A code split into pieces (``Level.fragments``) counts as exposed once every piece is. Everything else is an atom instance. An instance with a ``while``
condition marks itself ``active`` when it fires; after every action, an active
instance whose condition fails is undone (see ``settle``).
"""

from collections import deque
from dataclasses import dataclass, field


def fmt(lit):
    if isinstance(lit, dict):
        (op, body), = lit.items()
        if op == "not":
            return f"not {fmt(body)}"
        return f"{op}(" + ", ".join(fmt(c) for c in body) + ")"
    return f"{lit[0]}({', '.join(lit[1:])})"


def top_literals(cond):
    if isinstance(cond, dict) and "all" in cond:
        return list(cond["all"])
    return [cond]


class World:
    def __init__(self, level, knowledge=True):
        """knowledge=True is the planner's model: an atom whose precondition names exposed information waits until it
        has been uncovered, so plans only type codes they have seen. knowledge=False is the world's own rule (text and
        physical environments): a lock checks only its input, and what the agent has seen is left to trace analysis."""
        self.level = level
        self.knowledge = knowledge
        self.static = level.static
        self.instances = {i.id: i for i in level.instances}

    def robot_room(self, state):
        return next(f[2] for f in state if f[:2] == ("in", "robot"))

    def location(self, state, name):
        if ("holding", "robot", name) in state:
            return "robot"
        return next((f[2] for f in state if f[0] == "at" and f[1] == name), None)

    def chain(self, state, name):
        """Containers between an object and its room, innermost first."""
        out = []
        loc = self.location(state, name)
        while loc in self.level.objects:
            out.append(loc)
            loc = self.location(state, loc)
        return out

    def room(self, state, name):
        if name == "robot":
            return self.robot_room(state)
        loc = self.location(state, name)
        while loc in self.level.objects:
            loc = self.location(state, loc)
        return self.robot_room(state) if loc == "robot" else loc


    def accessible(self, state, name):
        return all(("closed", c) not in state and ("locked", c) not in state for c in self.chain(state, name))

    def holds(self, state, cond):
        if isinstance(cond, dict):
            (op, body), = cond.items()
            if op == "all":
                return all(self.holds(state, c) for c in body)
            if op == "any":
                return any(self.holds(state, c) for c in body)
            return not self.holds(state, body)
        if cond[0] == "same_room":
            return self.room(state, cond[1]) == self.room(state, cond[2])
        if cond[0] == "beside_door":
            return any(via == cond[2] and self.robot_room(state) in (a, b) for a, b, via, _ in self.level.connections)
        if cond[0] == "accessible":
            return self.accessible(state, cond[1])
        if cond[0] == "exposed" and not self.knowledge:
            return True
        if cond[0] == "exposed" and cond[1] in self.level.fragments:
            return all(("exposed", piece) in state for piece in self.level.fragments[cond[1]])
        return cond in state or cond in self.static

    def support(self, state, cond):
        """Facts that make a satisfied condition true; used to trace dependencies."""
        if isinstance(cond, dict):
            (op, body), = cond.items()
            if op == "all":
                return [f for c in body for f in self.support(state, c)]
            if op == "any":
                return self.support(state, next(c for c in body if self.holds(state, c)))
            return []
        if cond[0] in ("same_room", "beside_door"):
            return [("in", "robot", self.robot_room(state))]
        if cond[0] == "accessible":
            return [("open", c) for c in self.chain(state, cond[1]) if ("open", c) in state]
        if cond[0] == "exposed" and cond[1] in self.level.fragments:
            return [("exposed", piece) for piece in self.level.fragments[cond[1]] if ("exposed", piece) in state]
        return [cond] if cond in state else []

    def settle(self, state):
        """Undo every active instance whose ``while`` condition no longer holds."""
        for inst in self.level.instances:
            if ("active", inst.id) in state and not self.holds(state, inst.hold):
                state = state - set(inst.add) - {("active", inst.id)} | set(inst.delete)
        return state

    def successors(self, state):
        for action, new in self._successors(state):
            yield action, self.settle(new)

    def _successors(self, state):
        here = self.robot_room(state)
        for a, b, via, oneway in self.level.connections:
            for src, dst in ((a, b),) if oneway else ((a, b), (b, a)):
                if src == here and (via is None or ("open", via) in state):
                    yield ("move", src, dst), state - {("in", "robot", src)} | {("in", "robot", dst)}
        for name in self.level.objects:
            if ("portable", name) in self.static and ("holding", "robot", name) not in state:
                loc = self.location(state, name)
                installed = self.level.objects.get(loc, {}).get("type") == "slot"
                if (loc is not None and not installed and self.room(state, name) == here
                        and self.accessible(state, name)):
                    yield ("pick", name), state - {("at", name, loc)} | {("holding", "robot", name)}
        for inst in self.level.instances:
            if self.holds(state, inst.pre):
                new = state - set(inst.delete) | set(inst.add) | ({("active", inst.id)} if inst.hold else set())
                if new != state:
                    yield ("atom", inst.id), new

    def needs(self, state, action):
        if action[0] == "move":
            via = next(v for a, b, v, _ in self.level.connections if {a, b} == {action[1], action[2]})
            return [("open", via)] if via else []
        if action[0] == "pick":
            name = action[1]
            return [("at", name, self.location(state, name)), ("in", "robot", self.robot_room(state)),
                    *(("open", c) for c in self.chain(state, name) if ("open", c) in state)]
        return self.support(state, self.instances[action[1]].pre)


@dataclass
class Result:
    status: str
    plan: list = field(default_factory=list)
    explored: int = 0
    explanation: list = field(default_factory=list)


def solve(level, limit=500_000):
    world = World(level)
    start = level.initial
    parent = {start: None}
    queue = deque([start])
    seen_facts = set(start) | set(level.static)
    ever_true = {i.id: set() for i in level.instances}
    goal_true = set()
    goal_lits = top_literals(level.goal)
    while queue:
        state = queue.popleft()
        seen_facts |= state
        for k, lit in enumerate(goal_lits):
            if k not in goal_true and world.holds(state, lit):
                goal_true.add(k)
        if world.holds(state, level.goal):
            plan = []
            while parent[state] is not None:
                state, action = parent[state]
                plan.append(action)
            return Result("solvable", plan[::-1], len(parent))
        for inst in level.instances:
            for k, lit in enumerate(top_literals(inst.pre)):
                if k not in ever_true[inst.id] and world.holds(state, lit):
                    ever_true[inst.id].add(k)
        for action, new in world.successors(state):
            if new not in parent:
                if len(parent) >= limit:
                    return Result("unknown", explored=len(parent),
                                  explanation=[f"搜索超过 {limit} 个状态仍未结束，不能判定可解或不可解"])
                parent[new] = (state, action)
                queue.append(new)
    lines = []
    explainer = _Explainer(world, seen_facts, ever_true, lines)
    for k, lit in enumerate(goal_lits):
        if k not in goal_true:
            explainer.explain(lit, 1, [])
    if not lines:
        lines.append("目标的每一项单独都能达成，但不能同时成立")
    return Result("unsolvable", explored=len(parent), explanation=["目标 " + fmt(level.goal) + " 无法达成："] + lines)


class _Explainer:
    def __init__(self, world, seen_facts, ever_true, lines):
        self.world, self.seen, self.ever_true, self.lines = world, seen_facts, ever_true, lines
        self.done, self.active = set(), {}
        self.initial = world.level.initial

    def say(self, depth, text):
        self.lines.append("  " * depth + text)

    def explain(self, lit, depth, stack):
        if isinstance(lit, dict):
            self.say(depth, f"{fmt(lit)} 从未成立")
            return
        if lit in self.active:
            loop = stack[self.active[lit]:]
            self.say(depth, f"{fmt(lit)}：依赖成环 {fmt(lit)} → {' → '.join(loop)} → {fmt(lit)}")
            return
        if lit in self.done:
            if lit not in self.seen:
                self.say(depth, f"{fmt(lit)}：见上")
            return
        self.active[lit] = len(stack)
        self._explain(lit, depth, stack)
        del self.active[lit]
        self.done.add(lit)

    def _explain(self, lit, depth, stack):
        pred = lit[0]
        if pred in ("same_room", "beside_door"):
            other = lit[2] if lit[1] == "robot" else lit[1]
            self.explain(("in", "robot", self.world.room(self.initial, other)), depth, stack)
        elif pred == "accessible":
            for c in self.world.chain(self.initial, lit[1]):
                if ("closed", c) in self.initial or ("locked", c) in self.initial:
                    self.explain(("open", c), depth, stack)
        elif lit in self.seen:
            return
        elif pred == "in" and lit[1] == "robot":
            self.say(depth, f"房间 {lit[2]} 从未到达")
            neighbours = [(b if a == lit[2] else a, via) for a, b, via, _ in self.world.level.connections
                          if lit[2] in (a, b)]
            reached = [(room, via) for room, via in neighbours if ("in", "robot", room) in self.seen]
            for room, via in reached:
                if via is None:   # an open passage that is one-way the other way
                    self.say(depth + 1, f"{room} 到 {lit[2]} 的通道只能反向通行")
                else:
                    self.explain(("open", via), depth + 1, stack)
            if not reached:
                self.say(depth + 1, f"没有通道从已到达的房间通往 {lit[2]}")
                for room, _ in neighbours:
                    if ("in", "robot", room) not in self.done and ("in", "robot", room) not in self.active:
                        self.explain(("in", "robot", room), depth + 1, stack)
        elif pred == "holding":
            name = lit[2]
            if ("portable", name) not in self.world.static:
                self.say(depth, f"{name} 不可搬动")
                return
            self.say(depth, f"{name} 从未拿到（位于 {' → '.join(self.world.chain(self.initial, name) + [self.world.room(self.initial, name)])}）")
            for c in self.world.chain(self.initial, name):
                if ("closed", c) in self.initial or ("locked", c) in self.initial:
                    self.explain(("open", c), depth + 1, stack)
            if ("in", "robot", self.world.room(self.initial, name)) not in self.seen:
                self.explain(("in", "robot", self.world.room(self.initial, name)), depth + 1, stack)
        elif pred == "exposed" and lit[1] in self.world.level.fragments:
            for piece in self.world.level.fragments[lit[1]]:
                self.explain(("exposed", piece), depth, stack)
        else:
            producers = [i for i in self.world.level.instances if lit in i.add]
            if not producers:
                self.say(depth, f"没有任何素材实例会产生 {fmt(lit)}")
                return
            for inst in producers:
                if inst.id in stack:
                    loop = stack[stack.index(inst.id):] + [inst.id]
                    self.say(depth, f"{fmt(lit)} 需要 {inst.id}：依赖成环 {' → '.join(loop)}")
                    continue
                self.say(depth, f"{fmt(lit)} 需要 {inst.id}，它从未执行，因为：")
                missing = [c for k, c in enumerate(top_literals(inst.pre)) if k not in self.ever_true[inst.id]]
                for child in missing:
                    self.explain(child, depth + 1, stack + [inst.id])
                if not missing:
                    self.say(depth + 1, "各前提单独成立过，但从未同时成立：" + "，".join(map(fmt, top_literals(inst.pre))))
