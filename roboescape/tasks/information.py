"""What an agent has to find out beyond what it sees, and which mistakes it cannot undo.

A lockable is an obstacle: some instance adds ``open`` for it. Its ``hint`` decides how many
(atom, objects) candidates are left once the agent faces it:

- ``marked``: one; the obstacle shows its mechanism and the opening objects carry its mark.
- ``type``: the obstacle's own opening atoms, with any objects of the right types.
- ``none``: every opening atom the level uses, with any objects of the right types.

A candidate is tried by acting, so the count is the worst-case number of trials. Codes are not
counted: an atom that needs one requires it ``exposed`` first, and 3-digit codes are too many to
guess within the step limit.

A level is publicly solvable when its reference plan, written as text-interface commands
(roboescape.tasks.textenv), goes through: every object a command names has been seen and every
code it types has been uncovered by then.

Dead ends are reachable states from which the goal can no longer be reached: a wrong commitment
(an item spent in the wrong slot, a one-way door taken too early) that no action undoes.
"""

from collections import deque
from math import prod

from roboescape.tasks.solver import World, top_literals


def openers(level, name):
    return [i for i in level.instances if ("open", name) in i.add]


def marks(level):
    """Object -> mark: what opens a marked lockable, and the clue showing its code, carry its mark; linked fixed
    objects (roboescape.tasks.generate LINKS) carry their chain's colour, and a decoy clue its own mark, no keypad's."""
    out = {name: obj["link"] for name, obj in level.objects.items() if "link" in obj}
    out |= {name: obj["mark"] for name, obj in level.objects.items() if obj["type"] != "lockable" and "mark" in obj}
    for name, obj in level.objects.items():
        if obj["type"] == "lockable" and obj["hint"] == "marked":
            for inst in openers(level, name):
                out |= {other: obj["mark"] for _, other in inst.bind if other != name}
                codes = {f[1] for f in top_literals(inst.pre) if not isinstance(f, dict) and f[0] == "exposed"}
                codes |= {piece for code in codes for piece in level.fragments.get(code, ())}
                out |= {clue.evidence: obj["mark"] for clue in level.instances
                        if clue.evidence and any(f[0] == "exposed" and f[1] in codes for f in clue.add)}
    return out


def candidates(level, atoms, name):
    hint = level.objects[name]["hint"]
    if hint == "marked":
        return 1
    if hint == "type":
        kinds = {i.atom for i in openers(level, name)}
    else:
        kinds = {i.atom for i in level.instances for f in i.add if f[0] == "open" and f[1] in level.objects
                 and level.objects[f[1]]["type"] == "lockable"}
    count = 0
    for kind in kinds:
        atom = atoms[kind]
        target = next(role for role, t in atom.roles.items() if t == "lockable")
        count += prod(sum(1 for o in level.objects.values() if t in ("any", o["type"]) and (t != "any" or o.get("portable")))
                      for role, t in atom.roles.items() if role != target)
    return count


def dead_ends(level, limit=200_000):
    """(dead-end states, reachable states); None for the first when the space exceeds limit."""
    world = World(level)
    start = level.initial
    index, edges, queue = {start: 0}, [[]], deque([start])
    while queue:
        state = queue.popleft()
        for _, new in world.successors(state):
            if new not in index:
                if len(index) >= limit:
                    return None, len(index)
                index[new] = len(index)
                edges.append([])
                queue.append(new)
            edges[index[new]].append(index[state])   # reversed: new <- state
    alive = {index[s] for s in index if world.holds(s, level.goal)}
    queue = deque(alive)
    while queue:
        for before in edges[queue.popleft()]:
            if before not in alive:
                alive.add(before)
                queue.append(before)
    return len(index) - len(alive), len(index)


def public(level, atoms, plan):
    """The first reference step the text interface cannot express, or None if the whole plan goes through."""
    from roboescape.tasks.textenv import TextEnv   # textenv derives marks from this module
    env = TextEnv(level, atoms)
    for action in plan:
        command = env.command(action)
        if not env.step(command).startswith("成功"):
            return command
    return None


def compute(level, atoms):
    """A: most candidates any obstacle leaves; T: dead-end states; per-obstacle detail."""
    obstacles = {n: candidates(level, atoms, n) for n, o in level.objects.items()
                 if o["type"] == "lockable" and openers(level, n)}
    dead, reachable = dead_ends(level)
    return {"A": max(obstacles.values(), default=0), "T": dead, "reachable": reachable,
            "candidates": obstacles, "hints": {n: level.objects[n]["hint"] for n in obstacles}}
