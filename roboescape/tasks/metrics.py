"""Structure metrics computed from a reference plan.

L  atom executions in the plan.
D  longest chain in the atom dependency graph (nodes counted).
W  widest layer of that graph (atoms at the same depth).
R  returns: entering a previously visited room and executing an atom there before leaving.
H  distinct evidence objects revealed.
M  most room moves between revealing a piece of information and first using it.
E  most clue reveals on one dependency path (a clue whose reveal needs what an earlier clue opened, and so on).
X  instances the reference plan never executes (distractor candidates; not a proof).
Information measures (A, T) live in roboescape.tasks.information.

traps() finds one-way doors whose crossing can strand the robot (tried from the reference plan's states and random legal
walks): it must not go through them before it carries or has done what the far side needs.
random_solve() is the planning-depth baseline: how often an agent that picks uniformly among the legal actions escapes.
"""
from collections import deque
import random


def replay(world, plan):
    state = world.level.initial
    steps = []
    for action in plan:
        new = next(n for a, n in world.successors(state) if a == action)
        steps.append({"action": action, "room": world.robot_room(state),
                      "needs": world.needs(state, action), "adds": new - state})
        state = new
    return steps


def atom_graph(steps):
    """Edges between atom steps, following support through moves and picks."""
    def supporter(i, fact):
        return next((j for j in range(i - 1, -1, -1) if fact in steps[j]["adds"]), None)

    def atom_parents(i, seen):
        out = set()
        for fact in steps[i]["needs"]:
            j = supporter(i, fact)
            if j is None or j in seen:
                continue
            seen.add(j)
            out |= {j} if steps[j]["action"][0] == "atom" else atom_parents(j, seen)
        return out

    atoms = [i for i, s in enumerate(steps) if s["action"][0] == "atom"]
    return atoms, {i: atom_parents(i, set()) for i in atoms}


def compute(world, plan):
    steps = replay(world, plan)
    atoms, parents = atom_graph(steps)
    instances = world.instances
    depth, clues = {}, {}
    for i in atoms:
        depth[i] = 1 + max((depth[p] for p in parents[i]), default=0)
        clues[i] = bool(instances[steps[i]["action"][1]].evidence) + max((clues[p] for p in parents[i]), default=0)
    layers = {}
    for i in atoms:
        layers.setdefault(depth[i], []).append(i)

    returns, visited, armed = 0, {world.robot_room(world.level.initial)}, False
    for s in steps:
        if s["action"][0] == "move":
            armed = s["action"][2] in visited
            visited.add(s["action"][2])
        elif s["action"][0] == "atom" and armed:
            returns += 1
            armed = False

    executed = [s["action"][1] for s in steps if s["action"][0] == "atom"]
    evidence = {instances[i].evidence for i in executed if instances[i].evidence}
    memory = 0
    for i in atoms:
        for fact in steps[i]["adds"]:
            if fact[0] != "exposed":
                continue
            use = next((j for j in atoms if j > i and fact in steps[j]["needs"]), None)
            if use is not None:
                memory = max(memory, sum(1 for s in steps[i:use] if s["action"][0] == "move"))

    ids = {i: steps[i]["action"][1] for i in atoms}
    return {
        "L": len(atoms),
        "D": max(depth.values(), default=0),
        "W": max((len(v) for v in layers.values()), default=0),
        "R": returns,
        "H": len(evidence),
        "M": memory,
        "E": max(clues.values(), default=0),
        "X": len(instances) - len(set(executed)),
        "unused": sorted(set(instances) - set(executed)),
        "edges": sorted([ids[p], ids[i]] for i in atoms for p in parents[i]),
        "depth": {ids[i]: depth[i] for i in atoms},
    }


def traps(world, plan, walks=30, limit=50_000):
    """One-way doors whose crossing strands the robot: from some reachable state the door can be crossed and the goal
    is then out of reach. The states tried are those along the reference plan and along ``walks`` random legal walks
    (seeded, each twice the plan's length), so this is a sufficient check that scales past levels whose whole state
    space cannot be enumerated; a goal search past ``limit`` states counts as no trap."""
    oneway = {(a, b): via for a, b, via, one in world.level.connections if one}
    rng = random.Random(0)
    found, tried, state, visited = set(), set(), world.level.initial, [world.level.initial]
    for step in plan:
        state = next(n for a, n in world.successors(state) if a == step)
        visited.append(state)
    for _ in range(walks):
        state = world.level.initial
        for _ in range(2 * len(plan)):
            options = [n for _, n in world.successors(state)]
            if not options:
                break
            state = rng.choice(options)
            visited.append(state)
    for state in visited:
        for action, new in world.successors(state):
            if action[0] == "move" and action[1:] in oneway and oneway[action[1:]] not in found and new not in tried:
                tried.add(new)
                if reaches_goal(world, new, limit) is False:
                    found.add(oneway[action[1:]])
    return sorted(found)


def reaches_goal(world, start, limit):
    """True / False, or None when the search passes ``limit`` states."""
    seen, queue = {start}, deque([start])
    while queue:
        state = queue.popleft()
        if world.holds(state, world.level.goal):
            return True
        for _, new in world.successors(state):
            if new not in seen:
                if len(seen) >= limit:
                    return None
                seen.add(new)
                queue.append(new)
    return False


def random_solve(world, plan, episodes=100, budget=20):
    """Share of ``episodes`` seeded uniform-random legal walks that reach the goal within ``budget`` times the plan's
    length. Legal actions are the world's successors, so the walker is handed what it may do; a low share means wrong
    moves are costly (dead ends), not that the clues are hard."""
    rng, solved = random.Random(0), 0
    for _ in range(episodes):
        state = world.level.initial
        for _ in range(budget * len(plan)):
            if world.holds(state, world.level.goal):
                break
            options = [new for _, new in world.successors(state)]
            if not options:
                break
            state = rng.choice(options)
        solved += world.holds(state, world.level.goal)
    return solved / episodes
