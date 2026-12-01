"""Small PhysX contact sampler shared by simulation probes and served episodes."""

from collections import defaultdict


def _owner(path, roots):
    return max((root for root in roots if path == root or path.startswith(root + "/")),
               key=len, default=None)


def _contact_row(category, depth, object_path, other_path, pair):
    return {"category": category, "depth_m": float(depth), "object_path": object_path,
            "other_path": other_path, "pair": list(pair)}


def read_contacts(portable_roots=(), moving_roots=()):
    """Read the latest PhysX report and return one maximum row per collider pair.

    ``portable_roots`` identifies movable task objects. ``moving_roots`` identifies
    articulated scene bodies, so static contacts under a portable are reported as
    ``support``. The caller controls when this function is invoked; to cover every
    physics substep, call it from a physics-step observer rather than once per control
    action.
    """
    from omni.physx import get_physx_simulation_interface
    from pxr import PhysicsSchemaTools

    portable_roots, moving_roots = tuple(portable_roots), tuple(moving_roots)
    headers, data = get_physx_simulation_interface().get_contact_report()
    pair_depths = {}
    touched = set()
    for header in headers:
        a, b = (str(PhysicsSchemaTools.intToSdfPath(c)) for c in (header.collider0, header.collider1))
        robot_a, robot_b = a.startswith("/World/Robot"), b.startswith("/World/Robot")
        if robot_a and robot_b:
            continue
        item_a, item_b = _owner(a, portable_roots), _owner(b, portable_roots)
        fixture_a, fixture_b = _owner(a, moving_roots), _owner(b, moving_roots)
        if (item_a and item_a == item_b) or (fixture_a and fixture_a == fixture_b):
            continue
        if not (robot_a or robot_b or item_a or item_b or fixture_a or fixture_b):
            continue
        depth = max((-data[i].separation for i in range(header.contact_data_offset,
                                                         header.contact_data_offset + header.num_contact_data)),
                    default=0.0)
        depth = max(0.0, float(depth))
        if robot_a != robot_b:
            robot, scene = (a, b) if robot_a else (b, a)
            touched.add(robot.split("/")[-1] + " > " + scene)
            key = ("robot", robot, scene, a, b)
            if depth > pair_depths.get(key, -1.0):
                pair_depths[key] = depth
        if item_a or item_b:
            item = item_a or item_b
            other = b if item_a else a
            key = ("item", item, other, a, b)
            if depth > pair_depths.get(key, -1.0):
                pair_depths[key] = depth
            other_item = _owner(other, portable_roots)
            other_moving = _owner(other, moving_roots)
            if not (robot_a or robot_b) and not other_item and not other_moving:
                key = ("support", item, other, a, b)
                if depth > pair_depths.get(key, -1.0):
                    pair_depths[key] = depth
        if (fixture_a or fixture_b) and not (robot_a or robot_b or item_a or item_b):
            fixture, other = (a, b) if fixture_a else (b, a)
            key = ("moving_fixture", fixture, other, a, b)
            if depth > pair_depths.get(key, -1.0):
                pair_depths[key] = depth
    contacts = [_contact_row(category, depth, object_path, other_path, (collider_a, collider_b))
                for (category, object_path, other_path, collider_a, collider_b), depth in pair_depths.items()
                if depth > 0.0]
    robot_contacts = [row for row in contacts if row["category"] == "robot"]
    fixture_contacts = [row for row in contacts if row["category"] == "moving_fixture"]
    return {"contacts": contacts, "touched": touched,
            "max_depth_m": max((row["depth_m"] for row in contacts), default=0.0),
            "robot_max_depth_m": max((row["depth_m"] for row in robot_contacts), default=0.0),
            "robot_pair": max(robot_contacts, key=lambda row: row["depth_m"], default=None),
            "moving_fixture_max_depth_m": max((row["depth_m"] for row in fixture_contacts), default=0.0),
            "moving_fixture_pair": max(fixture_contacts, key=lambda row: row["depth_m"], default=None)}


class ContactTracker:
    """Aggregate substep reports without retaining every contact point.

    Construct with ``portable_roots`` and ``moving_roots``; call
    ``observe(time_s, phase, step)`` once per post-physics substep,
    ``finish_control(time_s, phase, step)`` once per control action, and
    ``summary()`` at episode end.
    """

    CATEGORIES = ("robot", "item", "support", "moving_fixture")

    def __init__(self, portable_roots=(), moving_roots=()):
        self.portable_roots = tuple(portable_roots)
        self.moving_roots = tuple(moving_roots)
        self.reset()

    def observe(self, time_s, phase, step):
        """Read and aggregate the latest PhysX contact report."""
        report = read_contacts(self.portable_roots, self.moving_roots)
        self.substeps += 1
        self.current_substeps += 1
        for path in report["touched"]:
            self.touched[phase].add(path)
        for row in report["contacts"]:
            detail = {**row, "time_s": round(float(time_s), 6), "phase": phase,
                      "step": int(step), "substep": self.substeps}
            key = (row["category"], row["object_path"], row["other_path"])
            if detail["depth_m"] > self.max_depth[row["category"]]:
                self.max_depth[row["category"]] = detail["depth_m"]
                self.worst[row["category"]] = detail
            if detail["depth_m"] > self.current.get(key, {"depth_m": -1.0})["depth_m"]:
                self.current[key] = detail
        return report

    def finish_control(self, time_s, phase, step):
        """Return one row per contact pair for the just-finished control step."""
        self.control_steps += 1
        if not self.current:
            self.current_substeps = 0
            return None
        rows = sorted(self.current.values(), key=lambda row: -row["depth_m"])
        result = {"time_s": round(float(time_s), 6), "phase": phase, "step": int(step),
                  "substeps": self.current_substeps, "contacts": rows,
                  "max_depth_m": rows[0]["depth_m"]}
        for category in self.CATEGORIES:
            category_rows = [row for row in rows if row["category"] == category]
            result[category] = max(category_rows, key=lambda row: row["depth_m"], default=None)
        self.current.clear()
        self.current_substeps = 0
        return result

    def reset(self):
        self.substeps = 0
        self.control_steps = 0
        self.max_depth = {category: 0.0 for category in self.CATEGORIES}
        self.worst = {category: None for category in self.CATEGORIES}
        self.current = {}
        self.current_substeps = 0
        self.touched = defaultdict(set)

    def summary(self):
        return {"substeps": self.substeps, "control_steps": self.control_steps,
                "robot_max_depth_m": self.max_depth["robot"],
                "item_max_depth_m": self.max_depth["item"],
                "support_max_depth_m": self.max_depth["support"],
                "moving_fixture_max_depth_m": self.max_depth["moving_fixture"],
                "worst_robot": self.worst["robot"], "worst_item": self.worst["item"],
                "worst_support": self.worst["support"], "worst_moving_fixture": self.worst["moving_fixture"],
                "touched": {phase: sorted(paths) for phase, paths in self.touched.items()}}
