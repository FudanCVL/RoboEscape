"""Reference controller for procedurally built levels: executes the solver's plan with one scripted skill per atom.

The controller reads privileged state (part geometry, body poses) and drives the mobile
Panda only through its actuators. Every plan step must produce its symbolic effect in the
bridge before the next one starts; otherwise a SkillFailure names the step and skill.
"""

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from roboescape.mechanisms import bridge as B, parts as P
from roboescape.mechanisms import unscrew as U
from roboescape.robots.common import IKFailure
from roboescape.robots.panda_parameters import ARM_MOUNT, HOME
from roboescape.scenes.procedural import (DOOR_W, LANE_X, ROOM_X, ROOM_Y, TABLE_X, TABLE_Y, TABLE_Z, TRAVEL_ROW, WALL,
                                         WALL_ROW, portable_shape)


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def quaternion_multiply(left, right):
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    return np.array((lw * rw - lx * rx - ly * ry - lz * rz,
                     lw * rx + lx * rw + ly * rz - lz * ry,
                     lw * ry - lx * rz + ly * rw + lz * rx,
                     lw * rz + lx * ry - ly * rx + lz * rw))


FRONT = np.array([0.5, -0.5, -0.5, -0.5])   # hand pointing +Y, fingers close along X
TOP_Y = np.array([0.0, 0.0, 1.0, 0.0])     # pointing down, fingers close along Y
FRONT_Z = quaternion_multiply([np.cos(np.pi / 4), 0, np.sin(np.pi / 4), 0], FRONT)   # pointing +Y, fingers close along Z
FRONT_UPRIGHT = quaternion_multiply([0, 0, 1, 0], FRONT)   # FRONT rolled half a turn: the wrist camera's image is upright
TABLE_STATION = TABLE_Y + 0.62              # chassis clears the table edge; items 0.52 m ahead
BASKET_SLOTS = [(x, y) for x in (0.0, 0.12, -0.12) for y in (-0.05, 0.05)]   # centre pair first, away from the end walls
CRANK_STEPS = 150                           # control steps per hand circle on a crank (5 s)


class SkillFailure(RuntimeError):
    pass


def qz(angle):
    return np.array([np.cos(angle / 2), 0, 0, np.sin(angle / 2)])


def qy(angle):
    return np.array([np.cos(angle / 2), 0, np.sin(angle / 2), 0])


def qx(angle):
    return np.array([np.cos(angle / 2), np.sin(angle / 2), 0, 0])


def top(finger_yaw):
    """Downward grasp whose fingers close along the horizontal direction finger_yaw."""
    return quaternion_multiply(qz(finger_yaw - np.pi / 2), TOP_Y)


def yaw_of(q):
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


class ProceduralOracle:
    def __init__(self, room, plan):
        self.room, self.plan = room, plan
        self.scene, self.level = room.scene, room.level
        self.instances = {i.id: i for i in self.level.instances}
        self.arm = HOME.copy()
        rng = np.random.default_rng(0)
        self.seeds = [HOME + rng.uniform(-1.0, 1.0, 7) for _ in range(200)]   # tried only when the warm start fails
        self.gripper = 0.04
        self.orientation = FRONT.copy()
        self.target = None
        self.stowed = False
        self.state = room.state()
        # Operate a ready mirror in the starting room before loading the basket.
        for index, step in enumerate(plan):
            if step[0] == "pick":
                continue
            if index and step[0] == "atom":
                inst = self.instances[step[1]]
                if inst.atom == "laser_reveal" and room.bridge.world.holds(self.state["symbolic"], inst.pre):
                    self.plan = [step, *plan[:index], *plan[index + 1:]]
            break
        self.step_index, self.phase = 0, "start"
        self.finished = False
        self.program = self.run()

    # --- control loop ------------------------------------------------------------
    def action(self, state):
        self.state = state
        try:
            return next(self.program)
        except StopIteration:
            self.finished = True
            return self.tick()

    def tick(self, linear=0.0, angular=0.0, lateral=0.0):
        return self.arm.copy(), self.gripper, float(linear), float(angular), float(lateral)

    def hold(self, seconds):
        end = self.state["time_s"] + seconds
        while self.state["time_s"] < end:
            yield self.tick()

    def stow(self):
        self.arm = HOME.copy()
        self.gripper = 0.04
        yield from self.hold(2.0)

    def swing(self, point, phase, speed=0.8):
        """Move in joint space, for large moves (out of the stowed pose, over to the basket): from the 0.80 m
        mount their straight Cartesian paths pass poses the arm cannot hold, though the end pose is reachable."""
        self.phase = phase
        self.stowed = False
        # Solved from HOME, not from the current joints: a joint-space move need not keep the branch, and warm-started
        # from a table grasp the goal beside the basket sits at the elbow and wrist limits, so the descent into the
        # basket jumps branch and flings the held item out.
        yield from self.glide(self.solve(point, self.orientation, HOME), speed)
        self.target = np.array(point, dtype=float)
        yield from self.hold(0.5)

    def glide(self, goal, speed):
        """Interpolate the commanded joints to goal at speed rad/s (fastest joint)."""
        start = self.arm.copy()
        frames = max(30, int(np.abs(goal - start).max() / speed * 30))
        for k in range(1, frames + 1):
            self.arm = start + (goal - start) * k / frames
            yield self.tick()

    def reach(self, point, phase, speed=0.10, timeout=20.0, require=True):
        """Move the fingertip target in a straight line to point at speed m/s (the first move of a skill swings)."""
        if self.stowed:
            yield from self.swing(point, phase)
            return
        self.phase = phase
        point = np.array(point, dtype=float)
        if self.target is None:
            self.target = np.array(self.state["eef_position"])
        distance = max(np.linalg.norm(point - self.target), 1e-9)
        start_rotation = Rotation.from_matrix(self.room.robot.hand_pose()[1])
        end_rotation = Rotation.from_quat(self.orientation[[1, 2, 3, 0]])
        rotation_vector = (end_rotation * start_rotation.inv()).as_rotvec()
        start = self.state["time_s"]
        while np.linalg.norm(np.array(self.state["eef_position"]) - point) > 0.012:
            if self.state["time_s"] - start > timeout:
                if require:
                    raise SkillFailure(f"arm did not reach {phase}")
                return
            delta = point - self.target
            self.target = self.target + delta * min(1.0, speed / 30 / max(np.linalg.norm(delta), 1e-9))
            fraction = 1.0 - np.linalg.norm(point - self.target) / distance
            rotation = Rotation.from_rotvec(fraction * rotation_vector) * start_rotation
            arm = self.solve(self.target, rotation.as_quat()[[3, 0, 1, 2]])
            # Near a joint limit the warm start fails and IK lands on another branch: commanded at once, the arm
            # whips round and flings what the hand holds, so it goes over slowly in joint space instead.
            if np.abs(arm - self.arm).max() > 0.5:
                begin = self.state["time_s"]
                yield from self.glide(arm, 0.3)
                start += self.state["time_s"] - begin   # the timeout bounds the straight line only
            self.arm = arm
            yield self.tick()
        yield from self.hold(0.2)

    def follow(self, points, orientations, seconds, phase):
        """Track a scripted path (e.g. an arc around a hinge) at constant rate."""
        self.phase = phase
        frames = int(seconds * 30)
        for i in range(frames):
            k = min(len(points) - 1, int(i * len(points) / frames))
            self.target, self.orientation = np.array(points[k]), orientations[k]
            self.arm = self.solve(self.target, self.orientation)
            yield self.tick()
        yield from self.hold(0.5)

    def solve(self, target, orientation, start=None):
        """Lula IK warm-started from start (by default the last commanded joints, which keeps one branch), then HOME
        and perturbations of it."""
        robot = self.room.robot
        robot.ik.set_robot_base_pose(*robot.arm_base.get_world_pose())
        for seed in [self.arm if start is None else start, HOME] + self.seeds:
            result, success = robot.ik.compute_inverse_kinematics(
                "right_gripper", np.asarray(target, dtype=float), orientation, warm_start=seed,
                position_tolerance=0.002, orientation_tolerance=0.03)
            if success:
                return result
        raise IKFailure(f"Panda IK failed at world target {np.round(target, 3).tolist()}")

    def turn(self, orientation, phase, seconds=2.0):
        """Rotate the hand in place to orientation (normalised quaternion interpolation)."""
        start = np.array(self.orientation)
        end = np.array(orientation) * (1 if np.dot(orientation, start) >= 0 else -1)
        path = [(1 - t) * start + t * end for t in np.linspace(0, 1, 60)]
        yield from self.follow([self.target] * 60, [q / np.linalg.norm(q) for q in path], seconds, phase)

    def begin_arm(self, orientation):
        self.orientation = orientation
        self.target = np.array(self.state["eef_position"])
        self.stowed = True

    # --- navigation --------------------------------------------------------------
    def origin(self, room):
        return self.scene.rooms[room]

    def room_at(self, point):
        return next(r for r, (x0, y0) in self.scene.rooms.items()
                    if x0 - WALL <= point[0] <= x0 + ROOM_X + WALL and y0 - WALL <= point[1] <= y0 + ROOM_Y + WALL)

    def current_room(self):
        return self.room_at(self.state["base_position"][:2])

    def rooms_between(self, here, room):
        """Breadth-first room path from here to room through the level's connections."""
        paths, frontier = {here: [here]}, [here]
        while room not in paths:
            reached = []
            for a in frontier:
                for x, y, _, _ in self.level.connections:
                    b = y if a == x else x if a == y else None
                    if b is not None and b not in paths:
                        paths[b] = paths[a] + [b]
                        reached.append(b)
            frontier = reached
        return paths[room]

    def route(self, room, goal, heading):
        """(waypoint, heading on arrival) pairs via the travel row and the doorway lane (see scenes.procedural): every
        station along the far wall is reached straight from the travel row and left the same way, as an open
        cabinet leaf or drawer reaches into the strip in front of the wall. Side doorways are crossed facing along X,
        a little to the basket's other side of the doorway centre: across the room the stowed hand and the basket
        overhang the gap."""
        here = self.current_room()
        x, y = self.state["base_position"][:2]
        x0, y0 = self.origin(here)
        gx, gy = self.origin(room)
        points = [((x, y0 + TRAVEL_ROW), heading)]
        if room != here:
            points.append(((x0 + LANE_X, y0 + TRAVEL_ROW), heading))
            path = self.rooms_between(here, room)
            for a, b in zip(path, path[1:]):
                (ax, ay), (bx, by) = self.origin(a), self.origin(b)
                if ax == bx:                               # through a wall along X, on the lane
                    lo = max(ay, by) - WALL
                    near, far = (lo - 0.7, lo + WALL + 0.7) if by > ay else (lo + WALL + 0.7, lo - 0.7)
                    points += [((ax + LANE_X, near), heading), ((ax + LANE_X, far), heading)]
                else:                                      # through a wall along Y, on the travel row
                    east = bx > ax
                    row = ay + TRAVEL_ROW + (-0.085 if east else 0.085)
                    points += [((ax + LANE_X, ay + TRAVEL_ROW), heading), ((ax + LANE_X, row), 0.0 if east else np.pi),
                               ((bx + LANE_X, row), heading)]
            points.append(((gx + LANE_X, gy + TRAVEL_ROW), heading))
        points += [((goal[0], gy + TRAVEL_ROW), heading), (tuple(goal), heading)]
        clean = []
        for p, h in points:
            if not clean or np.hypot(p[0] - clean[-1][0][0], p[1] - clean[-1][0][1]) > 0.03:
                clean.append((p, h))
            else:
                clean[-1] = (clean[-1][0], h)
        return clean

    def go(self, room, goal, heading=np.pi / 2):
        yield from self.stow()
        self.phase = f"navigate:{room}"
        for waypoint, face in self.route(room, goal, heading):
            start = self.state["time_s"]
            while True:
                p = np.array(self.state["base_position"][:2])
                delta = np.array(waypoint) - p
                if np.linalg.norm(delta) < 0.025:
                    break
                if self.state["time_s"] - start > 40:
                    raise SkillFailure(f"base did not reach {tuple(round(v, 2) for v in waypoint)}")
                velocity = delta * min(0.7, 0.25 / np.linalg.norm(delta))
                yaw = self.state["base_yaw_rad"]
                linear = np.cos(yaw) * velocity[0] + np.sin(yaw) * velocity[1]
                lateral = -np.sin(yaw) * velocity[0] + np.cos(yaw) * velocity[1]
                yield self.tick(linear=linear, lateral=lateral)
            # Turn only on the clear rows: the basket sweeps into nearby stands otherwise.
            while abs(wrap(face - self.state["base_yaw_rad"])) > 0.025:
                yield self.tick(angular=np.clip(1.8 * wrap(face - self.state["base_yaw_rad"]), -0.6, 0.6))
        yield from self.hold(0.4)
        self.target = None

    def go_arm(self, room, station, heading=np.pi / 2):
        """Work stations name where the arm base stands; the chassis origin sits ARM_MOUNT behind it."""
        back = ARM_MOUNT[0] * np.array([np.cos(heading), np.sin(heading)])
        yield from self.go(room, np.array(station) - back, heading)

    def location(self, name):
        return next(f[2] for f in self.level.initial if f[0] == "at" and f[1] == name)

    def go_wall(self, room, x):
        """Stand 0.2 m off the part, towards the room centre: straight ahead of the arm base, forward grasps
        0.3 m above the mount have no IK solution."""
        x0, y0 = self.origin(room)
        yield from self.go_arm(room, (x + (0.2 if x - x0 < ROOM_X / 2 else -0.2), y0 + WALL_ROW))

    def go_floor(self, name):
        part = self.scene.parts[name]
        x, y = part.seat[:2]
        back = {"drawer": 0.75, "cabinet": 0.65, "plate": 0.55, "socket": 0.5, "gearbox": 0.5, "scale": 0.75, "pocket": 0.5}[part.kind]
        dx = 0.2 if part.kind == "scale" else -0.2 if part.kind in ("cabinet", "drawer") else 0.0   # front grasps are only reachable off the arm axis
        room = self.location(name)
        if part.kind == "pocket":   # a pocket is at its board
            room = self.location(room)
        yield from self.go_arm(room, (x + dx, y - back))

    def open_door(self, part):
        """Open an unlocked door that does not open itself. Walk up to an automatic one. From a push or handle door's
        own room (its leaf swings away from it): press a handle door's lever down until its latch frees, then push the
        leaf about 10 degrees open with the hand; the chassis pushes it the rest of the way on its route through."""
        a, b = next((x, y) for x, y, via, _ in self.level.connections if via == part.name)
        along_x = self.level.layout[a][0] == self.level.layout[b][0]
        leaf = np.array(UsdGeom.Xformable(self.room.world.stage.GetPrimAtPath(part.root))
                        .ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation())
        here = self.current_room()
        x0, y0 = self.origin(here)
        axis = 1 if along_x else 0
        towards = 1.0 if leaf[axis] > (y0 if along_x else x0) + (ROOM_Y if along_x else ROOM_X) / 2 else -1.0
        face = (y0 if along_x else x0) + ((ROOM_Y if along_x else ROOM_X) if towards > 0 else 0.0)   # this room's wall face
        if part.style in ("auto", "oneway"):   # wait clear of the leaf when it swings into this room (towards < 0)
            off = 0.7 if towards > 0 else P.SWING_CLEAR + 0.2
            spot = (x0 + LANE_X, face - towards * off) if along_x else (face - towards * off, y0 + TRAVEL_ROW)
            yield from self.go(here, spot)
            return
        if here != self.level.objects[part.name]["at"] or towards < 0:
            raise SkillFailure(f"{part.name} is a {part.style} door: it opens away from {self.level.objects[part.name]['at']}")
        normal = np.array([0.0, 1.0, 0.0]) if along_x else np.array([1.0, 0.0, 0.0])
        free_edge = np.array([-1.0, 0.0, 0.0]) if along_x else np.array([0.0, 1.0, 0.0])
        width = DOOR_W - 0.04
        surface = leaf[axis] - 0.015   # the leaf's face towards this room
        push = leaf + free_edge * (width / 2 - 0.2)
        push[axis], push[2] = surface, 1.25
        hand = FRONT if along_x else quaternion_multiply(qz(-np.pi / 2), FRONT)
        if along_x:
            yield from self.go_arm(here, (push[0] + 0.2, face - 0.5))
        else:
            yield from self.go_arm(here, (face - 0.5, push[1] - 0.2), 0.0)
        self.begin_arm(hand)
        self.gripper = 0.0
        if part.style == "handle":   # fingertips on the lever 11 cm from its pivot (clear of a raised door bar), pressed 6.5 cm down
            pivot = np.array(UsdGeom.Xformable(self.room.world.stage.GetPrimAtPath(part.root + "Handle"))
                             .ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation())
            top = pivot + (0.11, 0.0, 0.03)
            yield from self.reach(top - normal * 0.12, "handle:pre")
            yield from self.reach(top, "handle:above")
            path = [top + (0, 0, -0.065 * k / 30) for k in range(1, 31)]
            yield from self.follow(path, [hand] * 30, 1.5, "handle:press")
            start = self.state["time_s"]
            while part.armed:
                if self.state["time_s"] - start > 2:
                    raise SkillFailure(f"{part.name}: the latch did not free with the lever pressed")
                yield self.tick()
            yield from self.reach(self.target + (0, 0, 0.06), "handle:release")
            yield from self.reach(self.target - normal * 0.12, "handle:withdraw")
        yield from self.reach(push - normal * 0.1, "push:pre")
        path = [push + normal * (-0.1 + 0.25 * k / 45) for k in range(1, 46)]
        yield from self.follow(path, [hand] * 45, 3.0, "push:push")
        yield from self.reach(push - normal * 0.15, "push:withdraw")

    def needs_bidirectional_pass(self, source, destination):
        """Keep a push or handle door farther open only when this plan later crosses the same connection back."""
        return any(step[0] == "move" and step[1:] == (destination, source)
                   for step in self.plan[self.step_index + 1:])

    def door_arc_geometry(self, part):
        sides = next((a, b) for a, b, via, _ in self.level.connections if via == part.name)
        own = self.level.objects[part.name]["at"]
        far = next(room for room in sides if room != own)
        own_x, own_y = self.origin(own)
        far_x, far_y = self.origin(far)
        along_x = own_x == far_x
        joint = UsdPhysics.RevoluteJoint(self.room.world.stage.GetPrimAtPath(part.joint))
        hinge = np.asarray(joint.GetLocalPos0Attr().Get(), dtype=float)
        centre = np.asarray(self.room.prims[part.root].get_world_pose()[0], dtype=float)
        free_initial = centre - hinge
        free_initial[2] = 0.0
        normal_initial = np.array([0.0, 1.0, 0.0] if along_x and far_y > own_y else
                                  [0.0, -1.0, 0.0] if along_x else
                                  [1.0, 0.0, 0.0] if far_x > own_x else
                                  [-1.0, 0.0, 0.0])
        opening_sign = float(np.sign(np.cross(free_initial[:2], normal_initial[:2])))
        lower = float(joint.GetLowerLimitAttr().Get())
        upper = float(joint.GetUpperLimitAttr().Get())
        target = lower + 15.0 if opening_sign < 0 else upper - 15.0
        return hinge, 2.0 * free_initial, normal_initial, opening_sign, target

    def push_door_arc(self, part):
        hinge, free_vector, normal_initial, opening_sign, target_angle = self.door_arc_geometry(part)
        start_angle = 0.75 * target_angle
        start_time = self.state["time_s"]

        def state_geometry():
            angle_deg = float(self.room._joint("door", part.root))
            rotation = Rotation.from_euler("z", np.radians(angle_deg))
            endpoint = hinge + rotation.apply(free_vector)
            normal = rotation.apply(normal_initial)
            return angle_deg, endpoint, normal

        def motion(world_velocity):
            yaw = self.state["base_yaw_rad"]
            linear = np.cos(yaw) * world_velocity[0] + np.sin(yaw) * world_velocity[1]
            lateral = -np.sin(yaw) * world_velocity[0] + np.cos(yaw) * world_velocity[1]
            return self.tick(linear=float(linear), lateral=float(lateral))

        self.phase = "push:base_to_arc"
        yield from self.stow()
        while opening_sign * state_geometry()[0] < opening_sign * start_angle:
            if self.state["time_s"] - start_time > 30.0:
                raise SkillFailure(f"{part.name}: base did not reach the measured door arc")
            yield motion(0.10 * normal_initial[:2])
        self.phase = "push:feedback_arc"
        while opening_sign * state_geometry()[0] < opening_sign * target_angle:
            if self.state["time_s"] - start_time > 60.0:
                raise SkillFailure(f"{part.name}: measured door arc did not reach its passage angle")
            _, endpoint, normal = state_geometry()
            base = np.asarray(self.state["base_position"][:2], dtype=float)
            delta = endpoint[:2] - 0.25 * normal[:2] - base
            world_velocity = delta * min(1.0, 0.10 / max(np.linalg.norm(delta), 1e-9))
            yield motion(world_velocity)

    # --- grasping and the basket -------------------------------------------------
    def pose(self, name):
        p, q = self.room.body(name)
        return np.array(p), q

    def half_height(self, name):
        return portable_shape(self.level, name)["size"][2] / 2

    def top_layer(self, name, depth):
        """World vertices of the item's visible meshes (its colliders, realism.collision) within depth of its top."""
        points = []
        for prim in Usd.PrimRange(self.room.world.stage.GetPrimAtPath(P._body(name))):
            if prim.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible:
                m = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
                points.append(np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float) @ m[:3, :3] + m[3, :3])
        points = np.concatenate(points)
        return points[points[:, 2] > points[:, 2].max() - depth]

    def grip_offset(self, name):
        """Fingertip height above the item centre: 16 mm under its visible top, the palm about 2 cm higher."""
        return self.top_layer(name, 0.001)[:, 2].max() - 0.016 - self.pose(name)[0][2]

    def grasp_top(self, name, prefer_yaw=None, clearance=0.10):
        # A pinch that slips (the item slides or rolls away under a closing finger) is tried once more from where
        # the item now lies.
        for _ in range(2):
            yield from self.pinch(name, prefer_yaw, clearance)
            if np.linalg.norm(self.pose(name)[0] - np.array(self.state["eef_position"])) < 0.08:
                return
        raise SkillFailure(f"lost {name} after grasp: item at {np.round(self.pose(name)[0], 3).tolist()}, "
                           f"fingertips at {np.round(self.state['eef_position'], 3).tolist()}, "
                           f"gripper width {self.room.robot.proprioception()['gripper_width_m']:.3f}")

    def pinch(self, name, prefer_yaw, clearance):
        p, q = self.pose(name)
        base_yaw = self.state["base_yaw_rad"] if prefer_yaw is None else prefer_yaw
        options = [yaw_of(q) + k * np.pi / 2 for k in range(4)]
        # Pinch the top 8 mm of the item (a screwdriver's handle, not its shaft), across it if it is long.
        if "prong" in portable_shape(self.level, name):   # a plug: fingers across its block, off the prong's face
            options = [yaw_of(q) + np.pi / 2, yaw_of(q) - np.pi / 2]
        layer = self.top_layer(name, 0.008)[:, :2]
        values, vectors = np.linalg.eigh(np.cov((layer - layer.mean(0)).T))
        if values[1] > 2.25 * values[0]:
            across = np.arctan2(vectors[1, 0], vectors[0, 0])
            options = [across, across + np.pi]
        grip = np.r_[(layer.min(0) + layer.max(0)) / 2, p[2] + self.grip_offset(name)]
        if name in self.state["carried"]:   # the fingers as far inside the basket walls as they can be
            inverse, half = np.linalg.inv(self.room.robot.basket.matrix()), self.room.robot.basket.inner_size[:2] / 2
            def margin(a):
                ends = [grip + side * 0.05 * np.array([np.cos(a), np.sin(a), 0.0]) for side in (-1, 1)]
                return min((half - np.abs((inverse @ np.r_[end, 1])[:2])).min() for end in ends)
            finger = max(options, key=lambda a: (round(margin(a), 3), -abs(wrap(a - base_yaw))))
        else:
            finger = min(options, key=lambda a: abs(wrap(a - base_yaw)))
        self.begin_arm(top(finger))
        self.gripper = 0.04
        if name in self.state["carried"]:   # lift clear of the basket walls
            clearance = 0.16
        # Rise in place before moving over, so the hand never sweeps through the table items.
        yield from self.reach(np.r_[self.state["eef_position"][:2], grip[2] + clearance], f"{name}:raise")
        yield from self.reach(grip + (0, 0, clearance), f"{name}:above")
        yield from self.reach(grip, f"{name}:descend", 0.05)
        self.gripper = 0.0
        yield from self.hold(1.0)
        yield from self.reach(grip + (0, 0, clearance), f"{name}:lift", 0.06)

    def basket_point(self, local):
        return (self.room.robot.basket.matrix() @ np.r_[local, 1])[:3]

    def free_slot(self, name):
        inverse = np.linalg.inv(self.room.robot.basket.matrix())
        held = [(inverse @ np.r_[self.pose(n)[0], 1])[:2] for n in self.state["carried"] if n != name]
        # The first slot 11 cm clear of what is there: one beside an item tips a dropped item out of the basket
        # or blocks the fingers going down to its neighbour; the rear slots are the hardest to reach. Long items can
        # settle between slots and leave none that clear: then the clearest one.
        def clearance(k):
            return min([np.hypot(BASKET_SLOTS[k][0] - h[0], BASKET_SLOTS[k][1] - h[1]) for h in held] + [1.0])
        return BASKET_SLOTS[max(range(len(BASKET_SLOTS)), key=lambda k: (min(clearance(k), 0.11), -k))]

    def drop_in_basket(self, name):
        slot = self.free_slot(name)
        # Release just above the floor: a heavy item dropped from higher tumbles into a rear slot the hand cannot
        # reach down into. The object may have settled deeper between the fingers during transport, so the
        # descent stops wherever the floor holds it.
        point = self.basket_point((slot[0], slot[1], 0.0)) + (0, 0, self.half_height(name) + self.grip_offset(name) + 0.015)
        # The basket sits beside the mount: a straight carry from the grasp site passes the shoulder.
        yield from self.swing(point + (0, 0, 0.185), f"{name}:over_basket", 0.3)   # slow: a fast swing flings the held item
        yield from self.reach(point, f"{name}:lower_basket", 0.05, timeout=5.0, require=False)
        self.gripper = 0.04
        yield from self.hold(0.8)
        yield from self.reach(point + (0, 0, 0.15), f"{name}:leave_basket")

    def pick(self, name):
        loc = self.location(name)
        if loc in self.scene.rooms:                      # on the room's table: turn on the travel row, then close in
            x = self.pose(name)[0][0]
            yield from self.go_arm(loc, (x, self.origin(loc)[1] + TABLE_STATION), -np.pi / 2)
            yield from self.grasp_top(name)
        elif self.scene.kinds[loc] == "drawer":         # open drawer: stand back so the arm clears its handle
            x, y = self.scene.parts[loc].seat[:2]
            yield from self.go_arm(self.location(loc), (x - 0.2, y - 0.95))
            yield from self.grasp_top(name, prefer_yaw=0.0, clearance=0.2)   # hand spans the drawer's width, above its front
        else:                                             # cabinet: horizontal grasp through the open front
            _, y, floor = self.scene.parts[loc].seat
            # heights from the cabinet floor, not the item: the hand's underside, 3 cm below the fingers, clears the
            # floor panel whatever the item's shape (a 4 cm roll lies lower than a 5 cm block)
            p = np.r_[self.pose(name)[0][:2], floor + 0.025]
            yield from self.go_arm(self.location(loc), (max(p[0] - 0.25, self.origin(self.location(loc))[0] + 0.55), y - 0.65))   # FRONT needs 0.15+ off the arm axis; 0.55 clears the side wall
            self.begin_arm(FRONT)
            self.gripper = 0.04
            yield from self.reach(p + (0, -0.2, 0.12), f"{name}:high")   # pass above whatever the basket holds
            yield from self.reach(p + (0, -0.2, 0.01), f"{name}:front")
            yield from self.reach(p + (0, 0.0, 0.01), f"{name}:enter", 0.05)
            self.gripper = 0.0
            yield from self.hold(1.0)
            yield from self.reach(p + (0, 0.0, 0.04), f"{name}:lift", 0.04)
            yield from self.reach(p + (0, -0.3, 0.06), f"{name}:withdraw", 0.06)
            yield from self.reach(p + (0, -0.3, 0.16), f"{name}:raise", 0.06)
            # turn the hand from pointing forward to pointing down (same finger axis), then drop as after a top grasp
            yield from self.turn(top(0.0), f"{name}:turn_down")
            # then yaw the fingers onto the heading, as after a table grasp: the basket slots assume it, and the
            # sideways hand needs a wrist flip on the way down that throws the item askew in the grip
            yield from self.turn(top(self.state["base_yaw_rad"]), f"{name}:turn_heading")
        yield from self.drop_in_basket(name)

    # --- atom skills -------------------------------------------------------------
    def press(self, point, depth, phase):
        """Poke point with closed fingers; call begin_arm(FRONT) first (once per keypad, not per key)."""
        self.gripper = 0.0
        point = np.array(point, dtype=float)
        yield from self.reach(point + (0, -0.06, 0), phase + ":pre")
        yield from self.reach(point + (0, -0.015, 0), phase + ":touch")
        yield from self.hold(0.4)   # let the fingertips settle on the key axis: reach stops within 12 mm, a key gap is 16 mm
        # Push to just past the key's travel stop (depth): commanded deeper, the arm drove the fingertips millimetres
        # into the bottomed-out cap.
        path = [self.target + (point + (0, depth, 0) - self.target) * k / 24 for k in range(1, 25)]
        yield from self.follow(path, [self.orientation] * 24, 0.8, phase + ":push")
        yield from self.reach(point + (0, -0.06, 0), phase + ":release")

    def drawer_open(self, inst):
        box = dict(inst.bind)["box"]
        part = self.scene.parts[box]
        yield from self.go_floor(box)
        # Front grasp, fingers closing vertically on the bar: a top-down hand would hit the carcass top.
        handle = np.array(part.point)
        self.begin_arm(FRONT_Z)
        self.gripper = 0.04
        yield from self.reach(handle + (0, -0.12, 0), "drawer:pregrasp")
        yield from self.reach(handle + (0, 0.005, 0), "drawer:grasp", 0.04)
        self.gripper = 0.0
        yield from self.hold(1.0)
        # Pull with the base: folding the arm back over the full travel runs the elbow into its limit.
        self.phase = "drawer:pull"
        for _ in range(int(part.travel / 0.05 * 30)):
            yield self.tick(linear=-0.05)
        yield from self.hold(0.5)
        self.target = np.array(self.state["eef_position"])   # the hand moved with the base: re-anchor the Cartesian target
        self.gripper = 0.04
        yield from self.hold(0.7)
        # Back off, then rise clear of the bar so stowing the arm cannot push the drawer shut.
        yield from self.reach(np.array(self.state["eef_position"]) + (0, -0.05, 0), "drawer:withdraw")
        yield from self.reach(np.array(self.state["eef_position"]) + (0, 0, 0.12), "drawer:rise")
        for _ in range(60):                      # back away before stowing: the home pose overlaps the open handle
            yield self.tick(linear=-0.1)

    def flip(self, name):
        hinge = np.array(self.scene.parts[name].point)
        yield from self.go_wall(self.location(name), hinge[0])
        knob = np.array([0.0, -0.045, -0.17])
        self.begin_arm(FRONT)
        self.gripper = 0.04
        yield from self.reach(hinge + knob + (0, -0.12, 0), "flip:pre")
        yield from self.reach(hinge + knob, "flip:grasp", 0.04)
        self.gripper = 0.0
        yield from self.hold(0.8)
        angles = np.radians(np.linspace(0, -P.FLIP_HELD, 120))
        points = [hinge + (0, knob[1] * np.cos(a) - knob[2] * np.sin(a), knob[1] * np.sin(a) + knob[2] * np.cos(a)) for a in angles]
        # The pinched knob pivots between the pads, so the hand keeps its orientation along the arc.
        yield from self.follow(points, [FRONT] * len(points), 4.0, "flip:lift")
        yield from self.hold(1.0)
        self.gripper = 0.04
        yield from self.hold(0.6)
        yield from self.reach(np.array(self.state["eef_position"]) + (0, -0.15, 0.05), "flip:withdraw")
        yield from self.hold(1.5)

    def crank(self, part):
        centre = np.array(part.point)
        yield from self.go_wall(self.room_at(centre), centre[0])
        joint = part.joint
        # the crank creeps a few degrees on its residual imbalance: grasp the handle where it is now, and circle from there
        angle = np.radians(self.state["joints"][joint])
        self.begin_arm(FRONT)
        yield from self.grasp_crank(centre, angle)
        self.phase = "crank:turn"
        start, turns, grasped, regrasps = angle, self.state["turns"][joint], angle, 0
        while self.state["turns"][joint] < P.CRANK_TURNS + 0.2:   # one turn per 5 s until the count is reached
            handle = start + 2 * np.pi * (self.state["turns"][joint] - turns)
            if angle - handle > np.pi / 4:   # the handle slipped out of the pinch: let go, take it again where it stopped
                if regrasps == 8:   # a slip every 0.6 turn or so: four re-grasps fell short of three turns
                    raise SkillFailure(f"crank counted {self.state['turns'][joint]:.2f} turns after 8 re-grasps")
                regrasps += 1
                self.gripper = 0.04
                yield from self.hold(0.5)
                yield from self.reach(np.array(self.state["eef_position"]) + (0, -0.12, 0), "crank:back")
                angle = grasped = handle
                yield from self.grasp_crank(centre, angle)
                self.phase = "crank:turn"
            angle += 2 * np.pi / CRANK_STEPS
            yield from self.crank_step(centre, angle)
        end = grasped + 2 * np.pi * np.ceil((angle - grasped) / (2 * np.pi))   # finish the circle: let go where the grasp was
        while angle < end:
            angle = min(angle + 2 * np.pi / CRANK_STEPS, end)
            yield from self.crank_step(centre, angle)
        self.gripper = 0.04
        yield from self.hold(0.6)
        yield from self.reach(np.array(self.state["eef_position"]) + (0, -0.12, 0), "crank:withdraw")

    def grasp_crank(self, centre, angle):
        grip = self.crank_point(centre, angle)
        self.gripper = 0.04
        yield from self.reach(grip + (0, -0.12, 0), "crank:pre")
        yield from self.reach(grip, "crank:grasp", 0.04)
        self.gripper = 0.0
        yield from self.hold(0.8)

    @staticmethod
    def crank_point(centre, angle):
        return centre + (0.14 * np.cos(angle), -0.05, -0.14 * np.sin(angle))

    def crank_step(self, centre, angle):
        self.target = self.crank_point(centre, angle)
        self.arm = self.solve(self.target, self.orientation)
        yield self.tick()

    def pull(self, part):
        pivot = np.array(part.point)
        yield from self.go_wall(self.room_at(pivot), pivot[0])
        # Pinch the rod from the front, under the ball grip: from above, the wrist (~9 cm ahead of the fingers)
        # rubs the wall and pushes the hand sideways, which opens the coupled fingers off the grip.
        radius, depth = 0.18, 0.012   # the rod 12 mm inside the fingertips
        self.begin_arm(FRONT)
        self.gripper = 0.04
        yield from self.reach(pivot + (0, depth - 0.12, radius), "lever:pre")
        yield from self.reach(pivot + (0, depth, radius), "lever:grasp", 0.04)
        self.gripper = 0.0
        yield from self.hold(0.8)
        # The hand tips up by only 0.3 of the lever's swing (the rod turns between the pads): tipping it fully up
        # leaves the arm without an IK solution past ~40 degrees.
        angles = np.radians(np.linspace(0, 70, 120))
        points = [pivot + radius * np.array([0, -np.sin(a), np.cos(a)]) + depth * np.array([0, np.cos(0.3 * a), np.sin(0.3 * a)])
                  for a in angles]
        yield from self.follow(points, [quaternion_multiply(qx(0.3 * a), FRONT) for a in angles], 4.0, "lever:pull")
        self.gripper = 0.04
        yield from self.hold(0.6)

    def slide(self, part):
        """Pinch the post across the rail and push it to the far stop."""
        post = np.array(part.point)
        yield from self.go_wall(self.room_at(post), post[0] + part.travel / 2)
        self.begin_arm(FRONT)                       # fingers close along the rail: a pad pushes the post
        self.gripper = 0.04
        yield from self.reach(post + (0, -0.12, 0), "slider:pre")
        yield from self.reach(post + (0, -0.005, 0), "slider:grasp", 0.04)
        self.gripper = 0.0
        yield from self.hold(0.8)
        yield from self.reach(post + (part.travel + 0.01, -0.005, 0), "slider:push", 0.05, require=False)
        self.gripper = 0.04
        yield from self.hold(0.6)
        yield from self.reach(np.array(self.state["eef_position"]) + (0, -0.12, 0), "slider:withdraw")

    def view(self, part):
        """Park the chassis on a viewpoint's floor mark, facing the wall."""
        yield from self.go(self.room_at(part.seat), part.seat[:2])
        yield from self.hold(1.0)

    def close_door(self, inst):
        """Press the door-closer button in this room, then wait for the leaf to shut."""
        part = self.scene.parts[f"{inst.id}:button:{self.current_room()}"]
        x, y, z = part.point
        yield from self.go_wall(self.current_room(), x)
        self.begin_arm(FRONT)
        yield from self.press((x, y - 0.0175, z), 0.0095, "close")

    def interlock_open(self, inst):
        """Nothing to press: the airlock door unlocks once the other door, relocked, has swung shut and latched."""
        start = self.state["time_s"]
        while inst.id not in self.room.bridge.fired:
            if self.state["time_s"] - start > 15:
                raise SkillFailure(f"{dict(inst.bind)['other']} did not latch shut")
            yield self.tick()

    def lift_bar(self, part):
        """Pinch the beam near its hinge and swing its free end up, rolling the wrist with the beam."""
        hinge = np.array(part.point)
        radius = 0.25
        grip = hinge + (radius, 0, 0)
        yield from self.go_wall(self.room_at(hinge), grip[0])
        self.begin_arm(FRONT_Z)                     # fingers close vertically on the beam
        self.gripper = 0.04
        yield from self.reach(grip + (0, -0.12, 0), "bar:pre")
        yield from self.reach(grip + (0, 0.005, 0), "bar:grasp", 0.04)
        self.gripper = 0.0
        yield from self.hold(0.8)
        angles = np.radians(np.linspace(0, 85, 120))
        points = [hinge + (radius * np.cos(a), 0.005, radius * np.sin(a)) for a in angles]
        yield from self.follow(points, [quaternion_multiply(qy(-a), FRONT_Z) for a in angles], 4.0, "bar:lift")
        self.gripper = 0.04
        yield from self.hold(0.6)
        yield from self.reach(np.array(self.state["eef_position"]) + (0, -0.12, 0), "bar:withdraw")

    def turn_dial(self, name):
        yield from self.turn_bar(self.location(name), np.array(self.scene.parts[name].point))

    def latch_lever(self, inst):
        part = self.room.bridge.part(inst, None)
        yield from self.turn_bar(self.room_at(np.array(part.point)), np.array(part.gate_point))
        yield from self.pull(part)

    def turn_bar(self, room, bar):
        yield from self.go_wall(room, bar[0])
        self.begin_arm(FRONT)                       # fingers close across the vertical bar
        self.gripper = 0.04
        yield from self.reach(bar + (0, -0.12, 0), "dial:pre")
        yield from self.reach(bar + (0, -0.01, 0), "dial:grasp", 0.04)   # fingertips 1.5 cm short of the disc
        self.gripper = 0.0
        yield from self.hold(0.8)
        # Roll the wrist about the hand axis, which is the dial axis: the grip point stays put.
        yield from self.turn(quaternion_multiply(qy(np.radians(-110)), FRONT), "dial:turn", 3.0)
        self.gripper = 0.04
        yield from self.hold(0.6)
        yield from self.reach(np.array(self.state["eef_position"]) + (0, -0.12, 0), "dial:withdraw")

    def turn_laser(self, inst):
        """Turn the mirror by its handle and leave both light paths clear."""
        name = dict(inst.bind)["mirror"]
        part = self.scene.parts[name]
        spec = part.laser_spec
        pivot = np.array(spec.pivot)
        room = self.location(name)
        direction = 1.0 if pivot[0] - self.origin(room)[0] < ROOM_X / 2 else -1.0
        station = pivot[:2] + (0.65 * direction, -0.59)
        # A neighbouring emitter can occupy the arm's side approach.
        frontal = any(other.laser_spec is not None and other is not part
                      and np.linalg.norm(np.asarray(other.laser_spec.source[:2]) - station) < 0.25
                      for other in self.scene.parts.values())
        if frontal:
            station = pivot[:2] + (0.20 * direction, -0.56)
            grip = np.array(spec.handle_offset)
            orientation, pre = FRONT, np.array((0.0, -0.12, 0.0))
        else:
            grip = np.array(spec.handle_offset) - (0, 0, 0.02)
            orientation = quaternion_multiply(qz(direction * np.pi / 2), FRONT)
            pre = np.array((direction * 0.12, 0.0, 0.0))
        yield from self.go_arm(room, station)

        def handle_position():
            position, quaternion = self.pose(name)
            return position + Rotation.from_quat(quaternion[[1, 2, 3, 0]]).apply(grip)

        def approach():
            handle = handle_position()
            yield from self.reach(handle + pre, "laser:pre")
            # Contact during a side approach can move the hinged handle.
            yield from self.reach(handle if frontal else handle_position(), "laser:grasp", 0.04)

        self.begin_arm(orientation)
        self.gripper = 0.04
        if frontal:
            # Retrace this passage between the optical supports after turning.
            approach_joints = [self.arm.copy()]
            for command in approach():
                approach_joints.append(command[0].copy())
                yield command
        else:
            yield from approach()
        self.gripper = 0.0
        yield from self.hold(0.8)
        current = np.radians(self.state["joints"][part.joint])
        angles = np.linspace(current, np.radians(spec.final_angle_deg), 120)
        points = [pivot + Rotation.from_euler("z", angle).apply(grip) for angle in angles]
        yield from self.follow(points, [orientation] * len(points), 3.0, "laser:align")
        self.gripper = 0.04
        yield from self.hold(0.3)
        if frontal:
            self.phase = "laser:withdraw_arm"
            yield from self.glide(approach_joints[-1], 0.3)
            for joints in reversed(approach_joints):
                self.arm = joints
                yield self.tick()
            yield from self.hold(0.3)
        else:
            yield from self.reach(np.asarray(self.state["eef_position"]) + (0.15 * direction, 0, 0),
                                  "laser:withdraw_side", 0.06)
        self.phase = "laser:withdraw"
        end = self.state["time_s"] + 3.5
        while self.state["time_s"] < end:
            yield self.tick(linear=-0.18)
        yield from self.stow()
        if inst.id not in self.state["fired"]:
            raise SkillFailure(f"{name}: reflected ray did not reach its target")

    def keypad_open(self, inst):
        part = self.scene.parts[f"{inst.id}:keypad"]
        x, y, z = part.point
        yield from self.go_wall(self.room_at((x, y)), x)
        offsets = {glyph: (dx, dz) for glyph, dx, dz in part.keys}
        code = next(f[1] for f in inst.pre["all"] if f[0] == "exposed")   # the clue the plan has already revealed
        self.begin_arm(FRONT)
        for i, glyph in enumerate(P.RESET + code):   # reset first: an earlier entry may be pending
            dx, dz = offsets[glyph]
            yield from self.press((x + dx, y - 0.0175, z + dz), 0.0065, f"keypad:{i}")

    def press_button(self, inst):
        yield from self.press_part(dict(inst.bind)["button"])

    def press_part(self, name):
        x, y, z = self.scene.parts[name].point
        yield from self.go_wall(self.location(name), x)
        self.begin_arm(FRONT)
        yield from self.press((x, y - 0.0175, z), 0.0095, "button")

    def present(self, inst, key, target, role):
        """Hold a key fob, magnet or tool at the target's reader pad until the bridge fires the instance."""
        part = self.scene.parts[target]
        reader = np.array(part.point)
        if part.kind == "door":
            yield from self.go_wall(self.room_at(reader - (0, 0.3, 0)), reader[0])
        elif part.kind == "display":
            yield from self.go_wall(self.location(target), reader[0])
        else:   # cabinet reader: in front, off the arm axis like go_wall; the home-pose hand stays clear of the leaf
            room = self.location(target)
            side = 0.2 if reader[0] - self.origin(room)[0] < ROOM_X / 2 else -0.2
            yield from self.go_arm(room, (reader[0] + side, reader[1] - 0.55))   # the approach 0.2 short of it stays off the shoulder
        yield from self.grasp_top(key, prefer_yaw=0.0)
        # Out of the basket forward first, as in place_on: the straight line to the reader passes the shoulder.
        yaw = self.state["base_yaw_rad"]
        yield from self.reach(np.array(self.state["eef_position"]) + (0.3 * np.cos(yaw), 0.3 * np.sin(yaw), 0), f"{role}:out")
        if role == "key":   # an access card pinched by its top edge: face on to the reader, fingers closing toward it
            yield from self.turn(max((top(np.pi / 2), top(-np.pi / 2)), key=lambda q: abs(np.dot(q, self.orientation))), f"{role}:align")
        else:
            yield from self.turn(top(0.0), f"{role}:align")      # hand's long side exactly along the leaf, not into it
        # A fob held by its end hangs toward the robot, out of the reader's 12 cm: turn it round (only then: the half
        # turn of the wrist swings the arm and can throw a loosely held item)
        if self.pose(key)[0][1] < self.state["eef_position"][1] - 0.01:
            yield from self.turn(top(np.pi), f"{role}:align")
        # The reader senses the item, not the fingers: its centre goes straight in front, where the top-down wrist
        # (~9 cm ahead of the fingers) stays clear of the leaf.
        # A card held face on keeps the hand's long side (20 cm) toward the reader: 13 cm off, it clears the housing.
        standoff = 0.13 if role == "key" else 0.11
        point = reader + (0, -standoff, 0) - (self.pose(key)[0] - self.state["eef_position"])
        # in joint space: the straight line from the basket to a reader on the arm's far side passes the shoulder
        yield from self.swing(point + (0, -0.2, 0.12), f"{role}:approach", 0.3)
        # measured again on arrival: the item can slide a few centimetres in the pinch on the way
        point = reader + (0, -standoff, 0) - (self.pose(key)[0] - self.state["eef_position"])
        yield from self.reach(point, f"{role}:present", 0.05)
        start = self.state["time_s"]
        while inst.id not in self.state["fired"] and self.state["time_s"] - start < 3:
            yield self.tick()
        yield from self.reach(point + (0, -0.2, 0.12), f"{role}:retract")
        yield from self.drop_in_basket(key)

    def unscrew_reveal(self, inst):
        """Seat the screwdriver on the moving screw head and back the fastener out three turns."""
        bind = dict(inst.bind)
        tool, panel = bind["tool"], self.scene.parts[bind["panel"]]
        point = np.asarray(panel.screw_point)
        room = self.location(panel.name)
        side = 0.34 if point[0] - self.origin(room)[0] < ROOM_X / 2 else -0.34
        yield from self.go_arm(room, (point[0] + side, point[1] - 0.52))
        carry_path = []
        for command in self.grasp_top(tool, prefer_yaw=0.0):
            # Keep only the joint path after the fingers close.  The earlier
            # approach path starts from the basket and is not a safe return
            # path for a held tool.
            if command[1] == 0.0:
                carry_path.append(command[0].copy())
            else:
                carry_path.clear()
            yield command

        # Lift clear of the table before rotating the grasp.  The tool can settle at an arbitrary roll in the basket;
        # rotate the hand by the same world transform that takes its measured shaft to +Y, preserving the contact grasp.
        desired_tool = Rotation.from_euler("z", np.pi / 2.0)

        def prepare():
            hand_position = np.asarray(self.state["eef_position"])
            safe_goal = hand_position + (0.0, 0.0, 0.35)
            self.phase = "unscrew:lift"
            yield from self.glide(self.solve(safe_goal, self.orientation), 0.3)
            self.target = safe_goal
            yield from self.hold(0.2)
            tool_position, tool_quaternion = self.pose(tool)
            tool_rotation = Rotation.from_quat(tool_quaternion[[1, 2, 3, 0]])
            hand_rotation = Rotation.from_matrix(self.room.robot.hand_pose()[1])
            hand_rotation = desired_tool * tool_rotation.inv() * hand_rotation
            self.orientation = hand_rotation.as_quat()[[3, 0, 1, 2]]
            self.phase = "unscrew:align"
            yield from self.glide(self.solve(self.state["eef_position"], self.orientation), 0.3)
            self.target = np.asarray(self.state["eef_position"])
            yield from self.hold(0.8)
            tool_position, tool_quaternion = self.pose(tool)
            tool_rotation = Rotation.from_quat(tool_quaternion[[1, 2, 3, 0]])
            hand_rotation = Rotation.from_matrix(self.room.robot.hand_pose()[1])
            hand_rotation = desired_tool * tool_rotation.inv() * hand_rotation
            self.orientation = hand_rotation.as_quat()[[3, 0, 1, 2]]
            yield from self.glide(self.solve(self.state["eef_position"], self.orientation), 0.3)
            self.target = np.asarray(self.state["eef_position"])
            yield from self.hold(0.8)

            # Approach outside the cover's swept volume before fine alignment with the slot.
            head = U.measured_head(panel, self.room.sample)
            hand = np.asarray(self.state["eef_position"])
            lift = np.array([hand[0], hand[1], max(hand[2], head[2] - 0.15)])
            yield from self.glide(self.solve(lift, self.orientation), 0.3)
            tool_p, tool_q = self.pose(tool)
            tip = U.tool_tip(tool_p, Rotation.from_quat(tool_q[[1, 2, 3, 0]]))
            self.target = lift + head - tip - (0, 0.15, 0)
            self.phase = "unscrew:approach"
            yield from self.glide(self.solve(self.target, self.orientation), 0.3)
            yield from self.hold(0.3)

        for command in prepare():
            carry_path.append(command[0].copy())
            yield command

        robot = self.room.robot
        screw = self.room.bridge.unscrew[inst.id]

        def hand_jacobian(hand, hand_rotation, tip=None):
            q = robot.articulation.get_joint_positions()[robot.arm_indices]
            jacobian = np.empty((6, len(q)))
            epsilon = 0.0005
            for j in range(len(q)):
                perturbed = q.copy()
                perturbed[j] += epsilon
                position, matrix = robot.ik.compute_forward_kinematics("right_gripper", perturbed)
                angular = (Rotation.from_matrix(matrix) * hand_rotation.inv()).as_rotvec() / epsilon
                linear = (position - hand) / epsilon
                if tip is not None:
                    linear += np.cross(angular, tip - hand)
                jacobian[:3, j] = linear
                jacobian[3:, j] = angular
            return q, jacobian

        def steer_tip(depth, orientation):
            """Apply a small joint-space correction from the measured pose of the held blade."""
            tool_p, tool_q = self.pose(tool)
            tool_r = Rotation.from_quat(tool_q[[1, 2, 3, 0]])
            tip = U.tool_tip(tool_p, tool_r)
            hand, hand_matrix = robot.hand_pose()
            if np.linalg.norm(tool_p - hand) > 0.10:
                raise SkillFailure(f"{tool}: lost the physical grasp at {panel.name}")
            hand_r = Rotation.from_matrix(hand_matrix)
            q, jacobian = hand_jacobian(hand, hand_r, tip)
            axis = U.measured_axis(panel, self.room.sample)
            position_error = U.measured_head(panel, self.room.sample) + depth * axis - tip
            rotation_error = (orientation * tool_r.inv()).as_rotvec()
            delta = np.r_[0.25 * position_error, 0.18 * rotation_error]
            increment = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 0.025**2 * np.eye(6), delta)
            target = self.arm + np.clip(increment, -0.009, 0.009)
            self.arm = q + np.clip(target - q, -0.10, 0.10)
            return self.tick()

        def move_tip(depth, orientation, phase):
            """Move the held tool to a measured tip target before fine closed-loop correction."""
            tool_position, tool_quaternion = self.pose(tool)
            tool_rotation = Rotation.from_quat(tool_quaternion[[1, 2, 3, 0]])
            hand_position, hand_matrix = robot.hand_pose()
            hand_rotation = Rotation.from_matrix(hand_matrix)
            grasp_position = hand_rotation.inv().apply(tool_position - hand_position)
            grasp_rotation = hand_rotation.inv() * tool_rotation
            axis = U.measured_axis(panel, self.room.sample)
            target_tip = U.measured_head(panel, self.room.sample) + depth * axis
            target_hand_rotation = orientation * grasp_rotation.inv()
            target_hand_position = target_tip - orientation.apply(
                grasp_rotation.inv().apply(grasp_position) + U.TOOL_TIP_LOCAL)
            target_orientation = target_hand_rotation.as_quat()[[3, 0, 1, 2]]
            arm_goal = self.solve(target_hand_position, target_orientation)
            self.phase = phase
            self.orientation = target_orientation
            yield from self.glide(arm_goal, 0.3)
            self.target = np.asarray(target_hand_position)

        def tip_aligned(depth, orientation, require_slot):
            tool_position, tool_quaternion = self.pose(tool)
            tool_rotation = Rotation.from_quat(tool_quaternion[[1, 2, 3, 0]])
            tip = U.tool_tip(tool_position, tool_rotation)
            axis = U.measured_axis(panel, self.room.sample)
            head = U.measured_head(panel, self.room.sample)
            offset = tip - head
            axial = float(np.dot(offset, axis))
            radial = float(np.linalg.norm(offset - axial * axis))
            axis_cosine = float(np.dot(tool_rotation.apply(U.TOOL_AXIS), axis))
            if not (abs(axial - depth) <= U.MAX_TIP_GAP
                    and radial <= U.SLOT_HALF_WIDTH
                    and axis_cosine >= U.AXIS_COSINE):
                return False
            if not require_slot:
                return True
            _, head_quaternion = self.room.sample["poses"][panel.screw_head_root]
            head_rotation = Rotation.from_quat(head_quaternion[[1, 2, 3, 0]])
            corners = head_rotation.inv().apply(offset + tool_rotation.apply(U.TIP_CORNERS))
            return bool(np.all(np.abs(corners[:, 1]) < U.MAX_TIP_GAP)
                        and np.all(np.minimum(np.abs(corners[:, 0]), np.abs(corners[:, 2])) <= U.SLOT_HALF_WIDTH))

        # The two approach sides use different reachable wrist branches.  The
        # short-stroke side needs a coarse reposition before the fine correction.
        short_stroke = side > 0

        def settle_tip(depth, orientation, in_slot, frames):
            for _ in range(frames):
                if short_stroke and tip_aligned(depth, orientation, in_slot):
                    return
                yield steer_tip(depth, orientation)
            if short_stroke:
                raise SkillFailure(f"{panel.name}: blade did not align at depth {depth:.4f} m")

        while not screw.released:
            axis = U.measured_axis(panel, self.room.sample)
            _, head_q = self.room.sample["poses"][panel.screw_head_root]
            head_rotation = Rotation.from_quat(head_q[[1, 2, 3, 0]])
            grooves = head_rotation.apply([(1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1)])
            wide = grooves[np.argmax(grooves @ desired_tool.apply((0, 1, 0)))]
            start = Rotation.from_matrix(np.column_stack((axis, wide, np.cross(axis, wide))))
            self.phase = "unscrew:reindex"
            if short_stroke:
                yield from move_tip(-0.055, start, self.phase)
            yield from settle_tip(-0.055, start, False, 90 if short_stroke else 120)
            self.phase = "unscrew:seat"
            for depth in np.linspace(-0.055, -0.0006, 100):
                yield steer_tip(depth, start)
            yield from settle_tip(-0.0006, start, True, 90 if short_stroke else 30)
            previous = screw.turns
            self.phase = "unscrew:turn"
            # The right-hand station needs short strokes to stay in the Panda's reachable wrist branch;
            # the mirrored left station is stable over the original 90-degree stroke.
            stroke, frames = (np.pi / 6, 90) if short_stroke else (np.pi / 2, 270)
            for angle in np.linspace(0, -stroke, frames):
                orientation = Rotation.from_rotvec(angle * axis) * start
                yield steer_tip(-0.0006, orientation)
                if screw.released:
                    break
            if screw.released:
                break
            self.phase = "unscrew:disengage"
            for depth in np.linspace(-0.0006, -0.055, 75):
                yield steer_tip(depth, orientation)
            if screw.turns - previous < 0.004:
                raise SkillFailure(f"{panel.name}: blade could not turn the screw in its slot")
        # From the short-stroke side the chassis withdraws the blade directly.
        # The opposite wrist branch needs room before the hinged cover swings.
        if not short_stroke:
            hand = np.asarray(self.state["eef_position"])
            self.target = hand.copy()
            self.orientation = Rotation.from_matrix(robot.hand_pose()[1]).as_quat()[[3, 0, 1, 2]]
            yield from self.reach(hand - (0, 0.12, 0), "unscrew:withdraw_bit", 0.24)
        speed, duration = (0.17, 4.0) if short_stroke else (0.13, 3.2)
        self.phase = "unscrew:clear_cover"
        end = self.state["time_s"] + duration
        while self.state["time_s"] < end:
            yield self.tick(linear=-speed)
        if np.linalg.norm(self.pose(tool)[0] - self.state["eef_position"]) > 0.09:
            raise SkillFailure(f"{tool}: lost grasp while clearing the cover")
        if inst.id not in self.state["fired"]:
            raise SkillFailure(f"{panel.name}: the cover did not open after the screw came free")
        if not self.needed_later(tool):
            # A loaded basket leaves no clear slot for the long tool: the wrist then lands on the cards in it.
            yield from self.set_on_table(tool, room, hand_jacobian)
            return
        basket = robot.basket

        def check_basket():
            position = np.linalg.solve(basket.matrix(), np.r_[self.pose(tool)[0], 1])
            if not (np.all(np.abs(position[:2]) < basket.inner_size[:2] / 2)
                    and 0 < position[2] < basket.inner_size[2]):
                raise SkillFailure(f"{tool}: released outside the basket")

        if short_stroke:
            self.orientation = Rotation.from_matrix(robot.hand_pose()[1]).as_quat()[[3, 0, 1, 2]]
            yield from self.drop_in_basket(tool)
            check_basket()
            return

        # Return along the measured grasp path.  A fresh basket IK path can
        # switch wrist branches and throw the screwdriver before release.
        self.phase = "unscrew:return_to_approach"
        measured = robot.articulation.get_joint_positions()[robot.arm_indices]
        entry = min(range(len(carry_path)), key=lambda i: np.linalg.norm(carry_path[i] - measured))
        def basket_geometry():
            inverse_basket = np.linalg.inv(basket.matrix())
            vertices = self.top_layer(tool, 1.0) @ inverse_basket[:3, :3].T + inverse_basket[:3, 3]
            return vertices.min(axis=0), vertices.max(axis=0), np.linalg.norm(
                self.pose(tool)[0] - self.state["eef_position"])

        for index, command in enumerate(self.glide(carry_path[entry], 0.18)):
            if index % 12 == 0 and basket_geometry()[2] > 0.10:
                raise SkillFailure(f"{tool}: grasp slipped while returning to the approach")
            yield command

        half = basket.inner_size / 2
        self.phase = f"{tool}:lower_basket"
        for index, joints in enumerate(reversed(carry_path[:entry + 1])):
            self.arm = joints
            yield self.tick()
            if index % 6 == 0:
                lo, hi, grasp_distance = basket_geometry()
                if grasp_distance > 0.10:
                    raise SkillFailure(f"{tool}: grasp slipped on the path over the basket")
                centre = (lo[:2] + hi[:2]) / 2
                if np.all(np.abs(centre) < (0.060, 0.075)) and lo[2] < 0.64:
                    break
        else:
            raise SkillFailure(f"{tool}: held shape did not fit inside the basket rim")

        # Keep this wrist branch while correcting the held visible geometry
        # into the basket.  The correction is recomputed from the actual
        # world pose every few physics steps.
        yield from self.hold(0.4)
        release_orientation = Rotation.from_matrix(robot.hand_pose()[1])
        slot = np.array(self.free_slot(tool)) if self.state["carried"] - {tool} else np.zeros(2)
        for step in range(960):
            hand, matrix = robot.hand_pose()
            current_orientation = Rotation.from_matrix(matrix)
            q, jacobian = hand_jacobian(hand, current_orientation)
            if step % 6 == 0:
                lo, hi, grasp_distance = basket_geometry()
                if grasp_distance > 0.10:
                    raise SkillFailure(f"{tool}: lost the grasp during basket descent")
                centre = (lo + hi) / 2
                aligned = np.all(lo[:2] > -half[:2] + 0.004) and np.all(hi[:2] < half[:2] - 0.004)
                down = min(0.0, 0.010 - lo[2]) if aligned or lo[2] > 0.20 else 0.0
                room_for_centre = np.maximum(half[:2] - (hi[:2] - lo[:2]) / 2 - 0.015, 0)
                landing = np.clip(slot, -room_for_centre, room_for_centre)
                offset = np.r_[landing - centre[:2], down]
                if (lo[2] < basket.inner_size[2] + 0.06
                        and np.all(lo[:2] > -half[:2] + 0.015)
                        and np.all(hi[:2] < half[:2] - 0.015)):
                    break
                goal = hand + basket.matrix()[:3, :3] @ offset
            delta = goal - hand
            linear = delta * min(0.35, 0.002 / (np.linalg.norm(delta) + 1e-9))
            error = np.r_[linear, 0.16 * (release_orientation * current_orientation.inv()).as_rotvec()]
            increment = jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + 0.025**2 * np.eye(6), error)
            self.arm = q + np.clip(self.arm + np.clip(increment, -0.008, 0.008) - q, -0.07, 0.07)
            yield self.tick()
        else:
            raise SkillFailure(f"{tool}: low release not reached; last bounds {lo} {hi}")

        self.gripper = 0.04
        yield from self.hold(1.4)
        check_basket()
        self.phase = f"{tool}:leave_basket"
        self.target = np.asarray(self.state["eef_position"])
        self.orientation = Rotation.from_matrix(robot.hand_pose()[1]).as_quat()[[3, 0, 1, 2]]
        yield from self.reach(self.target + (0, 0, 0.10), self.phase)

    def needed_later(self, name):
        return any(step[0] == "atom" and name in dict(self.instances[step[1]].bind).values()
                   for step in self.plan[self.step_index + 1:])

    def set_on_table(self, name, room, hand_jacobian):
        """Carry a held item no later step needs to a clear spot on this room's table and lower it towards the top.
        The arm is steered from the measured hand pose throughout: a fresh IK solution for a held long tool can
        flip the wrist branch and throw it."""
        robot = self.room.robot
        x0, y0 = self.origin(room)
        table_x = x0 + (TABLE_X if self.level.staging[room]["table"] == "east" else ROOM_X - TABLE_X)
        inward = 1.0 if table_x < x0 + ROOM_X / 2 else -1.0
        resting = [self.pose(n)[0][:2] for n, kind in self.scene.kinds.items() if kind == "portable" and n != name]
        resting = [p for p in resting if abs(p[0] - table_x) < 0.6 and abs(p[1] - y0 - TABLE_Y) < 0.2]
        spots = [np.array((table_x + inward * dx, y0 + TABLE_Y + 0.07)) for dx in (0.45, 0.3, 0.15, 0.0, -0.15, -0.3, -0.45)]
        clearance = [min([np.linalg.norm(s - p) for p in resting] + [1.0]) for s in spots]
        spot = next((s for s, c in zip(spots, clearance) if c >= 0.15), spots[int(np.argmax(clearance))])
        orientation = Rotation.from_matrix(robot.hand_pose()[1])

        def bounds():
            if np.linalg.norm(self.pose(name)[0] - self.state["eef_position"]) > 0.10:
                raise SkillFailure(f"{name}: lost the grasp on the way to the table")
            vertices = self.top_layer(name, 1.0)
            return vertices.min(axis=0), vertices.max(axis=0)

        def steer(goal):
            hand, matrix = robot.hand_pose()
            rotation = Rotation.from_matrix(matrix)
            q, jacobian = hand_jacobian(hand, rotation)
            delta = goal - hand
            error = np.r_[delta * min(0.35, 0.002 / (np.linalg.norm(delta) + 1e-9)),
                          0.16 * (orientation * rotation.inv()).as_rotvec()]
            increment = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 0.025**2 * np.eye(6), error)
            self.arm = q + np.clip(self.arm + np.clip(increment, -0.008, 0.008) - q, -0.07, 0.07)
            return self.tick()

        def translate(point):
            start = self.state["time_s"]
            while np.linalg.norm(delta := point - self.state["base_position"][:2]) >= 0.014:
                if self.state["time_s"] - start > 50.0:
                    raise SkillFailure(f"{name}: base did not reach {tuple(np.round(point, 2))} with the held item")
                yaw = self.state["base_yaw_rad"]
                velocity = delta * min(0.75, 0.16 / np.linalg.norm(delta))
                yield self.tick(linear=velocity @ (np.cos(yaw), np.sin(yaw)), lateral=velocity @ (-np.sin(yaw), np.cos(yaw)))
            yield from self.hold(0.25)

        # Lift the item's lowest point well above the table top before driving over to it.
        self.phase = f"{name}:raise"
        hand = np.asarray(robot.hand_pose()[0])
        goal = hand + (0, 0, max(0.0, TABLE_Z + 0.12 - bounds()[0][2]))
        for _ in range(240):
            if np.linalg.norm(goal - robot.hand_pose()[0]) < 0.01:
                break
            yield steer(goal)
        self.phase = f"{name}:carry_to_table"
        aisle = y0 + TRAVEL_ROW
        yield from translate(np.array((self.state["base_position"][0], aisle)))
        yield from translate(np.array((x0 + ROOM_X / 2, aisle)))
        while abs(wrap(-np.pi / 2 - self.state["base_yaw_rad"])) > 0.018:
            yield self.tick(angular=np.clip(wrap(-np.pi / 2 - self.state["base_yaw_rad"]), -0.20, 0.20))
        yield from self.hold(0.3)
        lo, hi = bounds()
        offset = (lo[:2] + hi[:2]) / 2 - self.state["base_position"][:2]
        yield from translate(np.array((spot[0] - offset[0], aisle)))
        yield from translate(spot - offset)

        self.phase = f"{name}:lower_table"
        hold_goal = np.asarray(robot.hand_pose()[0])
        for step in range(900):
            if step % 6 == 0:
                lo, hi = bounds()
                if lo[2] < TABLE_Z + 0.010:
                    break
                hold_goal = np.asarray(robot.hand_pose()[0]) + np.r_[spot - (lo[:2] + hi[:2]) / 2, -min(0.03, lo[2] - TABLE_Z - 0.006)]
            yield steer(hold_goal)
        # The wrist branch that held the tool at the screw cannot always reach the table top: a short fall onto it
        # is a real drop of the rigid body, measured like any other release.
        if lo[2] > TABLE_Z + 0.30:
            raise SkillFailure(f"{name}: could not lower the item over the table, lowest point {lo[2]:.3f} m")
        self.gripper = 0.04
        yield from self.hold(1.4)
        self.phase = f"{name}:leave_table"
        self.target = np.asarray(self.state["eef_position"])
        self.orientation = orientation.as_quat()[[3, 0, 1, 2]]
        yield from self.reach(self.target + (0, 0, 0.10), self.phase)
        position = self.pose(name)[0]
        if not (abs(position[0] - table_x) < 0.6 and abs(position[1] - y0 - TABLE_Y) < 0.2 and position[2] > TABLE_Z):
            raise SkillFailure(f"{name}: did not come to rest on the table")

    def uv_reveal(self, inst):
        bind = dict(inst.bind)
        lamp, sheet = bind["lamp"], bind["sheet"]
        point = np.array(self.scene.parts[sheet].point)
        yield from self.go_wall(self.location(sheet), point[0])
        yield from self.grasp_top(lamp, prefer_yaw=0.0)
        yield from self.reach(np.array(self.state["eef_position"]) + (0, 0.30, 0), "uv:clear_basket")
        # Keep the grasp and rotate the torch's actual long axis towards the wall.
        yaw = yaw_of(self.pose(lamp)[1])
        hand = quaternion_multiply(qz(wrap(np.pi / 2 - yaw)), self.orientation)
        yield from self.turn(hand, "uv:aim")
        position, quat = self.pose(lamp)
        rotation = Rotation.from_quat(quat[[1, 2, 3, 0]])
        spot = position + rotation.apply(np.array(P.UV_LENS) + (0.29, 0, 0))
        yield from self.swing(self.state["eef_position"] + (point - spot), "uv:illuminate", 0.3)
        yield from self.hold(1.0)
        yield from self.drop_in_basket(lamp)

    def remove_item(self, inst):
        """Lift an installed item out of its shallow socket into the basket."""
        item = dict(inst.bind)["item"]
        yield from self.go_floor(dict(inst.bind)["slot"])
        yield from self.grasp_top(item)
        yield from self.drop_in_basket(item)

    def insert_item(self, inst):
        item, slot = dict(inst.bind)["item"], dict(inst.bind)["slot"]
        yield from (self.fit_piece(item, slot) if self.scene.kinds[slot] == "pocket" else self.place_on(item, slot))

    def fit_piece(self, piece, pocket):
        """Carry a shape piece over its pocket, turn it to the pocket's orientation (modulo its symmetry), lower it
        onto the pocket floor and let go."""
        yield from self.go_floor(pocket)
        yield from self.grasp_top(piece)
        seat = np.array(self.scene.parts[pocket].seat)
        yaw = self.state["base_yaw_rad"]
        yield from self.reach(np.array(self.state["eef_position"]) + (0.3 * np.cos(yaw), 0.3 * np.sin(yaw), 0), "fit:out")
        period = P.SHAPE_SYMMETRY[self.level.objects[piece]["class"]]
        hover = seat + (0, 0, P.POCKET_RIM + 0.02 + P.PIECE_HEIGHT / 2)   # the piece's underside 2 cm over the rim
        def settle(point):   # reach() stops within 12 mm of its point; the 4 mm clearance needs the point itself
            start = np.array(self.target)
            for k in range(1, 16):   # in small steps; a solution on another IK branch would fling the piece: skipped
                arm = self.solve(start + (np.array(point) - start) * k / 15, self.orientation)
                if np.abs(arm - self.arm).max() < 0.1:
                    self.target, self.arm = start + (np.array(point) - start) * k / 15, arm
                yield self.tick()
            yield from self.hold(0.5)
        for _ in range(2):   # measured again after each move: the piece can turn or slide in the pinch
            if period:   # pockets are cut at zero yaw
                error = (yaw_of(self.pose(piece)[1]) + period / 2) % period - period / 2
                yield from self.turn(quaternion_multiply(qz(-error), self.orientation), "fit:turn")
            command = hover - (self.pose(piece)[0] - self.state["eef_position"])
            yield from self.reach(command, "fit:over", 0.05)
            for _ in range(4):   # the arm holds a few millimetres off its command: steer by where the piece itself is
                yield from settle(command)
                miss = (hover - self.pose(piece)[0]) * (1, 1, 0)
                if np.linalg.norm(miss) > 0.015:
                    raise SkillFailure(f"{piece} is {np.linalg.norm(miss):.3f} m off its pocket while held")
                if np.linalg.norm(miss) < 0.001:
                    break
                command = command + miss * min(1.0, 0.003 / np.linalg.norm(miss))
        low = command - (0, 0, hover[2] - seat[2] - P.PIECE_HEIGHT / 2 - 0.003)   # let go 3 mm up: pressed down, the knob slides up the pinch
        yield from self.reach(low, "fit:lower", 0.02, timeout=6.0, require=False)
        yield from settle(low)
        self.gripper = 0.04
        yield from self.hold(0.8)
        yield from self.reach(np.array(self.state["eef_position"]) + (0, 0, 0.12), "fit:leave")

    def gear_power(self, inst):
        yield from self.place_on(dict(inst.bind)["gear"], dict(inst.bind)["device"])

    def plug_power(self, inst):
        """Carry the plug to its wall outlet, prong towards the wall, and push it in until the outlet holds it."""
        plug, outlet = dict(inst.bind)["plug"], dict(inst.bind)["outlet"]
        seat = np.array(self.scene.parts[outlet].seat)
        yield from self.go_wall(self.location(outlet), seat[0])
        yield from self.grasp_top(plug, prefer_yaw=0.0)
        yaw = self.state["base_yaw_rad"]
        yield from self.reach(np.array(self.state["eef_position"]) + (0.3 * np.cos(yaw), 0.3 * np.sin(yaw), 0), "plug:out")
        # fingers along the wall (they hold the block across its prong axis), then the prong towards it
        yield from self.turn(top(0.0), "plug:align")
        position, quat = self.pose(plug)
        if Rotation.from_quat(np.asarray(quat)[[1, 2, 3, 0]]).apply((1, 0, 0))[1] < 0:
            yield from self.turn(top(np.pi), "plug:align")
        offset = self.pose(plug)[0] - self.state["eef_position"]
        yield from self.swing(seat - offset + (0, -0.2, 0.12), "plug:approach", 0.3)
        offset = self.pose(plug)[0] - self.state["eef_position"]   # measured again: the block can slide in the pinch
        yield from self.reach(seat - offset + (0, -0.05, 0), "plug:line", 0.05)
        yield from self.reach(seat - offset + (0, 0.002, 0), "plug:insert", 0.03, timeout=6.0, require=False)
        start = self.state["time_s"]
        while inst.id not in self.state["fired"] and self.state["time_s"] - start < 3:
            yield self.tick()
        self.gripper = 0.04
        yield from self.hold(0.8)
        yield from self.reach(np.array(self.state["eef_position"]) + (0, -0.05, 0.15), "plug:leave")

    def place_on(self, item, slot):
        """Carry an item from the basket and drop it onto a socket, plate or gear seat."""
        yield from self.go_floor(slot)
        yield from self.grasp_top(item)
        seat = np.array(self.scene.parts[slot].seat)
        point = seat + (0, 0, self.half_height(item) + self.grip_offset(item) + 0.045)   # fingertips stay above the cup rim; the item drops in
        # Out of the basket forward first: the straight line to the seat sweeps the item past the shoulder.
        yaw = self.state["base_yaw_rad"]
        yield from self.reach(np.array(self.state["eef_position"]) + (0.3 * np.cos(yaw), 0.3 * np.sin(yaw), 0), "insert:out")
        yield from self.reach(point + (0, 0, 0.12), "insert:above")
        yield from self.reach(point, "insert:lower", 0.04)
        self.gripper = 0.04
        yield from self.hold(0.8)
        yield from self.reach(point + (0, 0, 0.12), "insert:leave")

    def weigh_reveal(self, inst):
        bind = dict(inst.bind)
        item, scale = bind["item"], bind["scale"]
        if item not in self.state["carried"]:
            yield from self.pick(item)
        seat = np.asarray(self.scene.parts[scale].seat)
        room = self.location(scale)
        side = 1.0 if seat[0] - self.origin(room)[0] < ROOM_X / 2 else -1.0
        yield from self.go_arm(room, (seat[0] + side * 0.45, seat[1] - 1.10))
        yield from self.grasp_top(item)
        arm_base, _ = self.room.robot.arm_base.get_world_pose()
        hand = np.asarray(self.state["eef_position"])
        high = np.array([arm_base[0] - side * 0.12, arm_base[1] + 0.48,
                         seat[2] + self.half_height(item) + 0.035 + hand[2] - self.pose(item)[0][2]])
        yield from self.swing(high, "weigh:lift", 0.22)
        self.phase = "weigh:over_pan"
        end = self.state["time_s"] + 35.0
        while self.state["time_s"] < end:
            held = self.pose(item)[0]
            if np.linalg.norm(held - self.state["eef_position"]) > 0.08:
                raise SkillFailure(f"{item}: slipped during transport to {scale}")
            delta = seat[:2] + (0, -0.045) - held[:2]
            if np.linalg.norm(delta) < 0.012:
                break
            yaw = self.state["base_yaw_rad"]
            forward = np.array([np.cos(yaw), np.sin(yaw)])
            left = np.array([-np.sin(yaw), np.cos(yaw)])
            speed = min(1.0, 0.055 / np.linalg.norm(delta))
            yield self.tick(linear=speed * delta @ forward, lateral=speed * delta @ left)
        else:
            raise SkillFailure(f"{item}: could not reach the pan of {scale}")
        self.gripper = self.room.robot.initial_gripper
        yield from self.hold(0.35)
        self.phase = "weigh:withdraw"
        end = self.state["time_s"] + 3.0
        while self.state["time_s"] < end:
            yield self.tick(linear=-0.08)
        start = self.state["time_s"]
        while inst.id not in self.state["fired"]:
            if self.state["time_s"] - start > 5.0:
                raise SkillFailure(f"{scale}: platform did not settle on {item}")
            yield self.tick()

    def look(self, name):
        """Stand in front of a screen or window so it is in view."""
        yield from self.go_wall(self.location(name), self.scene.parts[name].point[0])
        yield from self.hold(1.0)

    def skill(self, inst):
        """The motion that realises an atom instance, by the part it acts on (the bridge's trigger tables)."""
        bind, atom = dict(inst.bind), inst.atom
        if atom in B.PRESENTED:
            held, target = B.PRESENTED[atom]
            return self.present(inst, bind[held], bind[target], held)
        if atom == "laser_reveal":
            return self.turn_laser(inst)
        if atom == "latch_lever":
            return self.latch_lever(inst)
        if atom in B.TURNED:
            name = bind[B.TURNED[atom]]
            return self.flip(name) if self.scene.kinds[name] == "flip" else self.turn_dial(name)
        if atom in B.PULLED:
            part = self.room.bridge.part(inst, B.PULLED[atom])
            return self.lift_bar(part) if part.kind == "bar" else self.pull(part)
        if atom in B.CRANKED:
            return self.crank(self.room.bridge.part(inst, B.CRANKED[atom]))
        if atom in B.SLID:
            return self.slide(self.room.bridge.part(inst, B.SLID[atom]))
        if atom == "parallax_reveal":
            return self.view(self.scene.parts[bind["mark"]])
        if atom == "count_reveal":
            return self.press_part(bind["counter"])
        if atom in B.GRANTED:
            return self.look(inst.evidence) if inst.evidence else self.hold(0.5)
        return getattr(self, atom)(inst)

    # --- plan --------------------------------------------------------------------
    def expected(self, step):
        if step[0] == "move":
            return [("in", "robot", step[2])]
        if step[0] == "pick":
            return [("holding", "robot", step[1])]
        inst = self.instances[step[1]]
        return [f for f in inst.add if f[0] != "exposed"]

    def effect_seen(self, step):
        if step[0] == "atom" and step[1] in self.state["fired"]:
            return True
        return all(f in self.state["symbolic"] for f in self.expected(step))

    def run(self):
        yield from self.hold(1.0)
        for index, step in enumerate(self.plan):
            self.step_index = index
            yield from self.do(step)
        yield from self.stow()

    def do(self, step):
        """The skill for one plan step, until the bridge shows its symbolic effect."""
        if step[0] == "move":
            door = next(via for a, b, via, _ in self.level.connections if {a, b} == {step[1], step[2]})
            if door:
                part = self.scene.parts[door]
                if ("open", door) not in self.state["symbolic"] and part.style != "motor":
                    yield from self.open_door(part)
                    if part.style in ("push", "handle") and self.needs_bidirectional_pass(step[1], step[2]):
                        yield from self.push_door_arc(part)
                start = self.state["time_s"]
                while part.style in ("motor", "auto", "oneway") and ("open", door) not in self.state["symbolic"]:
                    if self.state["time_s"] - start > 10:
                        raise SkillFailure(f"door {door} did not swing open")
                    yield self.tick()
                yield from self.hold(2.0)
            (x0, y0), above = self.origin(step[2]), self.origin(step[1])
            from_north = above[0] == x0 and above[1] > y0   # stop short of the far wall's parts
            skill = self.go(step[2], (x0 + LANE_X, y0 + (ROOM_Y - 0.9 if from_north else TRAVEL_ROW)))
        elif step[0] == "pick":
            skill = self.pick(step[1])
        else:
            inst = self.instances[step[1]]
            skill = self.skill(inst)
        seen = False
        for command in skill:
            seen = seen or self.effect_seen(step)
            yield command
        start = self.state["time_s"]
        while not (seen or self.effect_seen(step)):
            if self.state["time_s"] - start > 3:
                raise SkillFailure(f"no symbolic effect {self.expected(step)}")
            yield self.tick()
