"""Isaac world for a procedurally built level: the mobile Panda with its basket, the parts, and the bridge.

Each control step applies one robot command for SUBSTEPS physics steps, measures every
part joint from its body pose, accumulates crank turns and keypad press edges, opens an
unlocked automatic door the chassis comes near (not standing in its swing) or frees a handle door whose lever is
pressed, gates latch levers by their thumbturns, lets outlets capture or release their plugs, and lets the bridge grant atom effects. The returned state holds the robot pose, the symbolic
state and the per-part measurements the reference controller uses.
"""

import math

import numpy as np
import carb
from omni.physx import get_physx_scene_query_interface, get_physx_simulation_interface
from scipy.spatial.transform import Rotation
from isaacsim.core.api import World
from isaacsim.core.prims import SingleRigidPrim
from pxr import PhysicsSchemaTools, PhysxSchema, UsdLux

from roboescape import realism
from roboescape.mechanisms import laser
from roboescape.mechanisms import parts as P
from roboescape.mechanisms.bridge import SHUT, Bridge
from roboescape.robots.panda import PandaOmron
from roboescape.robots.panda_parameters import START_POSITION
from roboescape.scenes.procedural import DOOR_X, TRAVEL_ROW, build
from roboescape.spec import DT, SUBSTEPS

AXES = {"drawer": (0, 1, 0), "plate": (0, 0, 1), "scale": (0, 0, 1), "button": (0, 1, 0), "cabinet": (0, 0, 1), "door": (0, 0, 1), "unscrew": (0, 0, 1), "screw": (0, 1, 0), "screw_head": (0, 1, 0),
        "flip": (1, 0, 0), "crank": (0, 1, 0), "lever": (1, 0, 0), "dial": (0, 1, 0), "laser_mirror": (0, 0, 1), "slider": (1, 0, 0), "bar": (0, 1, 0),
        "handle": (0, 1, 0)}
LINEAR = {"drawer", "plate", "scale", "button", "slider", "screw"}
CARRY_RADIUS = 0.08
OPEN_STEPS = int(4.0 / DT)   # a starting-open door has this long to swing past DOOR_OPEN


def _scale_contact_report(headers, data, item_root, platform_root):
    pairs = []
    for header_index, header in enumerate(headers):
        collider0, collider1 = (str(PhysicsSchemaTools.intToSdfPath(collider))
                                for collider in (header.collider0, header.collider1))
        item0 = collider0 == item_root or collider0.startswith(item_root + "/")
        item1 = collider1 == item_root or collider1.startswith(item_root + "/")
        platform0 = collider0 == platform_root or collider0.startswith(platform_root + "/")
        platform1 = collider1 == platform_root or collider1.startswith(platform_root + "/")
        if not ((item0 and platform1) or (item1 and platform0)):
            continue
        points = []
        for point_index in range(header.contact_data_offset, header.contact_data_offset + header.num_contact_data):
            point = data[point_index]
            normal = np.asarray(point.normal, dtype=float)
            if item1:
                normal = -normal
            points.append({"separation_m": float(point.separation),
                           "normal": [float(value) for value in normal]})
        pairs.append({"header_index": header_index, "collider0": collider0, "collider1": collider1,
                      "num_contact_data": int(header.num_contact_data),
                      "contact_data_offset": int(header.contact_data_offset), "points": points})
    return {"header_count": len(headers), "contact_data_count": len(data), "target_platform_headers": pairs}


def _relative_angle(q, q0, axis):
    w0, v0 = q0[0], -np.array(q0[1:])
    w, v = q[0], np.array(q[1:])
    rel_w = w * w0 - np.dot(v, v0)
    rel_v = w * v0 + w0 * v + np.cross(v, v0)
    return math.degrees(2 * math.atan2(float(np.dot(rel_v, axis)), rel_w))


class ProceduralRoom:
    def __init__(self, asset, level, atoms):
        settings = carb.settings.get_settings()
        settings.set_bool("/physics/updateToUsd", True)
        settings.set_bool("/physics/updateVelocitiesToUsd", True)
        self.world = World(physics_dt=DT, rendering_dt=DT * SUBSTEPS, stage_units_in_meters=1.0)
        context = self.world.get_physics_context()
        context.enable_gpu_dynamics(False)
        context.set_solver_type("TGS")
        PhysxSchema.PhysxSceneAPI(context.get_current_physics_scene_prim()).CreateEnableCCDAttr(True)
        stage = self.world.stage
        UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(1200.0)
        self.level = level
        self.scene = build(stage, level, atoms)
        self.robot = PandaOmron(self.world, asset, self.scene.materials)
        realism.apply(stage, self.scene, level)
        self.world.reset()
        self.robot.initialize()
        # Second reset, robot placed by offset, settle.
        self.world.reset()
        x0, y0 = self.scene.rooms[level.rooms[0]]
        self.robot.reset(np.array([x0 + DOOR_X, y0 + TRAVEL_ROW]) - START_POSITION[:2])
        self.robot.apply(self.robot.home, self.robot.initial_gripper, 0.0, 0.0)
        for _ in range(120):
            self.world.step(render=False)
        self.bridge = Bridge(level, self.scene)
        # Every moving part (joint measured from its body) and every keypad key.
        self.movers = {}
        self.screw_parents = {}
        for name, part in self.scene.parts.items():
            if part.kind == "keypad":
                for i in range(len(part.keys)):
                    root = f"{part.root}Key{i}"
                    self.movers[root] = ("button", root, "/World/Joints/" + root[len("/World/Parts/"):])
            elif part.joint:
                self.movers[part.root] = (part.kind, part.root, part.joint)
                if part.kind == "unscrew":
                    self.movers[part.screw_root] = ("screw", part.screw_root, part.screw_joint)
                    self.screw_parents[part.screw_root] = part.root
                    self.movers[part.screw_head_root] = ("screw_head", part.screw_head_root, part.screw_rotation_joint)
                    self.screw_parents[part.screw_head_root] = part.screw_root
            if part.style == "handle":
                self.movers[part.root + "Handle"] = ("handle", part.root + "Handle", part.joint + "Handle")
            if part.gate_joint:
                self.movers[part.root + "Gate"] = ("dial", part.root + "Gate", part.gate_joint)
        self.doors = [part for part in self.scene.parts.values() if part.kind == "door"]
        self.scales = [part for part in self.scene.parts.values() if part.kind == "scale"]
        self.latches = [part for part in self.scene.parts.values() if part.gate_joint]
        self.outlets = [part for part in self.scene.parts.values() if part.kind == "outlet"]
        self.portables = [n for n, k in self.scene.kinds.items() if k == "portable"]
        self.laser_targets = []
        for inst in level.instances:
            if inst.atom == "laser_reveal":
                self.laser_targets.append((inst.id, self.scene.parts[dict(inst.bind)["mirror"]]))
        self.uv_targets = []
        for inst in level.instances:
            if inst.atom == "uv_reveal":
                bind = dict(inst.bind)
                sheet = self.scene.parts[bind["sheet"]]
                count = len(dict(inst.params)["content"])
                # Centres of the printed glyphs, using code_card's layout.
                offsets = P.UV_PRINT_WIDTH * (np.arange(1, count + 1) / (count + 1) - 0.5)
                targets = np.tile(sheet.point, (count, 1))
                targets[:, 0] += offsets
                self.uv_targets.append((bind["lamp"], sheet.name, targets))
        self.prims = {root: SingleRigidPrim(root) for root in
                      list(self.movers) + [P._body(n) for n in self.portables]}
        for prim in self.prims.values():
            prim.initialize()
        self.rest = {root: prim.get_world_pose() for root, prim in self.prims.items()}
        # A door that starts open (an airlock's other door) swings open on its motor, measured from the shut rest
        # pose, before the bridge first reads the state.
        opened = [self.scene.parts[f[1]] for f in level.initial if f[0] == "open" and self.scene.kinds.get(f[1]) == "door"]
        for part in opened:
            part.unlock()
        for _ in range(OPEN_STEPS):
            if all(abs(self._joint("door", part.root)) >= P.DOOR_OPEN for part in opened):
                break
            self.world.step(render=False)
        else:
            raise RuntimeError(f"doors {[p.name for p in opened]} did not swing open at the start")
        self.turns = {}
        self.last_angle = {}
        self.screw_head_raw = {}
        self.screw_head_angles = {}
        self.pressed = set()
        self.time = 0.0
        self.sample = self._sample()
        self.symbolic = self.bridge.step(self.sample)

    def body(self, name):
        return self.prims[P._body(name)].get_world_pose()

    def _joint(self, kind, root):
        if kind in ("screw", "screw_head"):
            parent = self.screw_parents[root]
            p, q = self.prims[root].get_world_pose()
            pp, pq = self.prims[parent].get_world_pose()
            p0, q0 = self.rest[root]
            pp0, pq0 = self.rest[parent]
            parent_rotation = Rotation.from_quat(np.asarray(pq)[[1, 2, 3, 0]])
            parent_rest_rotation = Rotation.from_quat(np.asarray(pq0)[[1, 2, 3, 0]])
            if kind == "screw_head":
                local = parent_rotation.inv() * Rotation.from_quat(np.asarray(q)[[1, 2, 3, 0]])
                rest = parent_rest_rotation.inv() * Rotation.from_quat(np.asarray(q0)[[1, 2, 3, 0]])
                x, y, z, w = (rest.inv() * local).as_quat()
                return math.degrees(2 * math.atan2(y, w))
            local = parent_rotation.inv().apply(p - pp)
            local0 = parent_rest_rotation.inv().apply(p0 - pp0)
            return float(local[1] - local0[1])
        p, q = self.prims[root].get_world_pose()
        p0, q0 = self.rest[root]
        axis = np.array(AXES[kind])
        if kind in LINEAR:
            return float(np.dot(p - p0, axis))
        return _relative_angle(q, q0, axis)

    def _uv_lit(self, pose, targets):
        position, quat = pose
        rotation = Rotation.from_quat(quat[[1, 2, 3, 0]])
        lens = position + rotation.apply(P.UV_LENS)
        rays = targets - lens
        if rays[0, 1] <= 0:   # the print faces the room (-Y)
            return False
        lengths = np.linalg.norm(rays, axis=1)
        if max(lengths) > 0.65:
            return False
        directions = rays / lengths[:, None]
        if min(directions @ rotation.apply((1, 0, 0))) < math.cos(math.radians(P.UV_HALF_ANGLE)):
            return False
        query = get_physx_scene_query_interface()
        return not any(query.raycast_any(tuple(lens), tuple(direction), float(length))
                       for direction, length in zip(directions, lengths))

    def _sample(self):
        joints, pressed = {}, set()
        for root, (kind, _, joint) in self.movers.items():
            value = self._joint(kind, root)
            if kind == "screw_head":
                previous = self.screw_head_raw.get(joint)
                if previous is None:
                    self.screw_head_raw[joint] = value
                    self.screw_head_angles[joint] = 0.0
                else:
                    delta = (value - previous + 180.0) % 360.0 - 180.0
                    self.screw_head_angles[joint] += delta
                    self.screw_head_raw[joint] = value
                value = self.screw_head_angles[joint]
            joints[joint] = value
            if kind == "crank":
                last = self.last_angle.get(joint, 0.0)
                self.turns[joint] = self.turns.get(joint, 0.0) + ((value - last + 180.0) % 360.0 - 180.0) / 360.0
                self.last_angle[joint] = value
            # Hysteresis: a key bottomed out by a jittering fingertip would otherwise count several presses.
            on = 0.0045 if "Key" in root else 0.007
            if kind == "button" and value >= (on / 2 if root in self.pressed else on):
                pressed.add(root)
        for root in pressed - self.pressed:
            self.bridge.press(root)
        self.pressed = pressed
        hand = self.robot.hand_position()
        basket = np.linalg.inv(self.robot.basket.matrix())
        bodies, poses, carried = {}, {}, set()
        for root in self.movers:
            poses[root] = self.prims[root].get_world_pose()
        half = self.robot.basket.inner_size / 2
        for name in self.portables:
            poses[name] = self.body(name)
            p = poses[name][0]
            bodies[P._body(name)] = tuple(p.tolist())
            local = (basket @ np.r_[p, 1])[:3]
            in_basket = abs(local[0]) < half[0] and abs(local[1]) < half[1] and 0 < local[2] < 2 * half[2]
            if in_basket or np.linalg.norm(p - hand) < CARRY_RADIUS:
                carried.add(name)
        base, _ = self.robot.pose()
        query = get_physx_scene_query_interface()
        laser_hits = set()
        for instance_id, part in self.laser_targets:
            position, quaternion = self.prims[part.root].get_world_pose()
            hit, point = laser.hit(part.laser_spec, position, quaternion, query.raycast_any)
            part.laser_feedback(hit, point)
            if hit:
                laser_hits.add(instance_id)
        sample = {"time_s": self.time, "joints": joints, "bodies": bodies, "poses": poses, "pressed": pressed, "turns": dict(self.turns),
                  "robot": tuple(base.tolist()), "carried": carried,
                  "lit_sheets": {sheet for lamp, sheet, targets in self.uv_targets if self._uv_lit(poses[lamp], targets)},
                  "laser_hits": laser_hits, "scale_loads": {}, "scale_supported": {}, "scale_correct": {},
                  "scale_contacts": {}}
        if self.scales:
            headers, contact_data = get_physx_simulation_interface().get_contact_report()
            for part in self.scales:
                sample["scale_contacts"][part.name] = _scale_contact_report(
                    headers, contact_data, P._body(part.item), part.root + "/Platform")
                mass, supported, correct = part.update(sample)
                sample["scale_loads"][part.name] = mass
                sample["scale_supported"][part.name] = supported
                sample["scale_correct"][part.name] = correct
        return sample

    def step(self, arm, gripper, linear=0.0, angular=0.0, lateral=0.0):
        self.robot.apply(arm, gripper, linear, angular, lateral)
        for _ in range(SUBSTEPS):
            self.world.step(render=False)
            self.time += DT
        self.sample = self._sample()
        for part in self.latches:
            part.interlock(self.sample)
        for part in self.outlets:
            part.retain(self.sample)
        # an unlocked automatic door opens for the chassis near it (a one-way door only from its entry room, and shuts
        # and latches once the chassis is through and clear of its swing), a handle door's latch frees with its lever down
        base = np.array(self.sample["robot"][:2])
        room = self.bridge.room_of(base)
        for part in self.doors:
            near = np.linalg.norm(base - part.seat[:2])
            if part.armed and (part.style == "auto" or part.style == "oneway" and room == part.entry) \
                    and near < P.AUTO_REACH and not part.in_swing(base):
                part.open()
            elif part.passing and room != part.entry and near > P.SWING_CLEAR:
                part.shut()
            elif part.shutting and abs(self.sample["joints"][part.joint]) < SHUT:
                part.latch()
                part.shutting, part.armed = False, True
            elif part.armed and part.style == "handle" and self.sample["joints"][part.joint + "Handle"] >= P.HANDLE_TURNED:
                part.free()
        self.symbolic = self.bridge.step(self.sample)
        return self.state()

    def state(self):
        base, yaw = self.robot.pose()
        return {"time_s": self.time, "base_position": base.tolist(), "base_yaw_rad": yaw,
                "eef_position": self.robot.hand_position().tolist(), "symbolic": self.symbolic,
                "joints": self.sample["joints"], "turns": self.sample["turns"], "carried": self.sample["carried"],
                "fired": list(self.bridge.fired), "laser_hits": set(self.sample["laser_hits"])}
