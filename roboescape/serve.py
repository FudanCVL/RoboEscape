"""Isaac process exposing the robot tools (roboescape.interface.TOOLS: motor commands for base, arm and gripper) on a
procedural level over loopback HTTP.

A model harness (agents.codex, agents.claude_code, agents.antigravity) drives the robot through these tools; the bridge judges the
episode with the same symbolic goal as the reference controller. Outputs in --output:
episode.mp4 (see roboescape.recording), actions.jsonl (each call with the symbolic state after it), verdict.json.

  OMNI_KIT_ACCEPT_EULA=YES python -m roboescape.serve --level data/levels/basic/gen-601-0000.yaml --output runs/play01
"""

import argparse
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import math
from pathlib import Path

from roboescape import FRANKA, gpu_slot
from roboescape.interface import TOOLS

TILT_LIMIT = math.radians(20)
REFLEX_M = 0.002   # a robot collider pressed this deep into the scene stops the arm or base where it is
CAMERA_VIEW = (480, 360)   # each camera in the observation image


class PlaySession:
    def __init__(self, asset, level, atoms, output):
        import numpy as np
        from isaacsim.core.utils.rotations import quat_to_rot_matrix
        from omni.physx import get_physx_interface
        from roboescape.realism.contacts import ContactTracker
        from roboescape.procedural_room import ProceduralRoom
        from roboescape.recording import Recorder

        self.room = ProceduralRoom(asset, level, atoms)
        self.level = level
        self.output = output
        self.arm = self.room.robot.commanded_arm.copy()
        self.gripper = self.room.robot.initial_gripper
        self.reset_position, reset_orientation = self.room.robot.chassis.get_world_pose()
        self.reset_rotation = quat_to_rot_matrix(reset_orientation)
        self.actions = (output / "actions.jsonl").open("w")
        self.finished = False
        self.solved_at = None
        self.max_tilt = 0.0
        self.calls = 0
        self.recorder = Recorder(self.room, output / "episode.mp4")
        self.contacts = ContactTracker([self.room.scene.parts[n].root for n in self.room.portables], self.room.movers)
        self.contact_phase = "initial"
        self.contact_subscription = get_physx_interface().subscribe_physics_on_step_events(
            self.record_contacts, pre_step=False, order=0)
        self.observations = 0
        self.np = np
        self.advance(0.1)

    def record_contacts(self, dt):
        self.contacts.observe(self.room.time + dt, self.contact_phase, self.calls)

    def pose(self):
        from scipy.spatial.transform import Rotation
        from isaacsim.core.utils.rotations import quat_to_rot_matrix

        robot = self.room.robot
        hand, rotation = robot.hand_pose()
        base, orientation = robot.chassis.get_world_pose()
        matrix = quat_to_rot_matrix(orientation)
        return base, matrix, matrix.T @ (hand - base), Rotation.from_matrix(matrix.T @ rotation)

    def advance(self, seconds, linear=0.0, angular=0.0, lateral=0.0, arm_path=None):
        from scipy.spatial.transform import Rotation
        from roboescape.robots.common import IKFailure

        frames = round(seconds * 30)
        completed = 0
        if arm_path is not None:
            start_position, start_rotation, target_position, target_rotation = arm_path
            start_rotation = Rotation.from_matrix(start_rotation)
            rotation_vector = (Rotation.from_matrix(target_rotation) * start_rotation.inv()).as_rotvec()
        for frame in range(frames):
            if arm_path is not None:
                fraction = (frame + 1) / frames
                position = start_position + fraction * (target_position - start_position)
                rotation = Rotation.from_rotvec(fraction * rotation_vector) * start_rotation
                try:
                    self.arm = self.room.robot.solve(position, rotation.as_quat()[[3, 0, 1, 2]])
                except IKFailure:
                    return completed, "unreachable"
            state = self.room.step(self.arm, self.gripper, linear, angular, lateral)
            step = self.contacts.finish_control(self.room.time, self.contact_phase, self.calls)
            completed += 1
            contacts = step["contacts"] if step else ()   # finish_control returns None for some control steps
            pressed = [row["object_path"] for row in contacts if row["category"] == "robot" and row["depth_m"] > REFLEX_M]
            # Collision reflex, as the real arm's: hold the measured joints instead of driving through the contact.
            if any(path.startswith("/World/Robot/Franka/") for path in pressed):
                robot = self.room.robot
                self.arm = robot.articulation.get_joint_positions()[robot.arm_indices]
                robot.commanded_arm = self.arm.copy()
                if arm_path is not None:
                    self.record(state)
                    self.room.robot.apply(self.arm, self.gripper, 0, 0)
                    return completed, "contact"
            # Bumper: the base stops against anything but the floor and the items it carries.
            if (linear or angular or lateral) and any(
                    row["category"] == "robot" and row["depth_m"] > REFLEX_M and row["object_path"].startswith("/World/Robot/Chassis")
                    and row["other_path"] != "/World/Floor" and not row["other_path"].startswith(self.contacts.portable_roots)
                    for row in contacts):
                self.record(state)
                self.room.robot.apply(self.arm, self.gripper, 0, 0)
                return completed, "contact"
            self.record(state)
        self.room.robot.apply(self.arm, self.gripper, 0, 0)
        return completed, None

    def record(self, state):
        if self.solved_at is None and self.room.bridge.solved(state["symbolic"]):
            self.solved_at = state["time_s"]
        up = self.pose()[1][:, 2]
        self.max_tilt = max(self.max_tilt, math.acos(min(1.0, float(up[2]))))
        self.recorder.frame()

    def observe(self):
        import numpy as np
        from PIL import Image
        from roboescape.realism import sensor

        robot = self.room.robot
        base, matrix, position, rotation = self.pose()
        reset_position = self.reset_rotation.T @ (base - self.reset_position)
        reset_rotation = self.reset_rotation.T @ matrix
        q = rotation.as_quat()
        state = {"arm_joint_positions_rad": robot.articulation.get_joint_positions()[robot.arm_indices].tolist(),
                 "arm_joint_velocities_rad_s": robot.articulation.get_joint_velocities()[robot.arm_indices].tolist(),
                 **robot.proprioception(),
                 "eef_base_position_m": position.tolist(), "eef_base_quaternion_wxyz": q[[3, 0, 1, 2]].tolist(),
                 "base_pose_reset_xy_yaw": [float(reset_position[0]), float(reset_position[1]),
                                            math.atan2(reset_rotation[1, 0], reset_rotation[0, 0])]}
        # Only the three robot cameras enter observations; the overview is for video review.
        camera_order = ["left", "right", "wrist"]
        # the robot sees through the realism sensor model (noise seeded by camera and observation index)
        self.observations += 1
        cameras = [Image.fromarray(sensor.apply(np.asarray(Image.fromarray(self.recorder.cameras[n].get_rgba()[:, :, :3])
                                                           .resize(CAMERA_VIEW, Image.LANCZOS)), n, self.observations))
                   for n in camera_order]
        grid = Image.new("RGB", (3 * CAMERA_VIEW[0], CAMERA_VIEW[1]))
        for i, view in enumerate(cameras):
            grid.paste(view, (i * CAMERA_VIEW[0], 0))
        data = io.BytesIO()
        grid.save(data, format="JPEG", quality=85)
        observation = {"proprioception": state, "camera_order": camera_order,
                       "image": base64.b64encode(data.getvalue()).decode()}
        return observation

    def execute(self, name, args):
        """Run one tool call and log it to actions.jsonl with the symbolic state after it (the facts, the atoms fired
        so far and the portables on the floor), from which progress per call is computed offline."""
        self.calls += 1
        self.contact_phase = name
        start = self.room.time
        result = self.run(name, args)
        self.actions.write(json.dumps({"tool": name, "arguments": args, "time_s": start, "fired": len(self.room.bridge.fired),
                                       "symbolic": sorted([str(v) for v in fact] for fact in self.room.symbolic),
                                       "floor": self.floor()}) + "\n")
        self.actions.flush()
        return result

    def floor(self):
        """The portables lying on the floor, out of the arm's reach."""
        return sorted(n for n in self.room.portables if self.room.body(n)[0][2] < 0.3)

    def run(self, name, args):
        from scipy.spatial.transform import Rotation

        if name == "finish":   # the harness keeps "escaped" from the model
            self.finished = True
            return {"finished": True, "escaped": self.solved_at is not None and self.max_tilt <= TILT_LIMIT}
        if name == "arm":
            base, matrix, position, rotation = self.pose()
            target = base + matrix @ (position + self.np.array(args["delta_m"]))
            target_rotation = matrix @ (Rotation.from_euler("xyz", args["rotation_rad"]) * rotation).as_matrix()
            completed, stop = self.advance(
                args["seconds"], arm_path=(base + matrix @ position, matrix @ rotation.as_matrix(), target, target_rotation))
            if stop == "contact":
                message = f"Arm stopped on contact after {completed} control frames; partial motion executed."
                return {"control_error": message, **self.observe()}
            if stop:
                message = ("Requested relative arm pose is unreachable; no motion executed." if completed == 0 else
                           f"Relative arm pose became unreachable after {completed} control frames; partial motion executed.")
                return {"control_error": message, **self.observe()}
        elif name == "base":
            completed, stop = self.advance(args["seconds"], args["linear"], args["angular"], args["lateral"])
            if stop:
                message = f"Base stopped on contact after {completed} control frames; partial motion executed."
                return {"control_error": message, **self.observe()}
        elif name == "gripper":
            self.gripper = self.room.robot.gripper_target(args)
            self.advance(args["seconds"])
        elif name == "wait":
            self.advance(args["seconds"])
        return self.observe()

    def close(self):
        self.contact_subscription = None
        (self.output / "contacts.json").write_text(json.dumps(self.contacts.summary(), indent=2))
        self.actions.close()
        self.recorder.close()
        tipped = self.max_tilt > TILT_LIMIT
        verdict = {"level": self.level.id, "robot": "PandaOmron", "tier": "motor", "base_control": "planar_xy_yaw",
                   "camera_order": list(self.recorder.cameras),
                   "solved": self.solved_at is not None and not tipped,
                   "reached_goal_at_s": self.solved_at, "max_tilt_deg": round(math.degrees(self.max_tilt), 2),
                   "tipped": tipped, "sim_time_s": self.room.time, "tool_calls": self.calls,
                   "fired": list(self.room.bridge.fired), "bypass": self.room.bridge.bypass,
                   # for failure analysis: the final symbolic state, and the portables the arm can no longer reach
                   "symbolic": sorted([str(v) for v in fact] for fact in self.room.symbolic),
                   "floor": self.floor()}
        verdict["wrong_codes"] = dict(self.room.bridge.wrong)
        (self.output / "verdict.json").write_text(json.dumps(verdict, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, default=FRANKA, help="Franka Panda USD")
    parser.add_argument("--level", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8419)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    from isaacsim import SimulationApp
    gpu_slot.hold(args.gpu)
    app = SimulationApp({"headless": True, "multi_gpu": False, "active_gpu": args.gpu, "physics_gpu": args.gpu,
                         "renderer": "RaytracedLighting", "limit_cpu_threads": 16})
    from jsonschema import validate, ValidationError
    from roboescape.tasks.check import ATOMS
    from roboescape.tasks.schema import load_atoms, load_level

    atoms = load_atoms(ATOMS)
    session = PlaySession(args.asset, load_level(args.level, atoms), atoms, args.output)
    schemas = {t["name"]: t["inputSchema"] for t in TOOLS}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            name, parameters = request["tool"], request["arguments"]
            try:
                validate(parameters, schemas[name])
            except ValidationError as error:
                response = {"control_error": error.message}
            else:
                response = session.execute(name, parameters)
            data = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        print("ROBOT_API_READY", flush=True)
        while not session.finished:
            server.handle_request()
    session.close()
    app.close()


if __name__ == "__main__":
    main()
