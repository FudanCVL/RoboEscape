"""Episode video: a fixed top-down view of the whole level on the left; beside it overview / left on the top row,
right / wrist on the bottom row.

Import after SimulationApp starts, with a renderer enabled. Call frame() once per control step.
"""

import subprocess
import time

import numpy as np
from isaacsim.sensors.camera import Camera
from pxr import Gf, UsdGeom


from roboescape.scenes.procedural import HEIGHT, ROOM_X, ROOM_Y
from roboescape.sim.primitives import transform

CUT_Z = 2.05   # level view: below the lintels (2.15 m) and the hanging light panels


class Recorder:
    def __init__(self, room, path):
        self.room = room
        self.cameras = {}
        for name, prim, position, orientation, fovy in room.robot.cameras:
            camera = Camera(prim, resolution=(640, 480))
            camera.initialize()
            transform(room.world.stage.GetPrimAtPath(prim), position, orientation)
            camera.set_clipping_range(0.01, 100)
            camera.set_focal_length(camera.get_vertical_aperture() / (2 * np.tan(np.deg2rad(fovy) / 2)))
            self.cameras[name] = camera
        self.overview = Camera("/World/Overview", resolution=(640, 480))
        self.overview.initialize()
        self.overview_room = None
        self.aim_overview()
        self.level_view = Camera("/World/LevelView", resolution=(960, 960))
        self.level_view.initialize()
        self.aim_level_view()
        # a fresh container compiles the RTX shaders on first use: several renderers starting at once took over 120 s
        deadline = time.monotonic() + 600
        while not all(camera.get_rgba().ndim == 3 for camera in [*self.cameras.values(), self.overview, self.level_view]):
            if time.monotonic() >= deadline:
                raise RuntimeError("Camera initialization did not produce RGB frames")
            room.world.render()
            time.sleep(0.01)
        self.encoder = subprocess.Popen([
            "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", "2240x960", "-r", "30", "-i", "-", "-an", "-c:v", "libx264",
            "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
        ], stdin=subprocess.PIPE)

    def view(self, camera, eye, target):
        xf = UsdGeom.Xformable(self.room.world.stage.GetPrimAtPath(camera.prim_path))
        xf.ClearXformOpOrder()
        xf.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse())
        camera.set_clipping_range(0.05, 100)
        camera.set_focal_length(2.0)

    def aim_overview(self):
        """Security-camera view of the room the robot is in, from under the ceiling near its entrance corner
        (0.6 m in from both walls: closer in, wall-top dressing fills the lower frame black)."""
        x, y = self.room.robot.pose()[0][:2]
        rooms = self.room.scene.rooms
        room = next((r for r, (x0, y0) in rooms.items() if x0 <= x <= x0 + ROOM_X and y0 <= y <= y0 + ROOM_Y),
                    self.overview_room)   # in a doorway: keep the last room
        if room == self.overview_room:
            return
        self.overview_room = room
        x0, y0 = rooms[room]
        self.view(self.overview, (x0 + 0.6, y0 + 0.6, HEIGHT - 0.2), (x0 + ROOM_X * 0.6, y0 + ROOM_Y * 0.75, 0.3))

    def aim_level_view(self):
        """Floor plan of every room from straight above, 40 degree field of view. The near clipping plane sits at
        CUT_Z, so ceilings, light panels and lintels are cut away (RTX here ignores both single-sided culling and
        per-frame visibility toggles)."""
        corners = [(x0 + dx, y0 + dy) for x0, y0 in self.room.scene.rooms.values() for dx in (0, ROOM_X) for dy in (0, ROOM_Y)]
        xs, ys = [c[0] for c in corners], [c[1] for c in corners]
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        height = 0.53 * max(max(xs) - min(xs), max(ys) - min(ys)) / np.tan(np.deg2rad(20))
        xf = UsdGeom.Xformable(self.room.world.stage.GetPrimAtPath(self.level_view.prim_path))
        xf.ClearXformOpOrder()
        xf.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(cx, cy, height), Gf.Vec3d(cx, cy, 0),
                                                        Gf.Vec3d(0, 1, 0)).GetInverse())
        self.level_view.set_clipping_range(height - CUT_Z, height + 1)
        self.level_view.set_focal_length(self.level_view.get_vertical_aperture() / (2 * np.tan(np.deg2rad(20))))

    def frame(self):
        self.aim_overview()
        self.room.world.render()
        left, right, wrist = [self.cameras[n].get_rgba()[:, :, :3] for n in ("left", "right", "wrist")]
        grid = np.vstack([np.hstack([self.overview.get_rgba()[:, :, :3], left]), np.hstack([right, wrist])])
        frame = np.hstack([self.level_view.get_rgba()[:, :, :3], grid])
        self.encoder.stdin.write(frame.tobytes())

    def close(self):
        self.encoder.stdin.close()
        if self.encoder.wait() != 0:
            raise RuntimeError("ffmpeg failed to finalize the episode video")
