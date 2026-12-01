# Omron mobile base

`omron.usdc` is converted from `meshes/omron_mobile_base/omron_0.obj` to `omron_7.obj` of
[robosuite](https://github.com/ARISE-Initiative/robosuite/tree/5ce6643f3092639d08f7b0f90ed1c6a84f50552c/robosuite/models/assets/bases)
(commit `5ce6643`), keeping vertices, triangles and vertex normals; the material colors come from `omron_mobile_base.xml`
of the same commit. License: `LICENSE` (MIT).

RoboEscape mounts the NVIDIA Franka Panda on this base in Isaac Sim. The base moves on world X/Y prismatic joints and a
yaw joint driven by force-limited velocity commands, and brakes with a force-limited position drive when stopped. The
arm is mounted 0.80 m high, 0.21 m ahead of the yaw axis. The basket on the base is part of RoboEscape.

The left, right and wrist cameras (480x360 each) follow the poses of
[RoboCasa `camera_utils.py`](https://github.com/robocasa/robocasa/blob/4f8a2980def75a55dff96b990745b83540425f09/robocasa/utils/camera_utils.py)
(license `LICENSE.robocasa`, MIT); the left camera is pitched down 48 degrees instead of 32.5 so the basket stays in view.
The left and right cameras have a 60-degree vertical field of view, the wrist camera 75 degrees.
