"""PandaOmron reset pose; chassis origin is its yaw axis at floor level."""

import numpy as np


START_POSITION = np.array([0.8, -0.75, 0.0])


HOME = np.array([0, -0.65, 0, -2.45, 0, 1.8, 0.78])


# robosuite's Omron torso lift (joint_torso_height, range 0-0.34 m), held fixed. At 0.10 the arm mount
# sits at 0.80 m, where forward grasps cover the parts' 0.6-1.15 m heights (0.90 m left the levers out of reach).
TORSO_LIFT = 0.10
# panda_link0 in the chassis frame: ahead of the yaw axis, on top of the Omron column
ARM_MOUNT = np.array([0.21, 0.0, 0.70 + TORSO_LIFT])
