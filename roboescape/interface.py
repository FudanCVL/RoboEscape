"""Public robot controls. This module contains no room-specific information."""


def number(low, high):
    return {"type": "number", "minimum": low, "maximum": high}


def vector(limit):
    return {"type": "array", "items": number(-limit, limit), "minItems": 3, "maxItems": 3}


def tool(name, description, properties):
    return {"type": "function", "name": name, "description": description,
            "inputSchema": {"type": "object", "properties": properties,
                            "required": list(properties), "additionalProperties": False}}


TOOLS = [
    tool("observe", "Read three robot camera views in one image, from left to right: left scene, right scene, wrist; and robot proprioception. No simulation time passes.", {}),
    tool("base", "Drive planar base; +linear is forward, +lateral is left, +angular turns left. Translation is in the current body frame. Stops after duration, then observes.",
         {"linear": number(-0.3, 0.3), "lateral": number(-0.3, 0.3), "angular": number(-0.8, 0.8), "seconds": number(0.1, 5)}),
    tool("arm", "Move gripper relative to its CURRENT pose. delta_m and rotation_rad are in the BASE frame: x forward, y left, z up; rotations are extrinsic XYZ radians. Keeps base stopped. Then observes.",
         {"delta_m": vector(0.4), "rotation_rad": vector(1.57), "seconds": number(0.2, 5)}),
    tool("gripper", "Set total finger opening in meters, execute for duration, then observe.",
         {"width_m": number(0, 0.08), "seconds": number(0.1, 3)}),
    tool("wait", "Hold arm and gripper with base stopped, then observe.", {"seconds": number(0.1, 5)}),
    tool("finish", "End this attempt when you think you have escaped or cannot continue. No answer or score is returned.", {}),
]

# A motor attempt's robot tool calls scale with the level (user decision 2026-11-18): a base for looking around plus an
# allowance per reference action, less for walking to the next room than for working a mechanism or carrying an item.
# 100 per action: in the 2026-11-19 pilots at 60, gpt-6.2-sol's solved attempts used up to 58 per action.
MOTOR_BASE, MOTOR_MOVE, MOTOR_ACTION = 60, 20, 100


def motor_budget(plan):
    """Robot tool calls for a motor attempt at a level whose reference plan (roboescape.tasks.solver) is ``plan``."""
    return MOTOR_BASE + sum(MOTOR_MOVE if action[0] == "move" else MOTOR_ACTION for action in plan)


BASKET_DESCRIPTION = ("An open basket on the left side of your chassis carries objects placed and retrieved "
                      "with the arm and gripper; basket_contents reports anonymous IDs of bodies whose centers "
                      "are inside its 0.36 x 0.20 x 0.10 m interior.")

KEYPAD_TRIES = 5   # wrong codes a keypad takes before it jams (text and motor tiers)

# Facility conventions every agent is told (text, skill and motor tiers): what the scenery signals, not how to solve.
RULES_ZH = """密室的规矩：
- 门上方有红、绿两盏指示灯：红灯亮是锁着，绿灯亮是已解锁。
- 门上方挂着 ONE WAY 的是单向门：只能从挂 ONE WAY 的一侧打开，人过去后门自动关上锁死，另一侧挂 NO ENTRY，回不来。单向门总在通往出口的路上，门后不是死路；但门后还要用到的物品、线索和这一侧的机关操作，只能在过门前完成，所以过门前先把这一侧能拿的带上、能看的看完、能做的做完。
- 锁上贴有颜色标记时，开它的工具带同样的颜色。
- 压力板只在上面压着重物时让门保持解锁，拿走重物门会重新锁上。
- 按关门按钮会把门关上并重新锁住；气闸门只在另一扇门关严锁上后才解锁，另一扇门再打开时它会重新锁上。
- 密码可能被拆成几段写在不同地方，"_" 表示这一位写在别处，凑齐后输入完整密码；容器里的东西要打开才看得见。
- 带色标的密码锁，它的密码（或其中一段）只写在带同色色标的线索上；色标颜色没有出现在任何密码锁上的线索是假线索。
- 密码锁累计输错 {tries} 次会锁死，再也打不开。""".format(tries=KEYPAD_TRIES)

RULES_EN = """Facility conventions:
- Two lamps above each door: red lit means locked, green lit means unlocked.
- A door with a ONE WAY sign above it opens only from that side; once you are through it shuts and latches, its far
  side reads NO ENTRY and there is no way back. One-way doors always lie on the way to the exit, never into a
  dead end; but whatever the far side still needs (items, clues, mechanisms worked on this side) has to be done
  before going through, so take what you can carry, read what you can and work what you can on this side first.
- A colour patch on a lock matches the colour of the tool that opens it.
- A pressure plate keeps its door unlocked only while a weight rests on it; taking the weight off relocks the door.
- A close-door button shuts and relocks its door; an airlock door unlocks only once the other door is shut and
  locked, and relocks when the other door opens again.
- A code may be split over several clues, "_" marking a digit shown elsewhere; enter the whole code. Closed
  containers must be opened to see inside.
- A keypad with a colour patch takes its code (or each piece of it) only from clues carrying the same colour patch;
  a clue whose colour patch is on no keypad is a decoy.
- A keypad jams for good after {tries} wrong codes in total.""".format(tries=KEYPAD_TRIES)

def motor_task(budget):
    return f"""You control a PandaOmron mobile robot in an unfamiliar physical facility.
Your goal is to get the entire robot outside the facility, then press the outside confirmation button.
{BASKET_DESCRIPTION}
The base can move forward, sideways, and turn; its height, roll, and pitch are physically constrained.
Explore freely. Use the supplied robot tools for all physical interaction.
You receive one RGB image per observation with three views from left to right: left scene camera, right scene camera, wrist camera;
joint angles and velocities, finger opening,
gripper pose relative to the chassis, and ideal robot localization base_pose_reset_xy_yaw:
the robot's planar pose in its reset body frame, with zero position and heading at reset.
Robot localization is noiseless in simulation. Object poses, mechanism and contact states are not supplied.
Distances are meters, angles radians; quaternion order is wxyz. The base frame is x forward,
y left, z up, with its origin at the chassis yaw axis at floor level. Cameras are fixed to the robot.
The hand reaches about 0.4-1.5 m above the floor, up to about 1 m ahead of the base origin and 0.6 m to either side:
anything that falls to the floor is out of reach for good.
Actions are motor commands: contact and imperfect tracking can prevent reaching a target.
Use observations to identify things, experiment, and revise your plan. Small motions and
different viewpoints may help. There are no semantic grasp, object-location, or task-state tools.
{RULES_EN}
You have at most {budget} robot tool calls. Call observe first and finish when done. No human will steer you.
"""
