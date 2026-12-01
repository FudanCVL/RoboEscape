"""Atom contracts that must hold in the text world (the physical bridge shares World(knowledge=False)).

    PYTHONPATH=. python3 -m pytest tests -q
"""

import yaml

from roboescape.tasks.check import ATOMS
from roboescape.tasks.schema import load_atoms, load_level
from roboescape.tasks.solver import World, solve
from roboescape.tasks.textenv import TextEnv

ATOM_SPECS = load_atoms(ATOMS)


def level(tmp_path, data):
    path = tmp_path / f"{data['id']}.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True))
    return load_level(path, ATOM_SPECS)


def keypad_level(tmp_path):
    """R1 holds the keypad door to outside; its code shows on a gauge in R2."""
    return level(tmp_path, {
        "id": "keypad", "rooms": ["R1", "R2", "outside"], "layout": {"R1": [0, 0], "R2": [1, 0], "outside": [0, 1]},
        "connections": [{"from": "R1", "to": "R2", "via": None}, {"from": "R1", "to": "outside", "via": "door"}],
        "objects": {"door": {"type": "lockable", "at": "R1", "state": "locked", "hint": "none"},
                    "gauge": {"type": "fixture", "at": "R2"}},
        "instances": [{"id": "keypad_open_1", "atom": "keypad_open", "bind": {"target": "door"}, "params": {"code": "HKF"}},
                      {"id": "gauge_reveal_2", "atom": "gauge_reveal", "bind": {"valve": "gauge"}, "params": {"content": "HKF"}}],
        "initial": [["in", "robot", "R1"]], "goal": ["in", "robot", "outside"]})


def test_keypad_opens_on_the_right_code_without_its_clue(tmp_path):
    env = TextEnv(keypad_level(tmp_path), ATOM_SPECS)
    assert env.step("输入 door HKF").startswith("成功")
    assert env.step("move outside").startswith("成功")
    assert env.done()


def test_keypad_ignores_a_wrong_code_even_after_its_clue(tmp_path):
    env = TextEnv(keypad_level(tmp_path), ATOM_SPECS)
    env.step("move R2")
    assert env.step("转 gauge").startswith("成功")
    env.step("move R1")
    assert env.step("输入 door HKX") == "没有效果"
    assert env.step("move outside") == "没有效果"


def test_keypad_jams_after_five_wrong_codes(tmp_path):
    env = TextEnv(keypad_level(tmp_path), ATOM_SPECS)
    for _ in range(5):
        assert env.step("输入 door HKX") == "没有效果"
    assert env.step("输入 door HKF") == "密码锁已锁死"


def test_plans_still_read_the_clue_first(tmp_path):
    plan = solve(keypad_level(tmp_path)).plan
    atoms = [step[1] for step in plan if step[0] == "atom"]
    assert atoms.index("gauge_reveal_2") < atoms.index("keypad_open_1")


def test_airlock_relocks_when_the_other_door_opens_again(tmp_path):
    """R1 -(outer, open)- R2 -(inner, airlock)- outside: shut the outer door, the inner one opens; open the outer
    door again and the inner one locks."""
    lv = level(tmp_path, {
        "id": "airlock", "rooms": ["R1", "R2", "outside"], "layout": {"R1": [0, 0], "R2": [0, 1], "outside": [0, 2]},
        "connections": [{"from": "R1", "to": "R2", "via": "outer"}, {"from": "R2", "to": "outside", "via": "inner"}],
        "objects": {"outer": {"type": "lockable", "at": "R1", "state": "open", "hint": "none"},
                    "inner": {"type": "lockable", "at": "R2", "state": "locked", "hint": "none"}},
        "instances": [{"id": "close_door_1", "atom": "close_door", "bind": {"door": "outer"}, "params": {}},
                      {"id": "interlock_open_2", "atom": "interlock_open", "bind": {"door": "inner", "other": "outer"},
                       "params": {}}],
        "initial": [["in", "robot", "R1"]], "goal": ["in", "robot", "outside"]})
    env = TextEnv(lv, ATOM_SPECS)
    close, interlock = env.command(("atom", "close_door_1")), env.command(("atom", "interlock_open_2"))
    env.step("move R2")
    assert env.step(interlock) == "没有效果"   # the outer door still open
    assert env.step(close).startswith("成功")
    assert env.step(interlock).startswith("成功")
    world = World(lv, knowledge=False)
    reopened = env.state - {("locked", "outer")} | {("open", "outer")}
    assert ("locked", "inner") in world.settle(reopened) and ("open", "inner") not in world.settle(reopened)
