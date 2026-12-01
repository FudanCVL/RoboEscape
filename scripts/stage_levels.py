"""Have a language model stage every room of each level: what the room is, which side its entrance table stands on,
which anchor slot each part takes, and which catalogue decor goes where.

    python -m scripts.stage_levels runs/levels/reviewed --output runs/levels/staging --jobs 4

The model sees the room's geometry, its parts (with the mechanisms they serve), the free slots and the decor
catalogue with sizes. Each answer is built on an in-memory USD stage with the props and the dressing (as Isaac would
build it); a staging that does not fit goes back to the model with the error, up to ROUNDS times. Writes
<output>/levels/<level>.yaml (the level with its staging), <output>/<level>.json (the rounds) and
<output>/summary.json; levels that never fit are left out.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

from pxr import Usd, UsdGeom
import yaml

from roboescape.realism import dressing, geometry, library, props
from roboescape.scenes.procedural import (DOOR_X, FLOOR_SLOTS, MIDDLE_SLOTS, ROOM_X, ROOM_Y, SLOTS, TABLE_X, TRAVEL_ROW,
                                          LayoutError, anchor_requests, build, far_doors, template)
from roboescape.tasks.check import ATOMS
from roboescape.tasks.schema import load_atoms, load_level
from scripts.review_levels import Client

ROUNDS = 5
WALLS = ("far", "entrance", "east", "west")

INSTRUCTIONS = """你是密室逃脱的场景美术。关卡已经由符号原子生成、审过，会在 Isaac Sim 里搭成机器人能走能操作的物理房间。
房间尺寸固定、机关的模板固定，你决定每个房间的布置：这是个什么房间（主题），入口桌在东侧还是西侧，每个机关装在哪个锚位，
以及从目录里挑哪些布景、放在哪里。

要求：
- 每个房间有自己的身份，贴合它里面的机关和整关的故事（比如有摇柄、齿轮箱的像机房或工坊，有读卡器、显示屏的像保安室或实验室），
  同一关的房间之间、不同关之间都不要雷同：主题、桌子朝向、机关排布、布景的种类和数量都要有变化。outside 是出口外的走廊或室外，布置从简。
- 布景要像真实房间：墙上 2–5 件挂件，入口区 1–4 件家具，桌子空端 1–4 件小物（不超过可用长度），侧墙凹位 0–2 件低矮件；
  房间中部留给机器人通行，不放布景。物件从目录选，同一房间可以重复用同一种但不要堆砌。
- 机关排布可以表达因果（相关的机关挨着），但不要让排布暗示错误的联系，也不要遮挡线索。
- 只能用给出的锚位编号和目录名；每个需要锚位的部件占一个锚位，同一房间内互不重复。
- 几何由程序校验；如果收到校验错误，按错误改动相关部分重新给出完整方案。

theme 用中文短语写房间身份（如“夜班保安室”）。只输出符合 schema 的 JSON。"""


def schema(level):
    """The level's own answer schema: every room by name, every anchored part of a room by name with its legal slots."""
    item = lambda zone: {"type": "string", "enum": sorted(dressing.CATALOGUE[zone])}
    obj = lambda props: {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}
    at = {"type": "number", "minimum": 0, "maximum": 1}
    requests = anchor_requests(level)
    room = lambda name: obj({
        "theme": {"type": "string"}, "table": {"type": "string", "enum": ["east", "west"]},
        "anchors": obj({part: {"type": "string", "enum": list(SLOTS) if row == "wall" else list(FLOOR_SLOTS)}
                        for part, row, _ in requests[name]}),
        "wall_decor": {"type": "array", "items": obj({"item": item("wall"), "wall": {"type": "string", "enum": list(WALLS)}, "at": at})},
        "side_decor": {"type": "array", "items": obj({"wall": {"type": "string", "enum": ["east", "west"]}, "item": item("floor")})},
        "entrance_decor": {"type": "array", "items": obj({"item": item("furniture"),
                                                            "wall": {"type": "string", "enum": ["entrance", "east", "west"]}, "at": at})},
        "table_decor": {"type": "array", "items": item("table")}})
    return obj({"rooms": obj({name: room(name) for name in level.rooms})})


def catalogue_text():
    lines = ["布景目录（宽 × 深 × 高，米；挂件只有宽 × 高）："]
    for name, (asset, z0) in dressing.CATALOGUE["wall"].items():
        w, _, h = dressing.footprint(asset, "+x")
        lines.append(f"- wall {name}: {w:.2f} × {h:.2f}，下沿离地 {z0} m")
    for zone in ("floor", "furniture"):
        for name, (stack, front) in dressing.CATALOGUE[zone].items():
            w, d, h = dressing.stack_footprint(stack, front)
            lines.append(f"- {zone} {name}: {w:.2f} × {d:.2f} × {h:.2f}")
    for name, asset in dressing.CATALOGUE["table"].items():
        size = library.asset_bounds(asset)[0]
        lines.append(f"- table {name}: {size[0]:.2f} × {size[1]:.2f} × {size[2]:.2f}")
    return "\n".join(lines)


def neighbour_walls(level, room):
    """wall -> (other room, door or None) for the room's doorways."""
    c, r = level.layout[room]
    sides = {(c, r + 1): "far", (c, r - 1): "entrance", (c + 1, r): "east", (c - 1, r): "west"}
    out = {}
    for a, b, via, _ in level.connections:
        for here, there in ((a, b), (b, a)):
            if here == room:
                out[sides[level.layout[there]]] = (there, via)
    return out


def render(level, atoms):
    uses = {}
    for inst in level.instances:
        for role, obj in inst.bind:
            uses.setdefault(obj, []).append(f"{inst.id}（{atoms[inst.atom].description}；角色 {role}）")
    location = {f[1]: f[2] for f in level.initial if f[0] == "at"}
    requests, far = anchor_requests(level), far_doors(level)
    lines = [f"关卡 {level.id}：{len(level.rooms)} 个房间，机器人从 {next(f[2] for f in level.initial if f[:2] == ('in', 'robot'))} 出发。",
             f"每个房间 {ROOM_X} × {ROOM_Y} m，x 向东、y 向北。南墙（entrance，y=0）一侧是入口区，机器人沿 y={TRAVEL_ROW} 的通行行横穿，"
             f"门洞在南北墙的 x={DOOR_X}、东西墙的 y={TRAVEL_ROW}，门洞前 1 m 宽的通道必须空着。",
             f"入口桌 1.2 × 0.4 m，中心在 x={TABLE_X}（east）或 x={ROOM_X - TABLE_X:.1f}（west），靠南墙；桌上内端放可拿取物品，外端放桌面小物。",
             "所有需要锚位的机关都沿北墙（far）一字排开，每个锚位一个：" + "，".join(f"{k} x={v}" for k, v in SLOTS.items())
             + f"。墙面机关装在墙上；地面机关（柜子、抽屉、插座、压板、齿轮箱）立在贴墙的台座上，只能用 {'/'.join(FLOOR_SLOTS)}；"
             f"{'/'.join(MIDDLE_SLOTS)} 在北墙有门洞时不可用；柜子和抽屉打开后会挡住相邻锚位的工位，所以它们两侧的锚位不能放墙面机关。"
             "房间中部是机器人的通道，不放任何东西。墙挂件放在指定墙上 at（0 为西端或南端，1 为东端或北端）附近，"
             "并避开机关所在的整列竖直范围；侧墙凹位在 y=2.15–2.75。入口区家具靠南墙（避开门道和桌子）或侧墙南段。", ""]
    for room in level.rooms:
        doors = neighbour_walls(level, room)
        door_text = "；".join(f"{w} 墙通 {o}（{'门 ' + v if v else '敞开'}）" for w, (o, v) in doors.items()) or "无"
        lines.append(f"## 房间 {room}：门洞 {door_text}{'；北墙中段被门占用' if room in far else ''}")
        for name, row, kind in requests[room]:
            base = name.split(" ")[0]
            purpose = "；".join(uses.get(base, [])) if base in level.objects else \
                next((f"{i.id}（{atoms[i.atom].description}）" for i in level.instances if i.id == base), "")
            lines.append(f"- 需要{'墙面' if row == 'wall' else '地面'}锚位：「{name}」模板 {kind}；{purpose}")
        portables = [n for n in level.objects if location[n] == room and template(level, n) == "portable"]
        held = [n for n in level.objects if location.get(n) in level.objects and location[location[n]] == room]
        free = (0.6 if not portables else 0.45 - 0.15 * (len(portables) - 1) - 0.12) + 0.57   # as dressing.table_decor
        lines.append(f"- 桌上可拿取物 {len(portables)} 件{'（' + '、'.join(portables) + '）' if portables else ''}，"
                     f"桌面小物可用长度约 {free:.2f} m；容器内物品 {len(held)} 件")
        lines.append("")
    lines.append(catalogue_text())
    return "\n".join(lines)


def check(level, atoms):
    """Build the level with its props and dressing on a plain USD stage, as Isaac would."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    scene = build(stage, level, atoms)
    props.apply(stage, scene, level)
    geometry.apply(stage)
    dressing.apply(stage, scene, level)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("levels", type=Path, help="directory of level YAML files")
    parser.add_argument("--model", default="gpt-6.2-astra")
    parser.add_argument("--effort", default="medium", help="reasoning effort for the responses API")
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    (args.output / "levels").mkdir(parents=True)
    atoms = load_atoms(ATOMS)
    client = Client(args.model, args.effort)

    def one(path):
        data = yaml.safe_load(path.read_text())
        level = load_level(path, atoms)
        prompt = render(level, atoms)
        rounds, start = [], time.time()
        answer_schema = schema(level)
        for _ in range(ROUNDS):
            answer = client.ask(INSTRUCTIONS, answer_schema, prompt + "".join(
                f"\n\n上一版方案：\n{json.dumps(r['answer'], ensure_ascii=False)}\n校验错误：{r['error']}" for r in rounds[-1:]))
            data["staging"] = answer["rooms"]
            error = None
            path_out = args.output / "levels" / path.name
            path_out.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False))
            try:
                check(load_level(path_out, atoms), atoms)
            except LayoutError as e:
                error = str(e)
                path_out.unlink()
            rounds.append({"answer": answer, "error": error})
            if error is None:
                break
        record = {"level": level.id, "staged": error is None, "rounds": len(rounds), "seconds": round(time.time() - start, 1),
                  "themes": {room: s["theme"] for room, s in data["staging"].items()}, "history": rounds}
        (args.output / f"{level.id}.json").write_text(json.dumps(record, ensure_ascii=False, indent=1))
        print(f"{level.id}  {'staged' if error is None else 'FAILED'}  rounds {len(rounds)}  {record['seconds']}s"
              + ("" if error is None else f"  {error}"), flush=True)
        return record

    with ThreadPoolExecutor(args.jobs) as pool:
        records = list(pool.map(one, sorted(args.levels.glob("*.yaml"))))
    summary = {"levels": str(args.levels), "model": args.model, "effort": args.effort,
               "staged": [r["level"] for r in records if r["staged"]],
               "failed": {r["level"]: r["history"][-1]["error"] for r in records if not r["staged"]},
               "rounds": {r["level"]: r["rounds"] for r in records}}
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"staged {len(summary['staged'])}/{len(records)}")


if __name__ == "__main__":
    main()
