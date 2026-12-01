"""Have a language model review generated levels as a player would see them.

    OPENAI_API_KEY=... python -m scripts.review_levels runs/batch/staged --model gpt-6.2-astra \
        --output runs/batch/review --jobs 4

Each level is rendered from its symbolic data (rooms, objects with hint and mark, atom instances with
their public descriptions, what each reveal shows) together with the solver's reference plan replayed
through the text interface, and the reviewer judges whether visible clues suffice to solve it without
guessing. Writes <output>/<level>.json per level and <output>/summary.json; a level passes when the
reviewer finds it solvable from clues and coherent as an escape room. The reviewer is any model behind the OpenAI
responses API at $OPENAI_BASE_URL (default OpenAI), with the key in $OPENAI_API_KEY.
"""

import argparse
import http.client
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


from roboescape.interface import RULES_ZH
from roboescape.tasks import information
from roboescape.tasks.check import ATOMS
from roboescape.tasks.schema import load_atoms, load_level
from roboescape.tasks.solver import fmt, solve
from roboescape.tasks.textenv import TextEnv


INSTRUCTIONS = """你是密室逃脱关卡的审稿人。关卡由符号原子程序化生成，之后会搭成机器人物理场景，由智能体只凭所见去解。
你会看到关卡的完整数据（设计者视角）、玩家实际能看到的信息规则、玩家命令格式，以及求解器的参考解在文本界面上的逐步回放。

玩家能看到什么：只看到自己所在房间里可达的物体（关着或锁着的容器里的东西看不见）、物体类型和状态、物品类别、
插槽接受的类别、锁上的提示（hint=none 时什么都不显示；type 显示需要哪类机关；marked 另加颜色标记，
打开它的物体和显示它密码的线索带同色标记）、已显现的信息（密码）。玩家看不到原子实例的绑定关系：
哪把钥匙开哪把锁、哪个摇柄给哪台设备供电、哪块压力板管哪扇门，都要靠提示、标记、类别、空间位置推断或尝试。
玩家事先被告知目标：逃到 outside 并按下那里的确认按钮。物理场景里每个装置按其机关的模板搭建，
外观可辨（摇柄、刻度盘、翻板、键盘、拉杆、压力板），所以“fixture 看起来是什么”不算隐藏信息；看不到的是装置之间的远程联动。
门的 mount=remote 表示它的键盘或拉杆装在同一房间的墙上而不在门口，房间里能看见。
生成器有意加入环路（备选路线）和干扰物；可绕过的支线本身不算缺陷，除非它让主要谜题形同虚设或误导玩家。
玩家开局还拿到下面这份通用规则，规则里说过的不算隐藏信息（例如过单向门前要把这一侧能做的做完）：
""" + RULES_ZH + """

请逐项判断：
1. 每个要输入的密码，是否在需要之前已在可到达的地方显现，且玩家能把密码和对应的锁对上（标记、位置或唯一性）。
2. 每个锁着的门或柜子，其开启方式是否可发现；需要靠盲试时，候选是否少到可以合理试出，还是只能乱猜。
3. 提示、标记、类别是否一致，没有误导；有没有玩家无从得知的隐藏信息（如看不出的远程联动）。
4. 出口和最终目标是否可识别。
5. 作为密室是否连贯：机关之间有没有说得通的因果，干扰物是否合理，有没有多余或荒谬的步骤。
对照参考解：每一步需要的信息（密码、该用哪个物体、去哪个房间）在这一步之前是否已对玩家可见。

只输出一个 JSON 对象，不要其他文字：
{"level": 关卡 id,
 "solvable_with_clues": 仅凭可见线索（允许少量合理尝试）能否不靠乱猜解出,
 "coherent": 作为密室是否连贯,
 "issues": [每条一个具体问题，写明涉及的物体和步骤；没有就空列表],
 "difficulty": 1-5 的难度,
 "fun": 1-5 的趣味性,
 "notes": 一两句总体评价}
issues、notes 用中文。"""

SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["level", "solvable_with_clues", "coherent", "issues", "difficulty", "fun", "notes"],
          "properties": {"level": {"type": "string"}, "solvable_with_clues": {"type": "boolean"},
                         "coherent": {"type": "boolean"}, "issues": {"type": "array", "items": {"type": "string"}},
                         "difficulty": {"type": "integer"}, "fun": {"type": "integer"}, "notes": {"type": "string"}}}


def render(level, atoms):
    """The level as a reviewer reads it: data, visibility rules applied, and the reference plan replayed."""
    env = TextEnv(level, atoms)
    marks = information.marks(level)
    robot = next(f[2] for f in level.initial if f[:2] == ("in", "robot"))
    lines = [f"关卡 {level.id}", f"目标：{fmt(level.goal)}；机器人起点 {robot}。", "", "房间与通道："]
    for a, b, via, oneway in level.connections:
        arrow = f"{a} → {b}（单向）" if oneway else f"{a} — {b}"
        if via is None:
            lines.append(f"- {arrow}：敞开通道")
        else:
            door = level.objects[via]
            remote = "，控制装置不在门边" if door.get("mount") == "remote" else ""
            lines.append(f"- {arrow}：经过门 {via}（只能在 {door['at']} 一侧开锁{remote}）")

    lines += ["", "物体（初始）："]
    for name, obj in level.objects.items():
        notes = [f"位于 {obj['at']}"]
        states = obj.get("state", [])
        notes += [states] if isinstance(states, str) else states
        if obj.get("portable"):
            notes.append("可搬动")
        if "class" in obj:
            notes.append(f"类别 {obj['class']}")
        if "accepts" in obj:
            notes.append(f"接受类别 {obj['accepts']}")
        if obj["type"] == "lockable":
            notes.append(f"hint={obj['hint']}，玩家看到的提示：" + (env.hint(name) or "无"))
        if name in marks:
            notes.append(f"标记 {marks[name]}")
        lines.append(f"- {name}（{obj['type']}）：" + "，".join(notes))

    lines += ["", "机关（原子实例；绑定关系玩家看不到）："]
    for inst in level.instances:
        atom = atoms[inst.atom]
        bind = " ".join(f"{role}={obj}" for role, obj in inst.bind)
        params = " ".join(f"{k}={v}" for k, v in inst.params)
        text = f"- {inst.id}：{atom.description}。绑定 {bind}" + (f"，参数 {params}" if params else "")
        if atom.evidence:
            text += f"。执行后在 {inst.evidence} 上显现 {dict(inst.params)[atom.evidence['content']]}"
        lines.append(text)

    lines += ["", "玩家命令格式：", *env.commands(), "", "玩家开局所见：", env.observe(), "", "参考解（文本界面逐步回放）："]
    for k, action in enumerate(solve(level).plan, 1):
        room = env.world.robot_room(env.state)
        command = env.command(action)
        lines.append(f"{k}. [{room}] {command} → {env.step(command)}")
    lines.append("回放结果：" + ("到达目标" if env.done() else "未到达目标"))
    return "\n".join(lines)


class Client:
    def __init__(self, model, effort):
        self.model, self.effort = model, effort
        self.url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1") + "/responses"
        self.key = os.environ["OPENAI_API_KEY"]

    def ask(self, instructions, schema, prompt):
        body = {"model": self.model, "instructions": instructions, "input": prompt, "reasoning": {"effort": self.effort},
                "text": {"format": {"type": "json_schema", "name": "answer", "schema": schema, "strict": True}}}
        request = urllib.request.Request(self.url, json.dumps(body).encode(),
                                         {"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
        # Under load some relays answer 200 with no output tokens: an empty message, or the text "This request cannot be
        # processed due to automated usage policy limits." Retried like a transient HTTP error, with a longer wait.
        for attempt in range(8):
            last = attempt == 7
            try:
                data = json.load(urllib.request.urlopen(request, timeout=900))
                if data["usage"]["output_tokens"] or last:
                    return json.loads("".join(c["text"] for item in data["output"] if item["type"] == "message"
                                              for c in item["content"] if c["type"] == "output_text"))
            except urllib.error.HTTPError as error:
                if last or error.code not in (429, 500, 502, 503, 504, 520, 522, 524):
                    raise
            except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException):
                if last:
                    raise
            time.sleep(min(300, 10 * 2 ** attempt))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("levels", type=Path, help="directory of level YAML files")
    parser.add_argument("--model", default="gpt-6.2-astra")
    parser.add_argument("--effort", default="medium", help="reasoning effort for the responses API")
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--keep", type=Path, help="file to write passing level ids into, one per line")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    atoms = load_atoms(ATOMS)
    client = Client(args.model, args.effort)
    failures = []

    def one(path):
        level = load_level(path, atoms)
        prompt = render(level, atoms)
        (args.output / f"{level.id}.prompt.txt").write_text(prompt)
        start = time.time()
        try:
            verdict = client.ask(INSTRUCTIONS, SCHEMA, prompt)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ConnectionError,
                http.client.HTTPException) as error:
            failures.append({"level": level.id, "error": str(error)})
            print(f"{level.id}  请求失败：{error}", flush=True)
            return None
        verdict |= {"level": level.id, "passed": verdict["solvable_with_clues"] and verdict["coherent"],
                    "seconds": round(time.time() - start, 1)}
        (args.output / f"{level.id}.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=1))
        print(f"{level.id}  {'通过' if verdict['passed'] else '不通过'}  难度 {verdict['difficulty']}  "
              f"问题 {len(verdict['issues'])}  {verdict['seconds']}s", flush=True)
        return verdict

    with ThreadPoolExecutor(args.jobs) as pool:
        verdicts = [v for v in pool.map(one, sorted(args.levels.glob("*.yaml"))) if v]
    passed = [v["level"] for v in verdicts if v["passed"]]
    summary = {"levels": str(args.levels), "model": args.model, "effort": args.effort,
               "reviewed": len(verdicts), "passed": len(passed), "request_failures": failures, "keep": passed,
               "results": [{k: v[k] for k in ("level", "passed", "solvable_with_clues", "coherent", "difficulty", "fun",
                                              "seconds")} | {"issues": len(v["issues"])} for v in verdicts]}
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    if args.keep:
        args.keep.write_text("".join(f"{level}\n" for level in passed))
    print(f"{args.model}: 通过 {len(passed)}/{len(verdicts)}，请求失败 {len(failures)}")


if __name__ == "__main__":
    main()
