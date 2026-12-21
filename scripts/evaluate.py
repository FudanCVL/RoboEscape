"""Evaluate a model on RoboEscape levels: for every level, start the robot serve (roboescape.serve) in Isaac Sim and
let the model play it through a harness (agents.codex, agents.claude_code or agents.antigravity).

    OPENAI_API_KEY=... python -m scripts.evaluate --levels data/levels/basic --harness codex --model gpt-5.1 \
        --output runs/basic-gpt --gpus 0 0 1 1

Each attempt is written to <output>/<level>/<model>-r<k>/: the serve's verdict.json, actions.jsonl and episode.mp4,
and the harness's transcript, observations and metrics. --gpus lists one entry per concurrent attempt (a GPU listed
twice runs two serves; at most two per 24 GB card). <output>/summary.json collects the verdicts.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

from roboescape.client import Robot
from roboescape.interface import motor_budget
from roboescape.tasks.check import ATOMS
from roboescape.tasks.schema import load_atoms, load_level
from roboescape.tasks.solver import solve

ROOT = Path(__file__).resolve().parents[1]
POLL_S = 5


def play(args, level, repeat, slots):
    episode = (args.output / level / f"{args.model}-r{repeat}").resolve()
    gpu, port = slots.get()
    try:
        with (args.output / "logs" / f"{level}-{args.model}-r{repeat}.serve.log").open("w") as log:
            serve = subprocess.Popen([args.python, "-m", "roboescape.serve", "--level", str(args.levels.resolve() / f"{level}.yaml"),
                                      "--output", str(episode), "--port", str(port), "--gpu", str(gpu)],
                                     stdout=log, stderr=subprocess.STDOUT, cwd=ROOT,
                                     env=dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES", PYTHONPATH=str(ROOT)))
            while "ROBOT_API_READY" not in Path(log.name).read_text():
                if serve.poll() is not None:
                    raise RuntimeError(f"robot serve for {level} exited with {serve.returncode}; see {log.name}")
                time.sleep(POLL_S)
        with (args.output / "logs" / f"{level}-{args.model}-r{repeat}.{args.harness}.log").open("w") as log:
            agent = subprocess.run([sys.executable, "-m", f"agents.{args.harness}", "--output", str(episode),
                                    "--model", args.model, "--port", str(port), "--effort", args.effort,
                                    "--max-calls", str(args.budgets[level])],
                                   stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        summary = episode / "tools-summary.json"
        ended = (episode / "metrics.json").exists() or summary.exists() and json.loads(summary.read_text())["finished"]
        if agent.returncode and not ended:   # the harness died: end the episode so the serve writes its verdict
            Robot(port).call("finish", {})
        serve.wait()
    finally:
        slots.put((gpu, port))
    verdict = json.loads((episode / "verdict.json").read_text())
    record = {"level": level, "model": args.model, "repeat": repeat, "harness": args.harness, "effort": args.effort,
              "max_calls": args.budgets[level], **{k: verdict[k] for k in ("solved", "tool_calls", "sim_time_s")}}
    print(json.dumps(record), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--levels", type=Path, required=True, help="directory of level YAML files")
    parser.add_argument("ids", nargs="*", help="level ids (default: every level in --levels)")
    parser.add_argument("--harness", choices=("codex", "claude_code", "antigravity"), required=True)
    parser.add_argument("--model", required=True, help="model name passed to the harness")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0])
    parser.add_argument("--port-base", type=int, default=8431, help="serve ports: port base + position in --gpus")
    parser.add_argument("--python", default="python", help="Python interpreter with Isaac Sim 5.1, for the serve")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ids = args.ids or sorted(p.stem for p in args.levels.glob("*.yaml"))
    atoms = load_atoms(ATOMS)
    args.budgets = {i: motor_budget(solve(load_level(args.levels / f"{i}.yaml", atoms)).plan) for i in ids}
    (args.output / "logs").mkdir(parents=True, exist_ok=True)
    slots = queue.Queue()
    for k, gpu in enumerate(args.gpus):
        slots.put((gpu, args.port_base + k))
    records, lock = [], threading.Lock()

    def run(job):
        record = play(args, *job, slots)
        with lock:
            records.append(record)
            (args.output / "summary.json").write_text(json.dumps({"levels": str(args.levels), "runs": records}, indent=2))

    jobs = [(level, repeat) for level in ids for repeat in range(1, args.repeats + 1)]
    with ThreadPoolExecutor(len(args.gpus)) as pool:
        for future in [pool.submit(run, job) for job in jobs]:
            future.result()
    print(f"escaped {sum(r['solved'] for r in records)}/{len(records)}")


if __name__ == "__main__":
    main()
