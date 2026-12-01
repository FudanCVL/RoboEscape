"""Run a fresh Antigravity CLI (agy) agent on a running robot serve, with the robot tools and the sandboxed shell.

Antigravity is called as the local command line, under the user's own subscription. --model is the Gemini model family;
the CLI's model names end in the reasoning effort (gemini-4-hydrogen-medium).
Its built-in tools (terminal, files, browser, web) stay listed to the model but a PreToolUse hook denies every call
that is not to the robot MCP server (agents.antigravity_gate). It has no system-prompt flag, so the instructions the
other harnesses give as the system prompt open the task message."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

from roboescape.interface import TOOLS, motor_task
from agents.common import API_RESUME_WAIT_S, API_RESUMES, BASE_INSTRUCTIONS, DEVELOPER_INSTRUCTIONS
from agents.robot_mcp import Session
from roboescape.client import Robot
from agents.shell import SHELL_TOOL, Shell

ROOT = Path(__file__).resolve().parents[1]
MCP_CONFIG = Path.home() / ".gemini/config/mcp_config.json"
# Antigravity keeps MCP servers in one per-user file, so every attempt shares the entry "robot": a stdio server whose
# arguments come from the attempt's environment, which Antigravity hands on to it.
ROBOT_SERVER = ["sh", "-c", f"exec {shlex.quote(sys.executable)} -m agents.robot_mcp $ROBOESCAPE_ROBOT_MCP_ARGS"]


def register_robot_server(agy, environment):
    with open(MCP_CONFIG.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        subprocess.run([agy, "mcp", "add", "-e", f"PYTHONPATH={ROOT}", "robot", "--", *ROBOT_SERVER],
                       check=True, capture_output=True, env=environment)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True, help="Gemini model family, e.g. gemini-4-hydrogen")
    parser.add_argument("--port", type=int, default=8419, help="port of the robot serve")
    parser.add_argument("--max-calls", type=int, required=True, help="the level's robot tool budget (interface.motor_budget)")
    parser.add_argument("--effort", choices=("low", "medium", "high", "xhigh"), default="medium")
    args = parser.parse_args()
    task = BASE_INSTRUCTIONS + "\n" + DEVELOPER_INSTRUCTIONS + "\n\n" + motor_task(args.max_calls)
    args.output.mkdir(parents=True, exist_ok=True)
    workspace = (args.output / "workspace").resolve()
    (workspace / ".agents").mkdir(parents=True)
    (workspace / ".agents/hooks.json").write_text(json.dumps({"robot-only": {"PreToolUse": [{"matcher": "*", "hooks": [
        {"command": f"{shlex.quote(sys.executable)} {shlex.quote(str(ROOT / 'agents/antigravity_gate.py'))}"}]}]}}))
    routed = f"{args.model}-{args.effort}"
    agy = shutil.which("agy")
    version = subprocess.run([agy, "--version"], capture_output=True, text=True, check=True).stdout.strip()
    environment = dict(os.environ, ROBOESCAPE_ROBOT_MCP_ARGS=shlex.join([
                           "--port", str(args.port),
                           "--output", str(args.output.resolve()), "--max-calls", str(args.max_calls)]))
    for name in ("NO_PROXY", "no_proxy"):   # the robot server is local
        environment[name] = environment.get(name, "") + ",127.0.0.1,localhost,::1"
    # agy gives up on an MCP server that is not up within 5 minutes and runs the task without it; building the shell's
    # sandbox takes longer than that when many attempts start at once, so it is built here and the server reuses it.
    Shell(args.output)
    register_robot_server(agy, environment)
    command = [agy, "-p", task, "--model", routed, "--output-format", "stream-json", "--dangerously-skip-permissions"]
    (args.output / "protocol.json").write_text(json.dumps({
        "harness": "antigravity", "antigravity_version": version,
        "requested_model": args.model, "routed_model": routed, "route": "Antigravity (agy CLI)",
        "reasoning_effort": args.effort, "system_prompt": None, "task": task, "tools": [*TOOLS, SHELL_TOOL],
        "builtin_tools": "denied by a PreToolUse hook (agents.antigravity_gate)",
        "max_tool_calls": args.max_calls, "command": command[:2] + ["<task>"] + command[3:]}, indent=2))
    started_at = time.time()
    started = time.monotonic()

    def run(command, mode):
        """One agy process; returns its exit code and result event."""
        result = None
        with (args.output / "agy-stream.jsonl").open(mode) as stream, (args.output / "agy.stderr").open(mode) as stderr:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=stderr, text=True,
                                       env=environment, cwd=workspace)
            for line in process.stdout:
                stream.write(line)
                stream.flush()
                event = json.loads(line)
                if event["event"] == "step_update" and event["step_update"]["state"] == "DONE":
                    step = event["step_update"]
                    if step["step_type"] == "tool":
                        # agy leaves out "parameters" for a call without arguments (observe)
                        print(json.dumps({"tool": step["tool_name"], "arguments": step["tool_info"].get("parameters", {})}),
                              flush=True)
                elif event["event"] == "result":
                    result = event["result"]
                    print(result.get("response", ""), flush=True)
            return process.wait(), result

    def failed(result):
        return result is None or result["status"] != "SUCCESS"

    exit_code, result = run(command, "w")
    conversation = json.loads((args.output / "agy-stream.jsonl").open().readline())["conversation_id"]
    resumes = 0
    summary = args.output / "tools-summary.json"   # written at the first robot call
    while failed(result) and not (summary.exists() and json.loads(summary.read_text())["finished"]) and resumes < API_RESUMES:
        # the conversation keeps every observation so far and the robot waits between calls
        resumes += 1
        print(json.dumps({"event": "api_resume", "resume": resumes, "result": result}), flush=True)
        time.sleep(API_RESUME_WAIT_S)
        exit_code, result = run([agy, "-p", "Continue.", "--conversation", conversation, *command[3:]], "a")
    # the stream carries only token counts; agy's own conversation store keeps the thought text
    shutil.copy(Path.home() / f".gemini/antigravity-cli/conversations/{conversation}.db", args.output / "agy-conversation.db")
    session = Session(Robot(args.port), args.output, args.max_calls)
    if not session.finished:
        session.finish("api_error" if failed(result) else "model_turn_end")
        session.write_summary()
    session.robot.close()
    (args.output / "metrics.json").write_text(json.dumps({
        "model": args.model, "routed_model": routed, "started_at": started_at, "completed_at": time.time(),
        "wall_time_s": time.monotonic() - started, "agy_exit_code": exit_code, "api_resumes": resumes,
        **json.loads((args.output / "tools-summary.json").read_text()),
        "result": result}, indent=2))


if __name__ == "__main__":
    main()
