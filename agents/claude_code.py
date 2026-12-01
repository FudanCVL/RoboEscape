"""Run a fresh Claude Code agent on a running robot serve, with the robot tools and the sandboxed shell over MCP
(agents.robot_mcp) and every built-in tool turned off.

Any server that speaks the Anthropic messages API works: Claude Code reads ANTHROPIC_BASE_URL and ANTHROPIC_API_KEY (or
ANTHROPIC_AUTH_TOKEN) from the environment, and --model is the model name sent to it.

  ANTHROPIC_BASE_URL=https://api.deepseek.com/anthropic ANTHROPIC_AUTH_TOKEN=... \
      python -m agents.claude_code --model deepseek-chat --port 8419 --max-calls 480 --output runs/demo/deepseek
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from roboescape.interface import TOOLS, motor_task
from agents.common import API_RESUME_WAIT_S, API_RESUMES, BASE_INSTRUCTIONS, DEVELOPER_INSTRUCTIONS
from agents.robot_mcp import Session
from roboescape.client import Robot
from agents.shell import SHELL_TOOL

ROOT = Path(__file__).resolve().parents[1]
SYSTEM_PROMPT = BASE_INSTRUCTIONS + "\n" + DEVELOPER_INSTRUCTIONS
# every model compacts its context at the same 200k-token window (Claude Code would give some models a 1M window)
AUTO_COMPACT_WINDOW = 200000


def robot_server(args):
    return {"type": "stdio", "command": sys.executable,
            "args": ["-m", "agents.robot_mcp", "--port", str(args.port), "--output", str(args.output.resolve()),
                     "--max-calls", str(args.max_calls)],
            "env": {"PYTHONPATH": str(ROOT)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True, help="model name sent to the API")
    parser.add_argument("--port", type=int, default=8419, help="port of the robot serve")
    parser.add_argument("--max-calls", type=int, required=True, help="the level's robot tool budget (interface.motor_budget)")
    parser.add_argument("--effort", choices=("default", "low", "medium", "high", "xhigh", "max"), default="medium",
                        help="'default' sends no effort (DeepSeek's API takes low, high and max only)")
    args = parser.parse_args()
    task = motor_task(args.max_calls)
    args.output.mkdir(parents=True, exist_ok=True)
    workspace = (args.output / "workspace").resolve()
    workspace.mkdir()
    effort = [] if args.effort == "default" else ["--effort", args.effort]
    claude = shutil.which("claude")
    version = subprocess.run([claude, "--version"], capture_output=True, text=True, check=True).stdout.strip()
    with tempfile.TemporaryDirectory(prefix="roboescape-claude-") as home:
        mcp_config = Path(home, "mcp.json")
        mcp_config.write_text(json.dumps({"mcpServers": {"robot": robot_server(args)}}))
        environment = dict(os.environ, CLAUDE_CONFIG_DIR=home, ANTHROPIC_SMALL_FAST_MODEL=args.model,
                           CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
                           # the robot server copies a shell sandbox root (about 180 MB) into the episode first; a model
                           # that starts before the server connects has no robot tools and ends its first turn
                           MCP_TIMEOUT="1800000", CLAUDE_CODE_AUTO_COMPACT_WINDOW=str(AUTO_COMPACT_WINDOW))
        for name in ("NO_PROXY", "no_proxy"):   # the robot server is local
            environment[name] = environment.get(name, "") + ",127.0.0.1,localhost,::1"
        # Claude returns its thinking only as a summary, and only when asked to; other servers send what they have
        command = [claude, "-p", task, "--bare", "--settings", json.dumps({"showThinkingSummaries": True}),
                   "--model", args.model, *effort,
                   "--tools", "", "--mcp-config", str(mcp_config), "--strict-mcp-config",
                   "--allowedTools", "mcp__robot", "--system-prompt", SYSTEM_PROMPT,
                   "--output-format", "stream-json", "--verbose"]
        (args.output / "protocol.json").write_text(json.dumps({
            "harness": "claude-code", "claude_code_version": version, "requested_model": args.model,
            "route": environment.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com") + "/v1/messages",
            "reasoning_effort": args.effort, "auto_compact_window": AUTO_COMPACT_WINDOW, "system_prompt": SYSTEM_PROMPT,
            "task": task, "tools": [*TOOLS, SHELL_TOOL], "max_tool_calls": args.max_calls}, indent=2))
        started_at = time.time()
        started = time.monotonic()
        compactions = 0

        def run(command, mode):
            """One Claude Code process; returns its exit code and result event."""
            nonlocal compactions
            result = None
            with (args.output / "claude-stream.jsonl").open(mode) as stream, \
                    (args.output / "claude.stderr").open(mode) as stderr:
                process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=stderr, text=True,
                                           env=environment, cwd=workspace)
                for line in process.stdout:
                    stream.write(line)
                    stream.flush()
                    event = json.loads(line)
                    if event["type"] == "assistant":
                        for item in event["message"]["content"]:
                            if item["type"] == "text":
                                print(item["text"], flush=True)
                            elif item["type"] == "tool_use":
                                print(json.dumps({"tool": item["name"], "arguments": item["input"]}), flush=True)
                    elif event["type"] == "system" and event.get("subtype") == "compact_boundary":
                        compactions += 1
                    elif event["type"] == "result":
                        result = event
                return process.wait(), result

        def api_failed(result):
            # an error the route gave up on, or an empty reply (no text, no tool call), which a model that ends its
            # attempt does not send
            return result is not None and (result["is_error"] and (result["result"].startswith("API Error")
                                                                   or result["result"] == "Request timed out")
                                           or not result["is_error"] and result["result"] == "")

        exit_code, result = run(command, "w")
        resumes = 0
        summary = args.output / "tools-summary.json"   # written at the first robot call
        while api_failed(result) and not (summary.exists() and json.loads(summary.read_text())["finished"]) \
                and resumes < API_RESUMES:
            # the session keeps every observation so far and the robot waits between calls
            resumes += 1
            print(json.dumps({"event": "api_resume", "resume": resumes, "error": result["result"]}), flush=True)
            time.sleep(API_RESUME_WAIT_S)
            exit_code, result = run([claude, "-p", "Continue.", "--resume", result["session_id"], *command[3:]], "a")
        session = Session(Robot(args.port), args.output, args.max_calls)
        if not session.finished:
            session.finish("api_error" if api_failed(result) else "model_turn_end")
            session.write_summary()
    if exit_code != 0 and not api_failed(result):
        raise RuntimeError(f"Claude Code exited with {exit_code}; see {args.output / 'claude-stream.jsonl'}")
    (args.output / "metrics.json").write_text(json.dumps({
        "model": args.model, "started_at": started_at, "completed_at": time.time(),
        "wall_time_s": time.monotonic() - started, "claude_exit_code": exit_code,
        "context_compactions": compactions, "api_resumes": resumes,
        **json.loads((args.output / "tools-summary.json").read_text()),
        "result": result}, indent=2))


if __name__ == "__main__":
    main()
