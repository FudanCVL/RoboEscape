"""MCP stdio server that exposes the public robot tools to a Claude Code agent."""

import argparse
import asyncio
import base64
import json
import os
from pathlib import Path
import signal
import sys
import time

import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from roboescape.interface import TOOLS
from roboescape.client import Robot, ToolTransportError
from agents.common import write_error
from agents.shell import SHELL_TOOL, Shell


class Session:
    """Forwards tool calls to the robot, saves observations and enforces the tool budget."""

    def __init__(self, robot, output, budget):
        self.robot = robot
        self.budget = budget
        self.output = output
        self.shell = Shell(output)
        self.trace = (output / "transcript.jsonl").open("a")
        # a resumed attempt (the executor restarts the agent after an API failure) goes on from its counts
        summary = output / "tools-summary.json"
        state = json.loads(summary.read_text()) if summary.exists() else {}
        self.tool_calls = state.get("tool_calls", 0)
        self.tool_requests = state.get("tool_requests", 0)
        self.non_finish_calls = state.get("non_finish_calls", 0)
        self.tool_seconds = state.get("tool_time_s", 0.0)
        self.finished = state.get("finished", False)
        self.escaped = state.get("escaped")   # the serve's outcome at finish, kept from the model for a later review
        self.termination_reason = state.get("termination_reason")
        self.shell.calls = state.get("shell_calls", 0)
        self.shell.seconds = state.get("shell_time_s", 0.0)

    def record(self, entry):
        self.trace.write(json.dumps(entry) + "\n")
        self.trace.flush()

    def finish(self, reason):
        started = time.monotonic()
        self.escaped = self.robot.call("finish", {})["escaped"]
        self.tool_seconds += time.monotonic() - started
        self.tool_calls += 1
        self.finished = True
        self.termination_reason = reason
        self.record({"tool_request": None, "call": self.tool_calls, "tool": "finish", "arguments": {},
                     "automatic": reason != "model_finish", "termination_reason": reason})

    def call(self, name, arguments):
        if name == "shell":
            result = self.shell.run(arguments["command"])
            self.record({"event": "shell", "tool": name, "arguments": arguments, "result": result})
            return [types.TextContent(type="text", text=json.dumps(result))]
        self.tool_requests += 1
        actual_call = not self.finished
        if actual_call:
            started = time.monotonic()
            response = self.robot.call(name, arguments)
            self.tool_seconds += time.monotonic() - started
            self.tool_calls += 1
            if name == "finish":
                self.escaped = response.pop("escaped")
                self.finished = True
                self.termination_reason = "model_finish"
            else:
                self.non_finish_calls += 1
        else:
            response = {"finished": True, "message": "Attempt ended; tool budget exhausted."}
        data = response.pop("image", None)
        observation = self.output / f"observation-{self.tool_requests:03d}"
        observation.mkdir()
        response["observation_directory"] = "observations/" + observation.name
        (observation / "state.json").write_text(json.dumps(response, indent=2))
        content = [types.TextContent(type="text", text=json.dumps(response))]
        if data is not None:
            (observation / "cameras.jpg").write_bytes(base64.b64decode(data))
            content += [types.TextContent(type="text", text="camera views, left to right: " + ", ".join(response["camera_order"])),
                        types.ImageContent(type="image", data=data, mimeType="image/jpeg")]
        self.shell.save_observation(observation)
        self.record({"tool_request": self.tool_requests, "call": self.tool_calls if actual_call else None,
                     "tool": name, "arguments": arguments, "observation": str(observation),
                     "ignored": not actual_call, "termination_reason": self.termination_reason})
        if actual_call and name != "finish" and self.non_finish_calls == self.budget - 1:
            self.finish("tool_budget")
        return content

    def write_summary(self):
        """Claude Code kills this server soon after its own exit, at times mid-write, so the summary is kept current
        after every call and replaced whole."""
        summary = self.output / "tools-summary.json"
        partial = summary.with_suffix(".partial")
        partial.write_text(json.dumps({
            "tool_calls": self.tool_calls, "tool_requests": self.tool_requests, "non_finish_calls": self.non_finish_calls,
            "finished": self.finished, "escaped": self.escaped,
            "tool_time_s": self.tool_seconds, "termination_reason": self.termination_reason,
            "shell_calls": self.shell.calls, "shell_time_s": self.shell.seconds}, indent=2))
        os.replace(partial, summary)


async def serve(session):
    server = Server("robot")

    @server.list_tools()
    async def list_tools():
        return [types.Tool(name=t["name"], description=t["description"], inputSchema=t["inputSchema"])
                for t in [*TOOLS, SHELL_TOOL]]

    # The robot service validates arguments and returns control_error, as it does for Codex.
    @server.call_tool(validate_input=False)
    async def call_tool(name, arguments):
        try:
            content = session.call(name, arguments)
            session.write_summary()
            return content
        except ToolTransportError as error:
            write_error(session.output, "tool_transport", error)
            os.kill(os.getppid(), signal.SIGTERM)
            raise

    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-calls", type=int, required=True, help="the level's robot tool budget")
    args = parser.parse_args()
    robot = Robot(args.port)
    session = Session(robot, args.output, args.max_calls)
    # Claude Code stops MCP servers with SIGTERM on exit; unwind and leave the attempt to the executor, which resumes
    # it after an API failure or finishes it (agents.claude_code)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        asyncio.run(serve(session))
    finally:
        session.write_summary()
        robot.close()


if __name__ == "__main__":
    main()
