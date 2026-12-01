"""PreToolUse hook of an Antigravity attempt (agents.antigravity): the model's only tools are the robot MCP server's.

Antigravity hands a model an MCP tool's schema and the images a tool returns as files it reads with read_file or
view_file, so those two are let through for exactly those files."""

import json
import os
import re
import sys

HOME = os.path.expanduser("~/.gemini/antigravity-cli")
READABLE = re.compile(re.escape(HOME) + r"/(mcp/robot|brain/[^/]+/\.system_generated)/")

call = json.load(sys.stdin)["toolCall"]
# A server that is up when the session starts has its tools listed as mcp_robot_<tool>; one that connects later is
# reached through call_mcp_tool.
if call["name"].startswith("mcp_robot_"):
    allowed = True
elif call["name"] == "call_mcp_tool":
    allowed = call["args"].get("ServerName") == "robot"
elif call["name"] in ("read_file", "view_file"):
    paths = [os.path.realpath(v.removeprefix("file://")) for v in call["args"].values()
             if isinstance(v, str) and v.startswith(("/", "file://"))]
    allowed = bool(paths) and all(READABLE.match(p) for p in paths)
else:
    allowed = False
print(json.dumps({"decision": "allow"} if allowed else
                 {"decision": "deny", "reason": "Only the robot MCP server's tools are available in this task."}))
