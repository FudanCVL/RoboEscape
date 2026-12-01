"""Run a fresh Codex agent on a running robot serve, with the robot tools and the sandboxed shell as dynamic tools.

Any server that speaks the OpenAI responses API works: --base-url (default $OPENAI_BASE_URL, else OpenAI) with the key in
$OPENAI_API_KEY, and --model the model name sent to it.

  OPENAI_API_KEY=... python -m agents.codex --model gpt-5.1 --port 8419 --max-calls 480 --output runs/demo/gpt
"""

import argparse
import base64
import binascii
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

from roboescape.interface import TOOLS, motor_task
from roboescape.client import Robot, ToolTransportError
from agents.common import API_RESUME_WAIT_S, API_RESUMES, BASE_INSTRUCTIONS, DEVELOPER_INSTRUCTIONS, write_error
from agents.shell import SHELL_TOOL, Shell

# Compact the context once it holds this many tokens: request bodies with many accumulated observation images are
# refused by some API gateways (HTTP 413).
AUTO_COMPACT_TOKEN_LIMIT = 60000


class AppServerError(RuntimeError):
    """An app-server transport or response-protocol failure."""


class Codex:
    def __init__(self, output, model, base_url):
        self.home = tempfile.TemporaryDirectory(prefix="roboescape-codex-")
        self.process = None
        self.stderr = None
        self.model = model
        ready = False
        try:
            environment = {**os.environ, "CODEX_HOME": self.home.name}
            catalog = json.loads((Path.home() / ".codex/models_cache.json").read_text())
            # Codex needs a catalog entry for the model; one it does not list borrows the first entry under its own slug
            slugs = {m["slug"]: m for m in catalog["models"]}
            entry = slugs.get(model) or catalog["models"][0]
            entry.update(slug=model, display_name=model, input_modalities=["text", "image"],
                         tool_mode="direct", experimental_supported_tools=[], supports_search_tool=False,
                         # without it Codex drops the turn's reasoning summary request (kept in transcript.jsonl)
                         supports_reasoning_summary_parameter=True)
            catalog_path = Path(self.home.name, "models.json")
            catalog_path.write_text(json.dumps({"models": [entry]}))
            Path(self.home.name, "config.toml").write_text(
                f'model_catalog_json = {json.dumps(str(catalog_path))}\n'
                'model_provider = "router"\n'
                f'model_auto_compact_token_limit = {AUTO_COMPACT_TOKEN_LIMIT}\n'
                'model_auto_compact_token_limit_scope = "total"\n'
                '[model_providers.router]\n'
                'name = "RoboEscape"\n'
                f'base_url = {json.dumps(base_url)}\n'
                'env_key = "OPENAI_API_KEY"\n'
                'wire_api = "responses"\n')
            command = ["codex", "app-server", "--listen", "stdio://", "-c", "web_search=\"disabled\"",
                       "-c", "project_doc_max_bytes=0"]
            for feature in ("shell_tool", "unified_exec", "apply_patch_freeform", "multi_agent", "apps", "plugins", "memories"):
                command += ["-c", f"features.{feature}=false"]
            self.stderr = (output / "app-server.stderr").open("w")
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=self.stderr, text=True, bufsize=1,
                                            env=environment, cwd=self.home.name)
            self.next_id = 0
            ready = True
        finally:
            if not ready:
                self.close()

    def send(self, message):
        try:
            self.process.stdin.write(json.dumps(message) + "\n")
            self.process.stdin.flush()
        except (OSError, ValueError) as error:
            raise AppServerError(f"Codex app-server write failed: {error}") from error

    def receive(self):
        try:
            line = self.process.stdout.readline()
        except (OSError, ValueError) as error:
            raise AppServerError(f"Codex app-server read failed: {error}") from error
        if not line:
            raise AppServerError("Codex app-server exited; see app-server.stderr")
        try:
            message = json.loads(line)
        except json.JSONDecodeError as error:
            raise AppServerError("Codex app-server returned invalid JSON") from error
        if not isinstance(message, dict):
            raise AppServerError("Codex app-server returned a non-object event")
        return message

    def request(self, method, params):
        self.next_id += 1
        request_id = self.next_id
        self.send({"id": request_id, "method": method, "params": params})
        while True:
            message = self.receive()
            if message.get("id") == request_id:
                if "error" in message:
                    raise AppServerError(json.dumps(message["error"], ensure_ascii=False))
                if "result" not in message:
                    raise AppServerError("Codex app-server response has no result")
                return message["result"]

    def close(self):
        try:
            if self.process is not None:
                try:
                    self.process.stdin.close()
                finally:
                    try:
                        if self.process.poll() is None:
                            self.process.terminate()
                    finally:
                        self.process.wait()
        finally:
            try:
                if self.stderr is not None:
                    self.stderr.close()
            finally:
                self.home.cleanup()


def run_attempt(args, robot, codex):
    """Play the level until the model or the budget ends the attempt."""
    task, budget = motor_task(args.max_calls), args.max_calls
    tools = [*TOOLS, SHELL_TOOL]
    shell = Shell(args.output)
    codex.request("initialize", {"clientInfo": {"name": "roboescape", "title": "RoboEscape", "version": "0.1"},
                                 "capabilities": {"experimentalApi": True}})
    codex.send({"method": "initialized", "params": {}})
    start = codex.request("thread/start", {
        "model": codex.model, "allowProviderModelFallback": False,
        "cwd": str(shell.workspace), "environments": [], "ephemeral": True,
        "approvalPolicy": "never", "dynamicTools": tools,
        "baseInstructions": BASE_INSTRUCTIONS,
        "developerInstructions": DEVELOPER_INSTRUCTIONS,
    })
    try:
        thread = start["thread"]["id"]
        model = start["model"]
        instruction_sources = start["instructionSources"]
    except (KeyError, TypeError) as error:
        raise AppServerError("Invalid app-server thread-start response") from error
    (args.output / "protocol.json").write_text(json.dumps({"model": model, "thread": thread,
        "instructionSources": instruction_sources, "task": task, "tools": tools,
        "requested_model": args.model, "route": args.base_url + "/responses", "base_instructions": BASE_INSTRUCTIONS,
        "developer_instructions": DEVELOPER_INSTRUCTIONS, "reasoning_effort": args.effort, "reasoning_summary": "detailed",
        "auto_compact_token_limit": AUTO_COMPACT_TOKEN_LIMIT,
        "tool_mode": "direct", "environments": [], "max_tool_calls": budget}, indent=2))
    print(json.dumps({"model": model, "thread": thread, "instructionSources": instruction_sources}), flush=True)
    started_at = time.time()
    started = time.monotonic()
    tool_seconds = 0.0
    token_usage = None
    codex.request("turn/start", {"threadId": thread, "input": [{"type": "text", "text": task}],
                                 "effort": args.effort, "summary": "detailed", "environments": []})
    tool_calls = 0
    tool_requests = 0
    non_finish_calls = 0
    compactions = 0
    finished = False
    escaped = None
    termination_reason = None
    api_failed = False   # the API gave up on a request: the turn's end is the route's failure, not the model's choice
    resumes = 0
    with (args.output / "transcript.jsonl").open("w") as trace:
        def finish_robot(reason):
            nonlocal tool_calls, finished, tool_seconds, termination_reason, escaped
            tool_started = time.monotonic()
            escaped = robot.call("finish", {})["escaped"]
            tool_seconds += time.monotonic() - tool_started
            tool_calls += 1
            finished = True
            termination_reason = reason
            trace.write(json.dumps({"tool_request": None, "call": tool_calls,
                                    "tool": "finish", "arguments": {},
                                    "automatic": reason != "model_finish",
                                    "termination_reason": reason}) + "\n")
            trace.flush()

        while True:
            message = codex.receive()
            method = message.get("method", "")
            if method == "item/tool/call":
                try:
                    params = message["params"]
                    name, arguments, request_id = params["tool"], params["arguments"], message["id"]
                except (KeyError, TypeError) as error:
                    raise AppServerError("Invalid app-server tool call event") from error
                if name == "shell":
                    result = shell.run(arguments["command"])
                    trace.write(json.dumps({"event": "shell", "tool": name,
                                            "arguments": arguments, "result": result}) + "\n")
                    trace.flush()
                    print(json.dumps({"tool": name, "arguments": arguments,
                                      "exit_code": result["exit_code"]}), flush=True)
                    codex.send({"id": request_id, "result": {
                        "contentItems": [{"type": "inputText", "text": json.dumps(result)}],
                        "success": True}})
                    continue
                tool_requests += 1
                actual_call = not finished
                if actual_call:
                    tool_started = time.monotonic()
                    response = robot.call(name, arguments)
                    tool_seconds += time.monotonic() - tool_started
                    tool_calls += 1
                    if name == "finish":
                        escaped = response.pop("escaped")
                        finished = True
                        termination_reason = "model_finish"
                    else:
                        non_finish_calls += 1
                else:
                    response = {"finished": True, "message": "Attempt ended; tool budget exhausted."}
                print(json.dumps({"tool_request": tool_requests,
                                  "call": tool_calls if actual_call else None,
                                  "tool_calls": tool_calls, "tool": name,
                                  "arguments": arguments}), flush=True)
                data = response.pop("image", None)
                observation = args.output / f"observation-{tool_requests:03d}"
                observation.mkdir()
                response["observation_directory"] = "observations/" + observation.name
                (observation / "state.json").write_text(json.dumps(response, indent=2))
                content = [{"type": "inputText", "text": json.dumps(response)}]
                if data is not None:
                    try:
                        image = base64.b64decode(data)
                    except (binascii.Error, TypeError, ValueError) as error:
                        raise ToolTransportError("Robot API returned invalid image data") from error
                    (observation / "cameras.jpg").write_bytes(image)
                    content += [{"type": "inputText", "text": "camera views, left to right: " + ", ".join(response["camera_order"])},
                                {"type": "inputImage", "imageUrl": "data:image/jpeg;base64," + data}]
                shell.save_observation(observation)
                trace.write(json.dumps({"tool_request": tool_requests,
                                        "call": tool_calls if actual_call else None,
                                        "tool": name, "arguments": arguments,
                                        "observation": str(observation),
                                        "ignored": not actual_call,
                                        "termination_reason": termination_reason}) + "\n")
                trace.flush()
                codex.send({"id": request_id, "result": {"contentItems": content, "success": True}})
                if actual_call and name != "finish" and non_finish_calls == budget - 1:
                    finish_robot("tool_budget")
            elif method == "item/completed":
                try:
                    item = message["params"]["item"]
                    item_type = item["type"]
                except (KeyError, TypeError) as error:
                    raise AppServerError("Invalid app-server completed-item event") from error
                if item_type == "agentMessage":
                    try:
                        text = item["text"]
                    except (KeyError, TypeError) as error:
                        raise AppServerError("Invalid app-server agent-message event") from error
                    print(text, flush=True)
                    trace.write(json.dumps(item) + "\n")
                    trace.flush()
                elif item_type == "reasoning":
                    trace.write(json.dumps(item) + "\n")
                    trace.flush()
                elif item_type == "contextCompaction":
                    compactions += 1
                    trace.write(json.dumps({"event": "context_compacted", "after_call": tool_calls}) + "\n")
                    trace.flush()
            elif method == "turn/completed":
                try:
                    turn = message["params"]["turn"]
                    turn_status = turn["status"]
                except (KeyError, TypeError) as error:
                    raise AppServerError("Invalid app-server turn-completed event") from error
                if api_failed and not finished and resumes < API_RESUMES:
                    # the thread keeps every observation so far and the robot waits between calls: continue the same
                    # attempt in a new turn once the route has had time to recover
                    resumes += 1
                    api_failed = False
                    trace.write(json.dumps({"event": "api_resume", "after_call": tool_calls, "resume": resumes}) + "\n")
                    trace.flush()
                    time.sleep(API_RESUME_WAIT_S)
                    codex.request("turn/start", {"threadId": thread, "input": [{"type": "text", "text": "Continue."}],
                                                 "effort": args.effort, "summary": "detailed", "environments": []})
                    continue
                if turn_status != "completed":
                    write_error(args.output, "app_server", AppServerError(
                        "Model turn ended with " + str(turn_status)))
                if not finished:
                    finish_robot("api_error" if api_failed else "model_turn_end")
                (args.output / "completion.json").write_text(json.dumps(message["params"], indent=2))
                (args.output / "metrics.json").write_text(json.dumps({
                    "model": args.model,
                    "started_at": started_at, "completed_at": time.time(),
                    "wall_time_s": time.monotonic() - started, "tool_time_s": tool_seconds,
                    "tool_calls": tool_calls, "tool_requests": tool_requests,
                    "shell_calls": shell.calls, "shell_time_s": shell.seconds,
                    "context_compactions": compactions,
                    "api_resumes": resumes,
                    "turn_status": turn_status,
                    "termination_reason": termination_reason,
                    "token_usage": token_usage,
                }, indent=2))
                return
            elif method == "thread/tokenUsage/updated":
                try:
                    token_usage = message["params"]["tokenUsage"]
                except (KeyError, TypeError) as error:
                    raise AppServerError("Invalid app-server token-usage event") from error
            elif method == "error":
                if message["params"]["willRetry"]:
                    trace.write(json.dumps({"event": "api_retry", "message": message},
                                           ensure_ascii=False) + "\n")
                    trace.flush()
                else:
                    api_failed = True
                    write_error(args.output, "app_server", AppServerError(
                        json.dumps(message, ensure_ascii=False)))
                print(json.dumps(message), flush=True)
            elif "id" in message and "method" in message:
                raise AppServerError("Unexpected app-server tool request: " + method)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True, help="model name sent to the API")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--port", type=int, default=8419, help="port of the robot serve")
    parser.add_argument("--effort", choices=("low", "medium", "high", "xhigh", "max"), default="medium")
    parser.add_argument("--max-calls", type=int, required=True, help="the level's robot tool budget (interface.motor_budget)")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    robot = Robot(args.port)
    codex = Codex(args.output, args.model, args.base_url)
    try:
        run_attempt(args, robot, codex)
    except AppServerError as error:
        write_error(args.output, "app_server", error)
        raise
    except ToolTransportError as error:
        write_error(args.output, "tool_transport", error)
        raise
    finally:
        codex.close()


if __name__ == "__main__":
    main()
