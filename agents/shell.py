"""Sandboxed shell shared by the robot-agent harnesses."""

import json
from contextlib import ExitStack
import os
import signal
import subprocess
import time

from agents.sandbox import prepare_root, shell_command


SHELL_TOOL = {
    "type": "function",
    "name": "shell",
    "description": (
        "Run Bash in a private filesystem, starting at /. Files persist across calls. "
        "Python with NumPy/Pillow and curl are installed. Write and execute scripts, save notes, analyze "
        "observation files, or access the internet with curl/Python. Commands have a 60-second "
        "timeout; stdout and stderr are each limited to the last 16000 characters. "
        "Robot replies include observation_directory, relative to this workspace. "
        "Use the robot tools for physical actions. Shell calls are counted separately."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {"command": {"type": "string"}},
        "required": ["command"],
        "additionalProperties": False,
    },
}


class Shell:
    def __init__(self, output):
        self.output = output
        self.workspace = (output / "workspace").resolve()
        self.workspace.mkdir(exist_ok=True)
        self.calls = 0
        self.seconds = 0.0
        # Commands need the runtime and network proxy, not the model client's credentials.
        self.environment = {k: v for k, v in os.environ.items() if k in (
            "LANG", "LC_ALL",
            "http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "no_proxy", "NO_PROXY",
        )}
        self.environment["PATH"] = "/usr/bin:/bin"
        self.environment["PYTHONNOUSERSITE"] = "1"
        if (self.workspace / "observations").exists():   # a resumed attempt (agents.claude_code) keeps its files
            return
        prepare_root(self.workspace)
        (self.workspace / "observations").mkdir()
        subprocess.run(shell_command(self.workspace, "true"), env=self.environment,
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True)

    def save_observation(self, observation):
        # The agent can change its files, so publish through anchored directory descriptors.
        # Never follow an agent-created symlink back into the host filesystem.
        with ExitStack() as stack:
            root = os.open(self.workspace, os.O_DIRECTORY | os.O_NOFOLLOW)
            stack.callback(os.close, root)
            parent = os.open("observations", os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root)
            stack.callback(os.close, parent)
            os.mkdir(observation.name, dir_fd=parent)
            target = os.open(observation.name, os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            stack.callback(os.close, target)
            for source in observation.iterdir():
                fd = os.open(source.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                             0o644, dir_fd=target)
                with os.fdopen(fd, "wb") as stream:
                    stream.write(source.read_bytes())

    def run(self, command):
        started = time.monotonic()
        process = subprocess.Popen(
            shell_command(self.workspace, command),
            cwd=self.workspace, env=self.environment, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
            start_new_session=True,
        )
        timed_out = False
        try:
            stdout, stderr = process.communicate(timeout=60)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate()
        elapsed = time.monotonic() - started
        self.calls += 1
        self.seconds += elapsed
        result = {"exit_code": process.returncode, "stdout": stdout[-16000:],
                  "stderr": stderr[-16000:], "timed_out": timed_out}
        with (self.output / "shell.jsonl").open("a") as stream:
            stream.write(json.dumps({"call": self.calls, "command": command,
                                     "elapsed_s": elapsed, "result": result}) + "\n")
        return result
