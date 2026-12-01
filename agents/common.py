"""Shared agent instructions and error records."""

import json


BASE_INSTRUCTIONS = "You are a robot agent. Solve the user's physical task by interacting with the supplied robot tools. Think and act autonomously."


DEVELOPER_INSTRUCTIONS = (
    "Use the supplied robot tools for all physical interaction. A sandboxed shell is available for "
    "writing and executing scripts, calculations, notes, processing saved observation images, "
    "and internet access for general background knowledge. Files in the shell workspace persist "
    "throughout the episode. The shell starts at / in a private filesystem and process namespace; "
    "host project files and host processes are unavailable. Networking remains enabled. "
    "Robot replies provide observation_directory relative to the shell's root directory. "
    "Only camera observations and the supplied robot state may reveal the facility. Do not read "
    "project source, level definitions, simulator internals, credentials, other episodes, or reference "
    "solutions, and do not use the network to bypass the robot tools or obtain hidden task state. "
    "No other agents are available. Robot calls consume the stated robot budget; shell calls are "
    "recorded separately."
)

# When the route gives up on a request, the same attempt goes on in the same conversation after a wait (the robot
# holds its state between calls); only after this many resumes does the attempt end as api_error.
API_RESUMES, API_RESUME_WAIT_S = 30, 120


def write_error(output, source, error):
    with (output / "errors.jsonl").open("a") as stream:
        stream.write(json.dumps({"kind": "api_error", "source": source,
                                 "type": type(error).__name__, "message": str(error)},
                                ensure_ascii=False) + "\n")
