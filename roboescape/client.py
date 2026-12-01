"""Client for the robot HTTP API of roboescape.serve on this machine."""

import http.client
import json


class ToolTransportError(RuntimeError):
    """A transport or response-protocol failure from the robot tool endpoint."""


class Robot:
    def __init__(self, port=8419):
        self.port = port

    def call(self, tool, arguments):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=180)
        try:
            connection.request("POST", "/", json.dumps({"tool": tool, "arguments": arguments}), {"Content-Type": "application/json"})
            response = connection.getresponse()
            body = response.read().decode()
        except (OSError, http.client.HTTPException) as error:
            raise ToolTransportError(f"Robot API transport failed: {error}") from error
        finally:
            connection.close()
        if response.status != 200:
            raise ToolTransportError(f"Robot API returned HTTP {response.status}: {body}")
        return json.loads(body)

    def close(self):
        pass
