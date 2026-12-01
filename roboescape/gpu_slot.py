"""At most SLOTS Isaac processes per GPU on a machine, whoever starts them.

Every simulator entry point calls hold(gpu) before creating its SimulationApp: it takes one of the GPU's slot locks
for the rest of the process (the kernel releases it on exit or crash) and waits while all are taken. Each Isaac
process also keeps ~250 MB on every other GPU, so more than two per 24 GB card fail to start.
"""

import fcntl
import os
import tempfile
import time
from pathlib import Path

SLOTS = 2
LOCKS = Path(tempfile.gettempdir()) / "roboescape-gpu-slots"
WAIT_S = 10
_held = []


def hold(gpu):
    LOCKS.mkdir(parents=True, exist_ok=True)
    waiting = False
    while True:
        for k in range(SLOTS):
            stream = open(LOCKS / f"gpu{gpu}-{k}.lock", "a")
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                stream.close()
                continue
            stream.truncate(0)
            stream.write(f"{os.getpid()}\n")
            stream.flush()
            _held.append(stream)
            print(f"holding gpu {gpu} slot {k}", flush=True)
            return
        if not waiting:
            print(f"gpu {gpu}: all {SLOTS} slots taken, waiting", flush=True)
            waiting = True
        time.sleep(WAIT_S)
