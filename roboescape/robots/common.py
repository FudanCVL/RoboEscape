"""Robot control errors and angle normalization."""

import numpy as np


class IKFailure(RuntimeError):
    """The Oracle requested an unreachable end-effector target."""


def wrap(a):
    return float((a + np.pi) % (2*np.pi) - np.pi)
