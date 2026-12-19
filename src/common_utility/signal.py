"""Signal convention shared by the traffic models.

0 means inferred red, 1 means inferred green, and None means that no
movement-based observation was available. An unknown state does not impose
a red-light restriction; callers must retain it for evaluation filtering.
"""

RED = 0
GREEN = 1
UNKNOWN = None


def normalize_status(status):
    """Decode 0/1/None, including values read from old CSV/JSON caches."""
    if status in (RED, GREEN, UNKNOWN):
        return status
    if status in ("0", "1"):
        return int(status)
    raise ValueError(f"Invalid signal status (tl_status): {status!r}")


def is_red(status):
    """Return whether a known signal state blocks downstream outflow."""
    return normalize_status(status) == RED
