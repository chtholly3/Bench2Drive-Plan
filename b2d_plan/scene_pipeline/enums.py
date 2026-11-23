from enum import IntEnum


class TrafficLightStatusType(IntEnum):
    """nuPlan-compatible values (different from Bench2Drive annotation values)."""
    GREEN = 0
    YELLOW = 1
    RED = 2
    UNKNOWN = 3
