from __future__ import annotations

import math

MIN_SUPPORT_FRACTION = 0.02
MIN_SUPPORT_FLOOR = 64


def minimum_support_count(total_count: int) -> int:
    return max(MIN_SUPPORT_FLOOR, int(math.ceil(MIN_SUPPORT_FRACTION * max(0, int(total_count)))))
