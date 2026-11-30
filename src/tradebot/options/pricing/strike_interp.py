"""Een vol op een strike uit de vols van dezelfde expiratie en dezelfde soort op andere strikes.

Lineair in de strike tussen de twee buren, vlak voorbij de buitenste strike. Bewust eenvoudig:
het is een terugvaloptie voor een contract zonder bruikbare quote (een aangevulde
replay-quote, of de waardering van een open leg in de paper-broker), geen glad
volatiliteitsoppervlak zoals `pricing.surface`.
"""
from __future__ import annotations

import bisect
from collections.abc import Sequence

__all__ = ["interp_vol"]


def interp_vol(points: Sequence[tuple[float, float]], strike: float) -> float | None:
    """De vol op `strike` uit `(strike, vol)`-paren, of None zonder paren."""
    if not points:
        return None
    pts = sorted(points)
    ks = [k for k, _ in pts]
    i = bisect.bisect_left(ks, strike)
    if i < len(ks) and ks[i] == strike:
        return pts[i][1]
    if i == 0:
        return pts[0][1]
    if i == len(ks):
        return pts[-1][1]
    (k0, v0), (k1, v1) = pts[i - 1], pts[i]
    return v0 + (v1 - v0) * (strike - k0) / (k1 - k0)
