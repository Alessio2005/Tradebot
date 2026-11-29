"""`interp_vol`: lineair tussen de buren, vlak voorbij de buitenste strike."""
from __future__ import annotations

import pytest

from tradebot.options.pricing.strike_interp import interp_vol


def test_interp_vol_between_at_and_beyond_the_strikes():
    pts = [(110.0, 0.20), (90.0, 0.30)]
    assert interp_vol([], 100.0) is None
    assert interp_vol(pts, 100.0) == pytest.approx(0.25)
    assert interp_vol(pts, 90.0) == 0.30
    assert interp_vol(pts, 80.0) == 0.30
    assert interp_vol(pts, 120.0) == 0.20
