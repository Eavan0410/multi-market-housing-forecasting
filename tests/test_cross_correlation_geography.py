import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from cross_correlation_geography import CAPITALS, adjusted_rand, haversine_km, within_between  # noqa: E402


def test_every_market_has_a_capital():
    markets = set(pd.read_csv(ROOT / "docs/market_list.csv")["series_id"])
    assert markets <= set(CAPITALS)


def test_haversine_london_paris():
    assert abs(haversine_km(CAPITALS["United Kingdom"], CAPITALS["France"]) - 344) < 5


def test_adjusted_rand_bounds():
    a = np.array([1, 1, 2, 2, 3, 3])
    assert adjusted_rand(a, np.array(list("xxyyzz"))) == 1.0
    assert adjusted_rand(a, np.array(list("xyzxyz"))) < 0.1


def test_within_between_ignores_diagonal_and_missing():
    corr = np.array([[1, 0.5, 0.1], [0.5, 1, np.nan], [0.1, np.nan, 1]])
    within, between = within_between(corr, np.array(["A", "A", "B"]))
    assert within == 0.5 and between == 0.1
