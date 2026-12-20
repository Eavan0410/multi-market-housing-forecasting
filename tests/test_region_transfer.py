import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_region_transfer import HOLDOUT_MARKETS, region_of, training_markets  # noqa: E402


def regions():
    return region_of(pd.read_csv(ROOT / "docs/market_list.csv"))


def test_european_subregions_merge():
    r = regions()
    assert r["Germany"] == r["Poland"] == r["Sweden"] == r["Spain"] == "Europe"
    assert r["Japan"] == "Asia" and r["Chile"] == "Latin America"


def test_pools_are_disjoint_by_region():
    r = regions()
    europe, asia = training_markets("europe_only", r), training_markets("asia_only", r)
    assert not set(europe) & set(asia)
    assert all(r[m] == "Europe" for m in europe)
    assert set(asia) == {"Japan", "South Korea", "Taiwan_national", "Indonesia", "India", "China"}


def test_cluster_holdout_excludes_every_held_out_market():
    r = regions()
    pool = training_markets("cluster_holdout", r)
    assert not set(pool) & set(HOLDOUT_MARKETS)
    assert set(pool) | set(HOLDOUT_MARKETS) == set(r)
    assert {r[m] for m in HOLDOUT_MARKETS} == {"Europe", "Asia", "Latin America", "North America"}
