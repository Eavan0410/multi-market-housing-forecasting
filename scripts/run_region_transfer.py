"""Regional transfer experiments for the shared Transformer.

Setups (training pool; forecasts are always made for every national market):

  europe_only      train on European markets only
  asia_only        train on Asian markets only
  cluster_holdout  train on all national markets except a few held out from each region

Europe-only forecasts for Asian markets answer "train on Europe, test on Asia";
Asia-only forecasts for European markets answer the reverse. The all-market reference
(`transformer__national`) is produced with run_backtest.py into the same folder, so
every comparison uses runs from one machine and one panel file.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from run_backtest import load_samples
from housing_forecast.backtesting.manifest import make_manifest, write_manifest
from housing_forecast.backtesting.runner import run_backtest, training_samples
from housing_forecast.backtesting.splits import end_series, last_label_origin, make_splits
from housing_forecast.config import load_config
from housing_forecast.data.contract import check_alignment
from housing_forecast.models.transformer import TransformerForecaster

MARKET_LIST = Path("docs/market_list.csv")
OUT_DIR = Path("results/region_transfer_122")

# Held out from training in cluster_holdout, chosen per region before seeing any result.
# Europe: one market from each European sub-region plus Germany; Asia and the Americas:
# the markets with the longest usable history after the region's anchor market.
HOLDOUT = {
    "Europe": ["United Kingdom", "Germany", "Spain", "Sweden", "Poland"],
    "Asia": ["Japan", "Taiwan_national"],
    "Latin America": ["Chile"],
    "North America": ["Canada"],
}
HOLDOUT_MARKETS = [m for markets in HOLDOUT.values() for m in markets]


def region_of(market_list: pd.DataFrame) -> dict[str, str]:
    """Map series_id -> broad region (all European sub-regions become "Europe")."""
    region = market_list.set_index("series_id")["region"].astype(str)
    return region.where(~region.str.contains("Europe"), "Europe").to_dict()


def training_markets(setup: str, regions: dict[str, str]) -> list[str]:
    if setup == "europe_only":
        return sorted(m for m, r in regions.items() if r == "Europe")
    if setup == "asia_only":
        return sorted(m for m, r in regions.items() if r == "Asia")
    if setup == "cluster_holdout":
        return sorted(m for m in regions if m not in HOLDOUT_MARKETS)
    raise ValueError(setup)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setup", required=True, choices=["europe_only", "asia_only", "cluster_holdout"])
    ap.add_argument("--config", default="configs/experiment_long.toml")
    ap.add_argument("--panel", default="data/interim/panel_quarterly.csv")
    ap.add_argument("--cpi", default="data/interim/taiwan_cpi_monthly.csv")
    ap.add_argument("--phase", default="validation", choices=["validation", "test"])
    ap.add_argument("--unlock-test", action="store_true", help="score the test period")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    cfg = load_config(args.config)
    regions = region_of(pd.read_csv(MARKET_LIST))
    markets = training_markets(args.setup, regions)
    seeds = cfg["run"]["seeds"]
    label = f"transformer__{args.setup}"

    samples = load_samples(cfg, args.panel, args.cpi)
    national = samples.meta["geography_level"].eq("national")
    unknown = set(samples.meta.loc[national, "series_id"]) - set(regions)
    if unknown:
        ap.error(f"markets missing from {MARKET_LIST}: {sorted(unknown)}")

    def pool(meta):
        return (meta["geography_level"].eq("national") & meta["series_id"].isin(markets)).to_numpy()

    splits = make_splits(cfg, args.phase, last_label_origin(samples, end_series(cfg)), allow_test=args.unlock_test)
    if not splits:
        ap.error(f"no {args.phase} folds")
    coverage = []
    for split in splits:
        train = training_samples(samples, split, pool)
        active = sorted(train.meta["series_id"].unique())
        if args.setup == "cluster_holdout" and set(active) & set(HOLDOUT_MARKETS):
            raise ValueError(f"held-out market in training for {split.split_id}")
        coverage.append({"setup": args.setup, "split_id": split.split_id, "n_train_markets": len(active),
                         "n_train_rows": len(train), "train_markets": " | ".join(active)})

    print(f"{label}: {len(markets)} candidate training markets, {len(splits)} folds, {len(seeds)} seeds", flush=True)
    preds = run_backtest(samples, splits, TransformerForecaster, cfg, pool, model_name=label)
    preds.attrs.clear()
    check_alignment(preds, expected_seeds={label: seeds})

    out = args.out_dir / args.phase
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"preds_{label}.csv"
    manifest = make_manifest(cfg, experiment="region_transfer", phase=args.phase, model=label,
                             base_model="transformer", pool=args.setup, stochastic=True, seeds=seeds,
                             panel_path=args.panel, cpi_path=args.cpi)
    manifest["train_series"] = markets
    if args.setup == "cluster_holdout":
        manifest["held_out_series"] = HOLDOUT
    preds.to_csv(path, index=False)
    write_manifest(path, manifest)
    pd.DataFrame(coverage).to_csv(out / f"training_coverage_{args.setup}.csv", index=False)
    print(f"Saved {len(preds)} predictions to {path}", flush=True)


if __name__ == "__main__":
    main()
