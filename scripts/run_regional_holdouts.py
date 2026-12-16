"""Fixed regional holdouts. Run from the repo root with PYTHONPATH=src."""
from __future__ import annotations

import argparse
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_backtest import load_samples
from housing_forecast.backtesting.manifest import make_manifest, write_manifest
from housing_forecast.backtesting.runner import run_backtest, training_samples
from housing_forecast.backtesting.splits import last_label_origin, make_splits
from housing_forecast.config import load_config
from housing_forecast.data.contract import check_alignment
from housing_forecast.data.transforms import prepare_panel
from housing_forecast.models.baselines import NoChange
from housing_forecast.models.transformer import TransformerForecaster

OUT = Path("results/regional_holdouts")
PANEL = "data/interim/panel_quarterly.csv"
CPI = "data/interim/taiwan_cpi_monthly.csv"
HOLDOUTS = {
    "Europe": ["Germany", "Spain", "Sweden", "Poland", "United Kingdom"],
    "ESSA": ["Taiwan_national", "Indonesia"],
    "Western Asia": ["Türkiye"],
    "North America": ["Canada"],
    "South America": ["Chile"],
    "Oceania": ["New Zealand"],
}
HOME = {market: region for region, markets in HOLDOUTS.items() for market in markets}


def region_pools():
    inventory = pd.read_csv("docs/market_list.csv").set_index("series_id")
    labels = inventory.region.replace({
        "Northern Europe": "Europe", "Eastern Europe": "Europe", "Southern Europe": "Europe",
        "Western Europe": "Europe", "Asia": "ESSA", "Middle East": "Western Asia",
        "Latin America": "South America",
    })
    labels.loc["Mexico"] = "North America"
    labels = labels.drop("South Africa")
    if labels.loc[list(HOME)].to_dict() != HOME or set(labels) != set(HOLDOUTS):
        raise ValueError("Inventory does not match the agreed geographic split")
    train = labels.drop(list(HOME))
    if len(labels) != 47 or not labels.index.is_unique:
        raise ValueError("Expected 47 distinct markets across six groups")
    return {region: sorted(train[train.eq(region)].index) for region in HOLDOUTS}


def pool(members):
    return lambda meta: (meta.geography_level.eq("national") & meta.series_id.isin(members)).to_numpy()


def initialize(config, data, groups, output):
    global cfg, samples, pools, OUT
    OUT = output
    torch.set_num_threads(1)
    cfg, samples, pools = config, data, groups


def fit_fold(task):
    split, name, horizons = task
    baseline = name == "no_change"
    members = sum(pools.values(), []) if baseline else pools[name]
    # Only mask evaluation labels. Training and the 20-output architecture stay intact.
    y = samples.y.copy()
    held = samples.meta.series_id.isin(cfg["target"]["eval_series"]).to_numpy()
    y[np.ix_(held, ~horizons)] = np.nan
    pred = run_backtest(samples.replace(y=y), [split], NoChange if baseline else TransformerForecaster,
                        cfg, pool(members), model_name=name)
    dest = OUT / split.phase / "folds" / f"{split.split_id}_{name}.csv.gz"
    temp = dest.with_suffix(".tmp")
    pred.to_csv(temp, index=False, compression="gzip")
    temp.replace(dest)
    return dest


def correlations(config, groups):
    data = prepare_panel(pd.read_csv(PANEL), pd.read_csv(CPI), config)
    growth = data.pivot(index="quarter", columns="series_id", values="hpi_qoq")
    growth.index = pd.PeriodIndex(growth.index, freq="Q")
    growth = growth.reindex(pd.period_range(growth.index.min(), "2014Q4", freq="Q"))
    rows = []
    for lag in [0, 1]:
        past = growth.shift(lag)
        for market in config["target"]["eval_series"]:
            home = HOME.get(market, "Africa")
            for region, members in groups.items():
                for peer in members:
                    pairs = pd.concat([growth[market], past[peer]], axis=1).dropna()
                    corr = pairs.iloc[:, 0].corr(pairs.iloc[:, 1]) if len(pairs) >= 2 else np.nan
                    rows.append((market, home, peer, region, lag, len(pairs), corr))
    pd.DataFrame(rows, columns=["holdout", "home_region", "training_market", "training_region",
                                "peer_lag_quarters", "overlap_quarters", "correlation"]
                 ).to_csv(OUT / "pretest_cross_correlations.csv", index=False)


def summarize(config, groups, phase, tasks):
    output = OUT / phase
    for model in [*groups, "no_change"]:
        folds = [output / "folds" / f"{s.split_id}_{model}.csv.gz"
                 for s, name, _ in tasks if name == model]
        frame = pd.concat([pd.read_csv(path) for path in folds], ignore_index=True)
        stochastic = model != "no_change"
        seeds = config["run"]["seeds"] if stochastic else config["run"]["seeds"][:1]
        path = output / f"preds_{model}.csv.gz"
        frame.to_csv(path, index=False, compression="gzip")
        write_manifest(path, make_manifest(config, experiment=OUT.name, phase=phase, model=model,
                       base_model="transformer" if stochastic else model, pool=model, stochastic=stochastic,
                       seeds=seeds, panel_path=PANEL, cpi_path=CPI,
                       countries=groups.get(model, sum(groups.values(), []))))
    score_saved(config, groups, phase)
    for split, model, _ in tasks:
        (output / "folds" / f"{split.split_id}_{model}.csv.gz").unlink()
    (output / "folds").rmdir()


def score_saved(config, groups, phase):
    """Mean absolute price-level miss after averaging log-growth forecasts over seeds."""
    output = OUT / phase
    seeds = {model: config["run"]["seeds"] for model in groups}
    seeds["no_change"] = config["run"]["seeds"][:1]
    preds = pd.concat([pd.read_csv(output / f"preds_{model}.csv.gz") for model in seeds],
                      ignore_index=True)
    check_alignment(preds, expected_seeds=seeds)
    dates = preds.groupby(["model", "series_id", "horizon", "origin_quarter"], as_index=False).agg(
        y_true=("y_true", "first"), y_pred=("y_pred", "mean"))
    dates["miss_pct"] = 100 * np.abs(np.expm1(dates.y_pred - dates.y_true))
    metrics = dates.groupby(["model", "series_id", "horizon"], as_index=False).agg(
        avg_miss_pct=("miss_pct", "mean"), n_origins=("miss_pct", "size"))
    metrics.to_csv(output / "avg_miss_by_market.csv", index=False)
    main = metrics[metrics.horizon.eq(config["target"]["main_horizon"])]
    scores = main.pivot(index="series_id", columns="model", values="avg_miss_pct").loc[config["target"]["eval_series"]]
    scores.insert(0, "home_region", scores.index.map(lambda market: HOME.get(market, "Africa")))
    scores["n_origins"] = main.groupby("series_id").n_origins.first()
    scores["best_region"] = scores[list(groups)].idxmin(axis=1)
    scores["home_minus_best_outside_pp"] = [
        row[HOME[market]] - row[[r for r in groups if r != HOME[market]]].min() if market in HOME else np.nan
        for market, row in scores.iterrows()]
    scores.to_csv(output / "four_quarter_avg_miss_pct.csv")


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--score-only", action="store_true", help="rescore existing forecasts")
    parser.add_argument("--south-africa", action="store_true", help="evaluate South Africa on the original regional training pools")
    args = parser.parse_args()
    config = load_config("configs/experiment_long.toml")
    # The regional protocol permits validation outcomes to mature during test years.
    config["periods"]["validation_end"] = "2014Q4"
    config["target"]["eval_series"] = list(HOME)
    if args.south_africa:
        config["target"]["eval_series"] = ["South Africa"]
        OUT = OUT.parent / "regional_holdouts_south_africa"
    groups = region_pools()
    if args.score_only:
        for phase in ["validation", "test"]:
            score_saved(config, groups, phase)
        return
    data = load_samples(config, PANEL, CPI)
    OUT.mkdir(parents=True, exist_ok=True)
    correlations(config, groups)
    tasks_by_phase = {}
    for phase in ["validation", "test"]:
        directory = OUT / phase
        (directory / "folds").mkdir(parents=True, exist_ok=True)
        tasks = []
        coverage = []
        for split in make_splits(config, phase, last_label_origin(data, config["target"]["eval_series"]), allow_test=True):
            supported = np.ones(len(data.horizons), dtype=bool)
            for name, members in groups.items():
                train = training_samples(data, split, pool(members))
                active = sorted(train.meta.series_id.unique())
                available = np.isfinite(train.y).any(axis=0)
                if set(active).intersection([*HOME, "South Africa"]) or not available.any():
                    raise ValueError(f"Invalid training pool for {name} in {split.split_id}")
                supported &= available
                coverage.append((split.split_id, name, len(train), len(active), " | ".join(active),
                                 " ".join(str(h) for h, ok in zip(data.horizons, available) if not ok)))
            tasks.extend((split, name, supported) for name in [*groups, "no_change"])
        pd.DataFrame(coverage, columns=["split_id", "region", "training_rows", "active_markets",
                                        "training_markets", "unavailable_horizons"]
                     ).to_csv(directory / "training_coverage.csv", index=False)
        tasks_by_phase[phase] = tasks

    with multiprocessing.get_context("spawn").Pool(args.workers, initialize, (config, data, groups, OUT)) as workers:
        for phase, tasks in tasks_by_phase.items():
            for i, path in enumerate(workers.imap_unordered(fit_fold, tasks), 1):
                print(f"{phase} {i}/{len(tasks)} {path.stem}", flush=True)
            summarize(config, groups, phase, tasks)


if __name__ == "__main__":
    main()
