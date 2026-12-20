"""Score the regional transfer experiments (run_region_transfer.py).

Writes to results/region_transfer_122/<phase>/:
  transfer_summary.csv   target region x training pool: average % miss and RMSE ratio to the all-market model
  transfer_ratio_ci.csv  paired block-bootstrap intervals for the RMSE ratios (h3-6, h16-20)
  holdout_by_market.csv  cluster holdout: per held-out market, held-out vs all-market model
  holdout_ratio_ci.csv   cluster holdout: bootstrap intervals over the held-out markets
  miss_by_horizon.png    average % miss by horizon, one panel per target region
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run_region_transfer import HOLDOUT, HOLDOUT_MARKETS, MARKET_LIST, OUT_DIR, region_of
from housing_forecast.config import load_config
from housing_forecast.data.contract import check_alignment
from housing_forecast.evaluation.markets import metrics_by_market, paired_ratio_bootstrap, relative_to_reference

REFERENCE = "transformer__national"
MODELS = {
    "transformer__national": "All markets",
    "transformer__europe_only": "Europe only",
    "transformer__asia_only": "Asia only",
    "transformer__cluster_holdout": "All minus held-out markets",
    "ar__national": "Per-market AR",
    "no_change__national": "No change",
}
SHOW_HORIZONS = (4, 8, 12, 20)


def average_miss(preds: pd.DataFrame) -> pd.DataFrame:
    """Per model x market x horizon: mean absolute % miss of the price level (seed-averaged forecast)."""
    p = (preds.groupby(["model", "series_id", "origin_quarter", "horizon"])
         .agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean")).reset_index())
    p["miss_pct"] = 100 * np.abs(np.exp(p["y_pred"] - p["y_true"]) - 1)
    return (p.groupby(["model", "series_id", "horizon"])
            .agg(miss_pct=("miss_pct", "mean"), n_origins=("miss_pct", "size")).reset_index())


def preds_path(d: Path, model: str) -> Path:
    """A fresh run writes plain .csv (preferred); committed predictions are gzipped (.csv.gz)."""
    csv = d / f"preds_{model}.csv"
    return csv if csv.exists() else d / f"preds_{model}.csv.gz"


def bootstrap(preds, model, markets, cfg):
    q = preds[preds["series_id"].isin(markets) & preds["model"].isin([model, REFERENCE])]
    ci = paired_ratio_bootstrap(q, model, REFERENCE, cfg)
    return ci.assign(model_a=model, model_b=REFERENCE)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", default="validation", choices=["validation", "test"])
    ap.add_argument("--config", default="configs/experiment_long.toml")
    ap.add_argument("--min-origins", type=int, default=8)
    args = ap.parse_args()

    cfg = load_config(args.config)
    d = OUT_DIR / args.phase
    preds = pd.concat([pd.read_csv(preds_path(d, m)) for m in MODELS], ignore_index=True)
    seeds = cfg["run"]["seeds"]
    deterministic = set(cfg["run"]["deterministic_models"])
    check_alignment(preds, expected_seeds={m: seeds[:1] if m.split("__")[0] in deterministic else seeds
                                           for m in MODELS})
    regions = region_of(pd.read_csv(MARKET_LIST))
    preds["region"] = preds["series_id"].map(regions)

    rel = relative_to_reference(metrics_by_market(preds), REFERENCE, args.min_origins)
    miss = average_miss(preds)
    miss = miss[miss["n_origins"] >= args.min_origins]
    scored = set(rel["series_id"])

    # (b) Train on one region, test on another
    targets = {"Asia": sorted(m for m in scored if regions[m] == "Asia"),
               "Europe": sorted(m for m in scored if regions[m] == "Europe")}
    transfer_models = ["transformer__national", "transformer__europe_only", "transformer__asia_only",
                       "ar__national", "no_change__national"]
    rows, cis = [], []
    for target, markets in targets.items():
        for model in transfer_models:
            r = rel[rel["model"].eq(model) & rel["series_id"].isin(markets)]
            m = miss[miss["model"].eq(model) & miss["series_id"].isin(markets)]
            row = {"target_region": target, "model": model, "training_pool": MODELS[model],
                   "n_markets": r["series_id"].nunique()}
            for h in SHOW_HORIZONS:
                row[f"miss_h{h}"] = m.loc[m["horizon"].eq(h), "miss_pct"].median()
            for lo, hi in ((3, 6), (16, 20)):
                band = r[r["horizon"].between(lo, hi)].groupby("series_id")["rel_rmse"].median()
                row[f"rel_rmse_h{lo}-{hi}"] = band.median()
            rows.append(row)
            if model != REFERENCE:
                cis.append(bootstrap(preds, model, markets, cfg).assign(target_region=target))
    pd.DataFrame(rows).to_csv(d / "transfer_summary.csv", index=False)
    pd.concat(cis).to_csv(d / "transfer_ratio_ci.csv", index=False)

    # (c) Hold out a few markets from each region, test on them
    held = sorted(m for m in HOLDOUT_MARKETS if m in scored)
    by_market = []
    for market in held:
        row = {"series_id": market, "region": regions[market]}
        for model, tag in (("transformer__cluster_holdout", "holdout"), (REFERENCE, "all"),
                           ("ar__national", "ar")):
            m = miss[miss["model"].eq(model) & miss["series_id"].eq(market)].set_index("horizon")["miss_pct"]
            for h in SHOW_HORIZONS:
                row[f"miss_h{h}_{tag}"] = m.get(h, np.nan)
        r = rel[rel["model"].eq("transformer__cluster_holdout") & rel["series_id"].eq(market)]
        for lo, hi in ((3, 6), (16, 20)):
            row[f"rel_rmse_h{lo}-{hi}"] = r.loc[r["horizon"].between(lo, hi), "rel_rmse"].median()
        by_market.append(row)
    pd.DataFrame(by_market).to_csv(d / "holdout_by_market.csv", index=False)
    groups = {"all held-out": held, "Europe held-out": [m for m in held if regions[m] == "Europe"],
              "non-Europe held-out": [m for m in held if regions[m] != "Europe"]}
    hold_ci = [bootstrap(preds, "transformer__cluster_holdout", ms, cfg).assign(group=g)
               for g, ms in groups.items() if ms]
    pd.concat(hold_ci).to_csv(d / "holdout_ratio_ci.csv", index=False)

    plot(miss, targets, held, d / "miss_by_horizon.png", args.phase)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(pd.concat(cis).round(3).to_string(index=False))
    print(pd.DataFrame(by_market).round(2).to_string(index=False))
    print(pd.concat(hold_ci).round(3).to_string(index=False))


def plot(miss, targets, held, path: Path, phase: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"transformer__national": "#5b3fa0", "transformer__europe_only": "#1f77b4",
              "transformer__asia_only": "#d62728", "transformer__cluster_holdout": "#2ca02c",
              "ar__national": "#7f7f7f", "no_change__national": "#bbbbbb"}
    panels = [(f"Target: Asian markets ({len(targets['Asia'])})", targets["Asia"],
               ["transformer__national", "transformer__asia_only", "transformer__europe_only", "ar__national"]),
              (f"Target: European markets ({len(targets['Europe'])})", targets["Europe"],
               ["transformer__national", "transformer__europe_only", "transformer__asia_only", "ar__national"]),
              (f"Held-out markets ({len(held)})", held,
               ["transformer__national", "transformer__cluster_holdout", "ar__national"])]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for ax, (title, markets, models) in zip(axes, panels):
        for model in models:
            g = (miss[miss["model"].eq(model) & miss["series_id"].isin(markets)]
                 .groupby("horizon")["miss_pct"].median())
            ax.plot(g.index, g.values, marker="o", ms=3, color=colors[model], label=MODELS[model],
                    ls="--" if model == "ar__national" else "-")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Forecast horizon (quarters)")
        ax.set_xticks([1, 4, 8, 12, 16, 20])
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Average % miss of price level (median across markets)")
    fig.suptitle(f"Regional transfer, {phase} period", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
