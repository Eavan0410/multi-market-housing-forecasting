"""Forecast vs actual charts at 4, 8, 12, 16 and 20 quarters ahead (test period).

Uses the saved test forecasts only; no model is retrained.
Levels are real HPI rebased to 2015Q1 = 100, rebuilt from the published
one-quarter growth labels, so every market uses the same scale.
Accuracy = average absolute % miss of the forecast price level versus the actual level.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HORIZONS = [4, 8, 12, 16, 20]
SHOW = {"United States": "United States", "Taiwan_national": "Taiwan", "Germany": "Germany"}
MODELS = {  # file stem -> (label, colour, line style)
    "transformer__national": ("Shared Transformer", "#2ca02c", "-"),
    "ar__national": ("Per-market AR", "#1f77b4", "--"),
    "arima__national": ("Per-market ARIMA", "#d62728", ":"),
}
LINE_MODELS = ["transformer__national", "ar__national"]
MIN_DATES = 8


def load(res: Path) -> pd.DataFrame:
    frames = []
    for stem in MODELS:
        d = pd.read_csv(res / f"preds_{stem}.csv")
        # Average the Transformer seeds; deterministic models have one seed.
        d = d.groupby(["series_id", "origin_quarter", "target_quarter", "horizon"], as_index=False) \
             .agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean"))
        d["model"] = stem
        frames.append(d)
    preds = pd.concat(frames, ignore_index=True)
    # Keep only forecasts that every model made, so all models are scored on the same rows.
    key = ["series_id", "origin_quarter", "horizon"]
    counts = preds.groupby(key)["model"].transform("nunique")
    return preds[counts == len(MODELS)].copy()


def real_index(preds: pd.DataFrame) -> pd.DataFrame:
    """Real HPI level per market, 2015Q1 = 100, chained from one-quarter growth labels."""
    one = preds[(preds.horizon == 1) & (preds.model == "transformer__national")]
    rows = []
    for sid, g in one.groupby("series_id"):
        g = g.sort_values("origin_quarter")
        q = pd.PeriodIndex(g.origin_quarter, freq="Q")
        if not (np.diff(q.asi8) == 1).all():
            continue  # skip markets with gaps; the level chain would break
        level = 100 * np.exp(np.concatenate([[0.0], np.cumsum(g.y_true.to_numpy())]))
        quarters = list(g.origin_quarter) + [str(q[-1] + 1)]
        rows += [(sid, qq, lv) for qq, lv in zip(quarters, level)]
    return pd.DataFrame(rows, columns=["series_id", "quarter", "level"])


def accuracy(preds: pd.DataFrame) -> pd.DataFrame:
    p = preds.copy()
    p["miss_pct"] = 100 * np.abs(np.exp(p.y_pred - p.y_true) - 1)
    per_market = p.groupby(["model", "horizon", "series_id"]).agg(miss=("miss_pct", "mean"), n=("miss_pct", "size")).reset_index()
    per_market = per_market[per_market.n >= MIN_DATES]
    return per_market


def plot_horizon(h, preds, levels, per_market, out):
    med = per_market[per_market.horizon == h].groupby("model").miss.median()
    wide = per_market[per_market.horizon == h].pivot(index="series_id", columns="model", values="miss").dropna()
    n_mk = len(wide)
    wins = (wide["transformer__national"] < wide["ar__national"]).sum()

    fig, axes = plt.subplots(1, len(SHOW), figsize=(4.2 * len(SHOW), 3.6), sharey=False)
    for ax, (sid, name) in zip(axes, SHOW.items()):
        lv = levels[levels.series_id == sid].set_index("quarter").level
        sub = preds[(preds.series_id == sid) & (preds.horizon == h)]
        x_act = pd.PeriodIndex(lv.index, freq="Q").to_timestamp()
        ax.plot(x_act, lv.values, color="#222222", lw=2, label="Actual")
        for stem in LINE_MODELS:
            s = sub[sub.model == stem].sort_values("target_quarter")
            base = lv.reindex(s.origin_quarter).to_numpy()
            fc = base * np.exp(s.y_pred.to_numpy())
            label, colour, style = MODELS[stem]
            ax.plot(pd.PeriodIndex(s.target_quarter, freq="Q").to_timestamp(), fc,
                    color=colour, ls=style, lw=1.6, label=f"{label} forecast")
        m = per_market[(per_market.horizon == h) & (per_market.series_id == sid)].set_index("model").miss
        ax.set_title(f"{name}\nmiss: Transformer {m.get('transformer__national', np.nan):.1f}%, "
                     f"AR {m.get('ar__national', np.nan):.1f}%", fontsize=9.5)
        ax.set_ylabel("Real HPI (2015Q1 = 100)" if ax is axes[0] else "")
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=8)
    axes[0].legend(fontsize=8, loc="upper left")
    yrs = "year" if h == 4 else "years"
    fig.suptitle(
        f"Forecasts made {h} quarters ({h // 4} {yrs}) ahead vs actual prices, test period\n"
        f"Average miss across {n_mk} markets (median): Transformer {med['transformer__national']:.1f}%, "
        f"AR {med['ar__national']:.1f}%, ARIMA {med['arima__national']:.1f}%  |  "
        f"Transformer beats AR in {wins} of {n_mk} markets",
        fontsize=10.5)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"horizon_{h:02d}q.{suffix}", dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_summary(per_market, out):
    med = per_market.groupby(["model", "horizon"]).miss.median().unstack(0)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for stem, (label, colour, style) in MODELS.items():
        ax.plot(med.index, med[stem], color=colour, ls=style, lw=2, marker="o", ms=3, label=label)
    ax.set_xticks([1, 4, 8, 12, 16, 20])
    ax.set_xlabel("Quarters ahead")
    ax.set_ylabel("Average miss vs actual price (%)")
    ax.set_title("Forecast error grows with the horizon (median across markets, test)", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"error_by_horizon.{suffix}", dpi=250, bbox_inches="tight")
    plt.close(fig)
    return med


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/long_hpi_122/test")
    args = ap.parse_args()
    res = Path(args.results)
    out = res / "horizon_charts"
    out.mkdir(exist_ok=True)

    preds = load(res)
    levels = real_index(preds)
    per_market = accuracy(preds)
    for h in HORIZONS:
        plot_horizon(h, preds, levels, per_market, out)
    med = plot_summary(per_market, out)

    table = med.loc[[1] + HORIZONS].rename(columns={k: v[0] for k, v in MODELS.items()}).round(2)
    table["markets"] = per_market[per_market.model == "transformer__national"].groupby("horizon").size().loc[[1] + HORIZONS]
    table.to_csv(out / "accuracy_by_horizon.csv")
    print(table.to_string())


if __name__ == "__main__":
    main()
