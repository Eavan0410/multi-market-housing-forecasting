"""Do national house prices move together by geography?

For each window, correlate real house-price growth between every pair of national markets
and ask whether the structure follows geography:

  1. within-region vs between-region correlation, with a region-label permutation test
  2. correlation vs distance between capitals (Mantel test, countries permuted)
  3. hierarchical clusters of the correlation matrix vs geographic regions (adjusted Rand index)
  4. lead-lag: cross-correlation at -4..+4 quarters, within vs between regions

Main window 2000Q1-2014Q4 (before the test period); 2015Q1 onward is shown for comparison.
Growth is the model input `hpi_qoq` (quarterly log growth of real HPI; Taiwan CPI-deflated).
Four-quarter growth is a robustness check, because Taiwan's index is not seasonally adjusted.

Writes to results/cross_correlation/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform

from housing_forecast.config import load_config
from housing_forecast.data.transforms import prepare_panel

OUT = Path("results/cross_correlation")
WINDOWS = {"2000-2014": ("2000Q1", "2014Q4"), "2015-2025": ("2015Q1", "2025Q4")}
MIN_OVERLAP = 32  # quarters
LAGS = range(-4, 5)
N_PERM = 9999

# Capital cities (lat, lon); Taiwan_national -> Taipei.
CAPITALS = {
    "Australia": (-35.28, 149.13), "Austria": (48.21, 16.37), "Belgium": (50.85, 4.35),
    "Brazil": (-15.79, -47.88), "Bulgaria": (42.70, 23.32), "Canada": (45.42, -75.70),
    "Chile": (-33.45, -70.67), "China": (39.90, 116.40), "Colombia": (4.71, -74.07),
    "Croatia": (45.81, 15.98), "Czechia": (50.08, 14.44), "Denmark": (55.68, 12.57),
    "Estonia": (59.44, 24.75), "Finland": (60.17, 24.94), "France": (48.86, 2.35),
    "Germany": (52.52, 13.40), "Greece": (37.98, 23.73), "Hungary": (47.50, 19.04),
    "Iceland": (64.15, -21.94), "India": (28.61, 77.21), "Indonesia": (-6.21, 106.85),
    "Ireland": (53.35, -6.26), "Israel": (31.77, 35.21), "Italy": (41.90, 12.50),
    "Japan": (35.68, 139.69), "Latvia": (56.95, 24.11), "Lithuania": (54.69, 25.28),
    "Luxembourg": (49.61, 6.13), "Mexico": (19.43, -99.13), "Netherlands": (52.37, 4.90),
    "New Zealand": (-41.29, 174.78), "Norway": (59.91, 10.75), "Poland": (52.23, 21.01),
    "Portugal": (38.72, -9.14), "Romania": (44.43, 26.10), "Russia": (55.76, 37.62),
    "Saudi Arabia": (24.71, 46.68), "Slovak Republic": (48.15, 17.11), "Slovenia": (46.06, 14.51),
    "South Africa": (-25.75, 28.19), "South Korea": (37.57, 126.98), "Spain": (40.42, -3.70),
    "Sweden": (59.33, 18.07), "Switzerland": (46.95, 7.45), "Taiwan_national": (25.03, 121.57),
    "Türkiye": (39.93, 32.86), "United Kingdom": (51.51, -0.13), "United States": (38.90, -77.04),
}
# Broad groups for colouring figures (statistics use the finer regions).
GROUP = {"Europe": "Europe", "Asia": "Asia", "North America": "Americas", "Latin America": "Americas",
         "Oceania": "Other", "Middle East": "Other", "Africa": "Other"}
GROUP_COLORS = {"Europe": "#257de0", "Asia": "#f47230", "Americas": "#00b894", "Other": "#f2a600"}


def regions() -> pd.Series:
    r = pd.read_csv("docs/market_list.csv").set_index("series_id")["region"].astype(str)
    return r.where(~r.str.contains("Europe"), "Europe")


def growth_table(cfg, panel, cpi) -> pd.DataFrame:
    d = prepare_panel(pd.read_csv(panel), pd.read_csv(cpi), cfg)
    d = d[d["geography_level"].eq("national")]
    g = d.pivot(index="quarter", columns="series_id", values="hpi_qoq")
    g.index = pd.PeriodIndex(g.index, freq="Q")
    return g.reindex(pd.period_range(g.index.min(), g.index.max(), freq="Q"))


def haversine_km(a, b) -> float:
    (la1, lo1), (la2, lo2) = np.radians(a), np.radians(b)
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(h))


def upper(m: np.ndarray) -> np.ndarray:
    return m[np.triu_indices_from(m, k=1)]


def within_between(corr: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    same = upper(labels[:, None] == labels[None, :])
    c = upper(corr)
    ok = np.isfinite(c)
    return c[same & ok].mean(), c[~same & ok].mean()


def adjusted_rand(a, b) -> float:
    ct = pd.crosstab(a, b).to_numpy()
    comb = lambda x: x * (x - 1) / 2
    index = comb(ct).sum()
    ra, cb, n = comb(ct.sum(1)).sum(), comb(ct.sum(0)).sum(), comb(ct.sum())
    expected = ra * cb / n
    return (index - expected) / ((ra + cb) / 2 - expected)


def analyse(g: pd.DataFrame, region: pd.Series, window: str, measure: str, rng) -> tuple[dict, pd.DataFrame]:
    keep = g.columns[g.notna().sum() >= MIN_OVERLAP]
    g = g[keep]
    corr = g.corr(min_periods=MIN_OVERLAP)
    markets = list(corr.index)
    labels = region.loc[markets].to_numpy()
    c = corr.to_numpy()

    w, b = within_between(c, labels)
    perm = np.array([np.subtract(*within_between(c, rng.permutation(labels))) for _ in range(N_PERM)])
    p_region = (1 + (perm >= w - b).sum()) / (N_PERM + 1)

    dist = np.array([[haversine_km(CAPITALS[i], CAPITALS[j]) for j in markets] for i in markets])
    logd, cu = upper(np.log1p(dist)), upper(c)
    ok = np.isfinite(cu)
    mantel = np.corrcoef(logd[ok], cu[ok])[0, 1]
    null = []
    for _ in range(N_PERM):
        idx = rng.permutation(len(markets))
        cp = upper(c[np.ix_(idx, idx)])
        ok2 = np.isfinite(cp)
        null.append(np.corrcoef(logd[ok2], cp[ok2])[0, 1])
    p_mantel = (1 + (np.array(null) <= mantel).sum()) / (N_PERM + 1)

    filled = np.nan_to_num(c, nan=0.0)
    np.fill_diagonal(filled, 1.0)
    z = linkage(squareform(1 - filled, checks=False), method="average")
    k = len(set(labels))
    clusters = fcluster(z, k, criterion="maxclust")
    ari = adjusted_rand(clusters, labels)
    ari_null = np.array([adjusted_rand(clusters, rng.permutation(labels)) for _ in range(N_PERM)])
    p_ari = (1 + (ari_null >= ari).sum()) / (N_PERM + 1)

    order = [markets[i] for i in leaves_list(z)]
    corr.loc[order, order].to_csv(OUT / f"correlation_matrix_{measure}_{window}.csv")
    pd.DataFrame({"series_id": markets, "region": labels, "cluster": clusters}).to_csv(
        OUT / f"clusters_{measure}_{window}.csv", index=False)

    tri = corr.where(np.triu(np.ones(c.shape, bool), 1))
    tri.index.name, tri.columns.name = "market_a", "market_b"
    long = tri.stack().dropna().rename("corr").reset_index()
    long["region_a"], long["region_b"] = region.loc[long.market_a].to_numpy(), region.loc[long.market_b].to_numpy()
    long["distance_km"] = [haversine_km(CAPITALS[a], CAPITALS[b]) for a, b in zip(long.market_a, long.market_b)]
    long["same_region"] = long.region_a.eq(long.region_b)
    long[["region_a", "region_b"]] = np.sort(long[["region_a", "region_b"]].to_numpy(), axis=1)
    long.groupby(["region_a", "region_b"])["corr"].agg(["mean", "median", "size"]).round(3).reset_index().to_csv(
        OUT / f"region_pair_summary_{measure}_{window}.csv", index=False)

    row = {"window": window, "measure": measure, "n_markets": len(markets), "n_regions": k,
           "within_region_mean": w, "between_region_mean": b, "difference": w - b, "p_region": p_region,
           "mantel_r_logdistance": mantel, "p_mantel": p_mantel,
           "cluster_vs_region_ari": ari, "p_ari": p_ari}
    return row, long.assign(window=window, measure=measure)


def lead_lag(g: pd.DataFrame, region: pd.Series, window: str) -> pd.DataFrame:
    keep = g.columns[g.notna().sum() >= MIN_OVERLAP]
    rows = []
    for i, a in enumerate(keep):
        for b in keep[i + 1:]:
            for lag in LAGS:  # positive lag: market_a leads market_b by `lag` quarters
                pair = pd.concat([g[a].shift(lag), g[b]], axis=1).dropna()
                if len(pair) >= MIN_OVERLAP:
                    rows.append((window, a, b, lag, pair.iloc[:, 0].corr(pair.iloc[:, 1]),
                                 region[a] == region[b]))
    return pd.DataFrame(rows, columns=["window", "market_a", "market_b", "lag", "corr", "same_region"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/experiment_long.toml")
    ap.add_argument("--panel", default="data/interim/panel_quarterly.csv")
    ap.add_argument("--cpi", default="data/interim/taiwan_cpi_monthly.csv")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    region = regions()
    qoq = growth_table(load_config(args.config), args.panel, args.cpi)
    missing = set(qoq.columns) - set(CAPITALS) | set(qoq.columns) - set(region.index)
    if missing:
        raise ValueError(f"no capital or region for {sorted(missing)}")
    yoy = qoq.rolling(4, min_periods=4).sum()

    tests, pairs, lags = [], [], []
    for window, (start, end) in WINDOWS.items():
        for measure, g in (("qoq", qoq), ("yoy", yoy)):
            row, long = analyse(g.loc[start:end], region, window, measure, rng)
            tests.append(row)
            pairs.append(long)
        lags.append(lead_lag(qoq.loc[start:end], region, window))
    tests = pd.DataFrame(tests)
    tests.to_csv(OUT / "geography_tests.csv", index=False)
    pairs = pd.concat(pairs, ignore_index=True)
    pairs.to_csv(OUT / "pair_correlations.csv", index=False)
    lags = pd.concat(lags, ignore_index=True)
    lag_summary = lags.groupby(["window", "same_region", "lag"])["corr"].mean().unstack("lag").round(3)
    peak = (lags.loc[lags.groupby(["window", "market_a", "market_b"])["corr"].idxmax()]
            .groupby("window")["lag"].apply(lambda s: (s == 0).mean()).rename("share_pairs_peak_at_lag0"))
    lag_summary.to_csv(OUT / "lead_lag_summary.csv")
    peak.to_csv(OUT / "lead_lag_peak_share.csv")

    plot_heatmaps(region)
    plot_distance(pairs)
    plot_lead_lag(lags)
    print(tests.round(3).to_string(index=False))
    print(lag_summary.to_string())
    print(peak.round(3).to_string())


def plot_heatmaps(region) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Patch

    cmap = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
    cmap.set_bad("#ffffff")
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.4), gridspec_kw={"wspace": 0.42})
    for ax, window in zip(axes, WINDOWS):
        m = pd.read_csv(OUT / f"correlation_matrix_qoq_{window}.csv", index_col=0)
        im = ax.imshow(m.to_numpy(), cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
        names = [s.replace("_national", "") for s in m.index]
        ax.set_xticks(range(len(m)), names, rotation=90, fontsize=6.5)
        ax.set_yticks(range(len(m)), names, fontsize=6.5)
        for tick, s in zip(ax.get_yticklabels(), m.index):
            tick.set_color(GROUP_COLORS[GROUP[region[s]]])
        for tick, s in zip(ax.get_xticklabels(), m.index):
            tick.set_color(GROUP_COLORS[GROUP[region[s]]])
        ax.set_title(f"{window}: {len(m)} markets, ordered by clustering", fontsize=10)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    cb = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.02)
    cb.set_label("Correlation of quarterly real house-price growth")
    cb.outline.set_visible(False)
    fig.legend(handles=[Patch(color=c, label=f"{g} (label colour)") for g, c in GROUP_COLORS.items()],
               loc="upper center", bbox_to_anchor=(0.45, 0.04), ncol=4, frameon=False, fontsize=9)
    fig.savefig(OUT / "correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_distance(pairs) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    q = pairs[pairs.measure.eq("qoq")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, window in zip(axes, WINDOWS):
        w = q[q.window.eq(window)]
        for same, color, label in ((False, "#f47230", "Different regions"), (True, "#257de0", "Same region")):
            s = w[w.same_region.eq(same)]
            ax.scatter(s.distance_km, s["corr"], s=9, color=color, alpha=0.45, lw=0, label=f"{label} ({len(s)} pairs)")
        bins = np.logspace(np.log10(max(w.distance_km.min(), 100)), np.log10(w.distance_km.max()), 9)
        mid = w.groupby(pd.cut(w.distance_km, bins), observed=True).agg(d=("distance_km", "median"), c=("corr", "median"))
        ax.plot(mid.d, mid.c, color="#0b0b0b", lw=2, label="Median by distance band")
        ax.set_xscale("log")
        ax.axhline(0, color="#b3b3b3", lw=0.8)
        ax.set_title(window, fontsize=10)
        ax.set_xlabel("Distance between capitals (km, log scale)")
        ax.grid(alpha=0.25)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].set_ylabel("Correlation of quarterly real HPI growth")
    axes[0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "correlation_vs_distance.png", dpi=150)
    plt.close(fig)


def plot_lead_lag(lags) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, window in zip(axes, WINDOWS):
        w = lags[lags.window.eq(window)].copy()
        w["abs_lag"] = w["lag"].abs()
        for same, color, label in ((True, "#257de0", "Same region"), (False, "#f47230", "Different regions")):
            s = w[w.same_region.eq(same)].groupby("abs_lag")["corr"].mean()
            ax.plot(s.index, s.values, marker="o", ms=5, lw=2, color=color, label=label)
        ax.set_title(window, fontsize=10)
        ax.set_xlabel("Lag between the two markets (quarters, either direction)")
        ax.set_xticks(range(5))
        ax.grid(alpha=0.25)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].set_ylabel("Mean cross-correlation")
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "lead_lag.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
