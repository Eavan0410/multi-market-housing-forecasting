# Cross-correlation vs geography

Do national house prices move together because countries are close? This matters for pooling: a shared model can only borrow short-run dynamics from markets that actually co-move with the target.

## Method

- **Series:** quarterly log growth of real HPI (`hpi_qoq`, the model input; Taiwan deflated by CPI), national markets only. Four-quarter growth is a robustness check, because Taiwan's index is not seasonally adjusted.
- **Windows:** 2000Q1–2014Q4 (main; before the test period, 38 markets with at least 32 quarters) and 2015Q1 onward (all 48 markets). Saudi Arabia, China, Türkiye, India, Romania, Czechia, Brazil and Hungary have too little data for the first window.
- **Regions:** the seven regions in `docs/market_list.csv`, with all European sub-regions merged into Europe.
- **Tests** (9,999 permutations each):
  1. Mean correlation of same-region pairs minus mean of different-region pairs; region labels permuted.
  2. Mantel test: correlation between pair correlation and log distance between capitals; countries permuted.
  3. Hierarchical clustering (average linkage on 1 − correlation, as many clusters as regions) compared with regions using the adjusted Rand index (ARI; 0 = no agreement, 1 = identical).
  4. Lead-lag: cross-correlation at −4…+4 quarters.

## Results

| Window | Growth | Markets | Same region | Different regions | p | Mantel r (log distance) | p | Cluster vs region ARI | p |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2000–2014 | quarterly | 38 | 0.26 | 0.10 | 0.008 | −0.21 | 0.026 | 0.24 | 0.048 |
| 2000–2014 | 4-quarter | 38 | 0.32 | 0.11 | 0.008 | −0.18 | 0.035 | 0.31 | 0.014 |
| 2015–2025 | quarterly | 48 | 0.23 | 0.10 | 0.007 | −0.22 | 0.010 | 0.27 | 0.006 |
| 2015–2025 | 4-quarter | 48 | 0.36 | 0.15 | 0.004 | −0.23 | 0.012 | 0.14 | 0.060 |

![Correlation heatmap](../results/cross_correlation/correlation_heatmap.png)

![Correlation vs distance](../results/cross_correlation/correlation_vs_distance.png)

Mean pair correlation for selected region pairs (quarterly growth):

| Pair | 2000–2014 | 2015–2025 |
|---|---:|---:|
| Europe – Europe | 0.27 (300 pairs) | 0.24 (435) |
| Asia – Asia | −0.04 (6) | 0.09 (15) |
| Latin America – Latin America | 0.05 (3) | 0.09 (6) |
| United States – Canada | 0.10 | 0.81 |
| Australia – New Zealand | 0.51 | 0.68 |
| Europe – North America | 0.30 (50) | 0.31 (60) |
| Europe – Oceania | 0.24 (50) | 0.31 (60) |
| Asia – Europe | 0.01 (100) | 0.15 (180) |
| Europe – Latin America | 0.02 (75) | −0.06 (120) |

Full tables: `results/cross_correlation/` (`geography_tests.csv`, `region_pair_summary_*.csv`, `correlation_matrix_*.csv`, `pair_correlations.csv`, `clusters_*.csv`).

![Lead-lag](../results/cross_correlation/lead_lag.png)

## Findings and observations

1. **Geography matters, but only moderately.** Same-region pairs correlate more than different-region pairs (about 0.25 vs 0.10) and correlation falls with distance, in both windows and for both growth measures (p ≤ 0.035). Correlations are low overall: even within a region a typical pair shares only a few percent of its quarterly variance.
2. **The regional effect is mostly Europe.** Europe accounts for 300 of the 311 same-region pairs in 2000–2014. Outside Europe, same-region pairs correlate no more than different-region pairs (0.05 vs 0.10 in 2000–2014; 0.14 vs 0.10 in 2015–2025).
3. **Asia is not a housing-cycle region.** Asian markets barely co-move with each other (−0.04, then 0.09) or with Europe (0.01, then 0.15). Latin America is similar.
4. **The co-moving bloc is "advanced economies", not a continent.** Europe co-moves with North America and Oceania about as strongly as within itself, and the clusters mix Europe, the US, Canada, Australia, New Zealand and South Africa. Cluster–region agreement is therefore weak (ARI 0.14–0.31).
5. **Co-movement is contemporaneous.** On average cross-correlation is highest at lag 0 and decays with the lag; there is no systematic leader. Only 13–17% of pairs peak exactly at lag 0, so individual lead-lag estimates are noisy.

## Takeaways for the forecasting results

- This explains why **Europe-only training transfers to Asia** at short horizons: the shared model does not rely on Asia co-moving with Europe, because the momentum pattern it learns is generic (see [regional transfer](region_transfer.md)).
- It also shows that the **Asia-only model's long-horizon gain is not about co-movement.** Asian markets do not move together; what they share is a lower long-run growth rate. Pearson correlation removes each market's mean, so it does not measure that common trend.
- For pooling decisions, **economic similarity is a better grouping than continent**: a region embedding or cluster-based pools should group advanced economies together and treat emerging markets separately.

## Limitations

- Correlations from 40–60 quarters are noisy; individual pair values should not be over-read.
- Distance between capitals is a rough proxy for geography (it ignores trade, finance and language links).
- Asia, Latin America and the Middle East have few markets, so their within-region means rest on 1–15 pairs.
- The analysis is descriptive. It uses the latest-vintage HPI and no forecasting information set.

## Reproduce

```bash
python scripts/cross_correlation_geography.py   # about 3 minutes
```
