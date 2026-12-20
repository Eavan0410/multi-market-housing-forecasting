# Regional transfer and cluster holdout

Two training-data experiments asked for at the planning meeting, run with the same shared Transformer, information set (122-day forecast date), folds and seeds as the main results:

- **(b) Train on one region, test on another.** Train only on European markets and forecast Asian markets; train only on Asian markets and forecast European markets.
- **(c) Hold out a few markets from each region.** Train on all markets except a fixed set taken from every region, and score only those held-out markets.

Experiment (a), all markets together, is the main result in the [README](../README.md); it is rerun here as the reference.

## Design

| Setup | Training markets | Scored on |
|---|---|---|
| All markets (reference) | every national market | Asian and European markets; held-out markets |
| Europe only | 30 European markets (all European sub-regions) | Asian markets (cross-region) and European markets (in-region) |
| Asia only | 6 Asian markets: Japan, South Korea, Taiwan, Indonesia, India, China | European markets (cross-region) and Asian markets (in-region) |
| Cluster holdout | all markets except the 9 below | the 9 held-out markets |

Held-out markets, fixed before any results were seen: **Europe** United Kingdom, Germany, Spain, Sweden, Poland (5 of 30); **Asia** Japan, Taiwan (2 of 6); **Latin America** Chile (1 of 4); **North America** Canada (1 of 2). The whiteboard ratios (e.g. 10 of 30 in Europe, 5 of 15 in South America) could not be used directly, because only 6 Asian and 4 Latin American markets have enough history for rolling forecasts (Brazil enters only in the test period, Argentina is not in the data). Latin America is therefore represented only in the holdout experiment.

Actual training-pool size per fold:

| Setup | Validation (2000–2009 origins) | Test (2015–2025 origins) |
|---|---|---|
| Europe only | 15–25 markets, 1,458–2,095 rows | 30 markets, 2,788–3,988 rows |
| Asia only | 2–4 markets, 194–304 rows | 6 markets, 422–662 rows |
| Cluster holdout | 18–29 markets, 1,566–2,328 rows | 38–39 markets, 3,165–4,718 rows |

The no-market-embedding Transformer forecasts any market from its last 8 quarters, so a market never seen in training can still be forecast. All runs (including the all-market reference, AR and no-change) were made on one machine from one panel file. The rerun reference matches the committed main run in overall accuracy (test RMSE of log growth 0.1053 vs 0.1050) but not prediction by prediction, because of different hardware and PyTorch builds. That is why every comparison below uses the rerun.

Metrics are the same as in the README: **average % miss** of the forecast price level (median across markets), and the **median RMSE ratio** to the all-market model, with 95% paired block-bootstrap intervals (20-quarter blocks). A ratio below 1 means the setup beats the all-market model.

## (b) Train on one region, test on another

### Target: Asian markets

| Training pool | Miss, 1 yr | Miss, 2 yr | Miss, 3 yr | Miss, 5 yr | RMSE ratio, 3–6 q | RMSE ratio, 16–20 q |
|---|---:|---:|---:|---:|---:|---:|
| **Test (6 markets)** | | | | | | |
| All markets | 2.9% | 5.2% | 7.3% | 12.1% | 1 | 1 |
| Europe only (cross-region) | 2.9% | 5.2% | 7.7% | 12.5% | 1.016 [0.985, 1.055] | 1.027 [0.985, 1.081] |
| Asia only (in-region) | 3.0% | 5.1% | 6.8% | 8.7% | 1.002 [0.964, 1.087] | **0.863 [0.732, 0.939]** |
| Per-market AR | 3.8% | 6.8% | 9.4% | 7.8% | 1.179 [0.855, 1.421] | 1.005 [0.668, 1.109] |
| No change | 2.6% | 4.7% | 6.4% | 8.0% | 0.898 [0.765, 1.037] | 0.860 [0.506, 0.943] |
| **Validation (4 markets)** | | | | | | |
| All markets | 4.3% | 8.4% | 12.8% | 23.0% | 1 | 1 |
| Europe only (cross-region) | 4.4% | 9.1% | 13.6% | 24.5% | 1.048 [1.000, 1.124] | 1.085 [0.949, 1.195] |
| Asia only (in-region) | 4.5% | 8.2% | 11.1% | 14.2% | 1.001 [0.866, 1.083] | 0.819 [0.758, 1.023] |

### Target: European markets

| Training pool | Miss, 1 yr | Miss, 2 yr | Miss, 3 yr | Miss, 5 yr | RMSE ratio, 3–6 q | RMSE ratio, 16–20 q |
|---|---:|---:|---:|---:|---:|---:|
| **Test (30 markets)** | | | | | | |
| All markets | 3.9% | 7.0% | 8.9% | 9.8% | 1 | 1 |
| Europe only (in-region) | 3.9% | 6.9% | 8.9% | 9.8% | 1.007 [0.984, 1.018] | 1.006 [0.963, 1.025] |
| Asia only (cross-region) | 3.7% | 6.8% | 9.1% | 11.3% | 1.015 [0.983, 1.086] | **1.140 [1.002, 1.474]** |
| Per-market AR | 4.3% | 9.1% | 12.2% | 16.0% | 1.092 [0.998, 1.265] | 1.288 [1.002, 1.589] |
| **Validation (25 markets)** | | | | | | |
| All markets | 4.9% | 10.2% | 13.7% | 22.4% | 1 | 1 |
| Europe only (in-region) | 4.9% | 10.1% | 13.9% | 25.0% | 1.018 [0.988, 1.045] | 1.021 [0.994, 1.061] |
| Asia only (cross-region) | 4.8% | 10.4% | 14.3% | 22.3% | 1.037 [1.030, 1.131] | 1.130 [0.923, 1.189] |

Full tables: `results/region_transfer_122/<phase>/transfer_summary.csv` and `transfer_ratio_ci.csv`.

![Regional transfer, test](../results/region_transfer_122/test/miss_by_horizon.png)

### What drives the Asian result

Over the test period, Asian real house prices rose about 5.6% over five years on average (mean 20-quarter log growth across Asian forecasts). The Asia-only model forecast the same average (5.6%). The all-market and Europe-only models forecast 10.4% and 10.9%, because most of their training markets rose faster. In validation the pattern is the same: actual 4.0%, Asia-only −0.7%, all-market 6.0%, Europe-only 9.9%. The long-horizon gain of the Asia-only model is mainly a better-calibrated trend, not better timing of turning points.

The gain is not uniform. At five years in the test period the Asia-only model misses less than the all-market model in India (13.9% vs 16.9%), Indonesia (8.2% vs 14.0%) and South Korea (8.9% vs 12.4%), ties in Japan (5.0%) and misses more in China (8.5% vs 7.1%) and Taiwan (18.5% vs 11.9%). With 6 markets the result rests on few series.

## (c) Hold out markets from each region

RMSE ratio of the cluster-holdout model to the all-market model on the same held-out markets:

| Held-out group | Test, 3–6 q | Test, 16–20 q | Validation, 3–6 q | Validation, 16–20 q |
|---|---:|---:|---:|---:|
| All 9 | 0.996 [0.985, 1.015] | 1.025 [0.955, 1.083] | 0.985 [0.957, 1.057] | 1.026 [0.999, 1.056] |
| 5 European | 0.994 [0.977, 1.009] | 1.014 [0.955, 1.084] | 0.989 [0.973, 1.036] | 1.021 [0.997, 1.040] |
| 4 non-European | 1.006 [0.984, 1.026] | 1.062 [0.947, 1.085] | 0.976 [0.950, 1.071] | 1.059 [0.997, 1.102] |

Per held-out market (test), the 16–20 quarter ratio ranges from 0.90 (Japan) to 1.09 (Chile); 3–6 quarter ratios are 0.95–1.01. Five-year average miss, held out vs included: UK 6.2% vs 6.5%, Germany 14.7% vs 14.0%, Spain 4.6% vs 4.4%, Sweden 10.2% vs 11.7%, Poland 5.7% vs 5.5%, Japan 4.5% vs 5.0%, Taiwan 12.5% vs 11.9%, Chile 8.9% vs 8.2%, Canada 9.8% vs 8.7%. Full table: `holdout_by_market.csv`.

## Findings and observations

1. **Europe → Asia transfers almost fully.** A model that has never seen an Asian market forecasts Asian markets nearly as well as the all-market model: 2–3% higher RMSE in the test period and 5–9% higher in validation, with every interval including or touching 1. It also beats per-market AR at short horizons.
2. **Asia → Europe does not.** Trained on only 6 Asian markets, the model is 14% worse on European markets at 4–5 years in the test period (interval [1.002, 1.474]); at 1–1.5 years the difference is small. Six markets and a few hundred training rows are not enough to learn the long-run behaviour of 30 other markets.
3. **For Asia, less data from the right region beats more data from elsewhere at long horizons.** The Asia-only model has 14–18% lower long-horizon RMSE on Asian markets than the all-market model (test interval [0.732, 0.939]; validation [0.758, 1.023]). The reason is the growth trend: the larger, mostly European pool teaches the model faster real price growth than Asia had.
4. **Europe gains nothing from non-European markets.** Europe-only and all-market models are within 1–2% on European markets in both periods.
5. **Unseen markets are forecast nearly as well as seen ones.** Removing 9 markets from training changes their median error by −1.5% to +3%, and every interval includes 1 (the validation 16–20 quarter interval only just, at 0.999). Individual markets vary more: −10% (Japan) to +9% (Chile) at long horizons in the test period. The cost is slightly larger for the non-European held-out markets at long horizons (+6%), in line with finding 3.

## Takeaways

- The shared model's short-horizon skill is mostly generic: the recent-momentum pattern it learns works in any region.
- Long-horizon accuracy depends on the training pool matching the target's long-run growth. Pooling all markets helps markets that look like the majority (Europe) and can hurt markets that do not (Asia).
- A model can be used for a market outside its training data with little loss, which supports applying it to markets with short histories.

## Conclusion

Regional composition of the training data matters little for 1-year forecasts but matters for 4–5-year forecasts. European data transfers well to Asia at short horizons, Asian data does not transfer to Europe at long horizons, and an Asia-specific model gives the best long-horizon Asian forecasts in both periods. A natural next step is a shared model that can learn a region- or market-specific trend (for example a region embedding, or fine-tuning only the output layer per region), so that it keeps the short-horizon benefit of pooling without inheriting the majority's growth rate.

## Limitations

- Only 4 (validation) and 6 (test) Asian markets are scored, and the Asia-only pool has 2–6 markets; Asian results rest on few series and the bootstrap intervals are wide.
- The Asian advantage of the Asia-only model is close to what the no-change forecast also achieves in the test period (5-year miss 8.7% vs 8.0%). It reflects a flat period for Asian real prices and may not hold in a boom.
- The holdout set is one fixed choice; a different set of held-out markets could give a different answer for individual markets.
- The same caveats as the main results apply: short test period, overlapping long-horizon forecasts, latest-vintage HPI data and an assumed 122-day release lag.

## Reproduce

```bash
export OMP_NUM_THREADS=1
C=configs/experiment_long.toml
for P in "" "--phase test --unlock-test"; do
  python scripts/run_backtest.py --config $C --models no_change ar transformer --pool national --experiment region_transfer_122 $P
  for S in europe_only asia_only cluster_holdout; do
    python scripts/run_region_transfer.py --setup $S $P
  done
done
python scripts/evaluate_region_transfer.py --phase validation
python scripts/evaluate_region_transfer.py --phase test
gzip -9 -n -f results/region_transfer_122/*/preds_*.csv   # committed form; the evaluator reads .csv or .csv.gz
```

The committed predictions are gzipped CSVs (lossless; about 29 MB instead of 154 MB). `scripts/evaluate_region_transfer.py` reads them directly, so the tables and figure can be rebuilt without retraining:

```bash
python scripts/evaluate_region_transfer.py --phase validation
python scripts/evaluate_region_transfer.py --phase test
```

Each Transformer run takes about 20 minutes on two CPU cores.
