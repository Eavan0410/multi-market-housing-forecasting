# Multi-Market Housing Price Forecasting

Can one Transformer forecast house prices across many countries, and how far ahead does it stay accurate? We train one shared model on 48 national markets and compare it with traditional per-market models (AR and ARIMA) at forecast horizons from 1 to 20 quarters (up to 5 years).

Short horizons are easy: prices rarely move much in one quarter. The useful question is how accurate the forecasts are 1 to 5 years ahead, which is the range that matters for development and long-term investment decisions.

## What the model forecasts

- **Data:** one real (inflation-adjusted) house price index per country, recorded every quarter. OECD AnaHPI for 47 countries, plus Taiwan's Sinyi index deflated by CPI.
- **Input:** the last 8 quarters of real price growth for a market.
- **Output:** 20 numbers at once, the total price change from today to 1, 2, ..., 20 quarters ahead. No forecast is fed back in as an input.
- **Rolling test:** we treat each past quarter from 2015Q1 as "today", use only the data that was published by then (122 days after quarter-end), make a forecast, and later compare it with the actual price. Every quarter gives a new set of forecasts, and the training set grows over time.
- **Accuracy:** the forecast price level is compared directly with the actual price level. "Average miss" is the mean absolute % difference, calculated per market and then summarized by the median across markets.

[How the experiment works, step by step](docs/how_it_works.md) · [Test plan](docs/freeze.md) · [Run record](results/test_run_info.txt)

## Main results: accuracy by forecast horizon

Average miss versus actual prices, test period, median across 48 markets:

| Forecast horizon | Shared Transformer | Per-market ARIMA | Per-market AR | Transformer beats ARIMA in |
|---|---:|---:|---:|---:|
| 1 quarter | 1.1% | 1.2% | 1.2% | — |
| 4 quarters (1 year) | 3.5% | 3.9% | 4.2% | 32 of 48 markets |
| 8 quarters (2 years) | 6.3% | 6.8% | 7.9% | 26 of 48 |
| 12 quarters (3 years) | 8.9% | 9.4% | 10.9% | 27 of 48 |
| 16 quarters (4 years) | 9.7% | 10.5% | 12.9% | 29 of 48 |
| 20 quarters (5 years) | 10.1% | 11.1% | 14.9% | 26 of 48 |

![Forecast error by horizon](results/long_hpi_122/test/horizon_charts/error_by_horizon.png)

- Error grows steadily with the horizon for every model: about 1% at one quarter, 3–4% at one year and 10–15% at five years.
- The shared Transformer has the lowest median miss at every horizon. Its lead over per-market AR widens with the horizon (10.1% vs 14.9% at 5 years).
- Against ARIMA the gap is small (about 0.5–1 percentage point), and the Transformer wins in only about half to two-thirds of the markets. We do not claim a clear advantage over ARIMA.

### Forecast vs actual at each horizon

Each chart shows the forecast made a fixed number of quarters earlier against the actual price, for three example markets. Prices are real HPI rebased to 2015Q1 = 100. The headline numbers cover all 48 markets.

![4 quarters ahead](results/long_hpi_122/test/horizon_charts/horizon_04q.png)
![8 quarters ahead](results/long_hpi_122/test/horizon_charts/horizon_08q.png)
![12 quarters ahead](results/long_hpi_122/test/horizon_charts/horizon_12q.png)
![16 quarters ahead](results/long_hpi_122/test/horizon_charts/horizon_16q.png)
![20 quarters ahead](results/long_hpi_122/test/horizon_charts/horizon_20q.png)

At one year ahead, both models follow the actual path closely but react late to turning points. At five years ahead, the forecasts mostly capture the long-run trend. Neither model predicted Germany's fall after 2022, which shows where long-horizon forecasts break down: sudden changes in direction that are not visible in the past 8 quarters.

## Statistical check

As a stricter test, we compare forecast errors (RMSE of log price growth) market by market and take the median ratio. **Below 1 favors the shared Transformer.** Brackets are 95% paired bootstrap intervals with 20-quarter blocks; an interval that includes 1 means the difference is not reliable.

| Shared Transformer vs | Test, 3–6 quarters | Test, 16–20 quarters |
|---|---:|---:|
| Per-market Transformer | 0.878 [0.746, 0.966] | 0.805 [0.681, 0.997] |
| Per-market AR | 0.931 [0.868, 1.000] | 0.901 [0.790, 0.975] |
| Per-market ARIMA | 0.978 [0.872, 1.048] | 1.015 [0.789, 1.139] |
| Pooled AR(4) | 1.013 [0.944, 1.072] | 0.917 [0.872, 1.157] |
| Pooled AR(8) | 1.002 [0.929, 1.061] | 0.871 [0.821, 1.125] |

The shared model reliably beats separate Transformers and per-market AR at long horizons. The comparisons with ARIMA and pooled AR are not conclusive, which matches the small ARIMA gap in the table above. The two tables use different metrics (absolute % miss of the price level vs RMSE of log growth), so their numbers are not directly comparable. The no-change benchmark and full details are in the [detailed results](docs/results.md).

## Other findings

- **More training markets:** validation gains did not carry into testing. On the same five evaluation markets, the fixed 41-market pool had 69% higher long-horizon RMSE than the five-market pool. Its forecasts shifted upward, helping some markets and hurting others; this does not establish the cause of the reversal.
- **Fine-tuning:** neither setup improved overall test accuracy. Portugal's validation gains did not generalize.
- **Market holdouts:** excluding a target market changed test error by about −2% to +6% relative to including it, with all intervals including 1.
- **Regional transfer:** a model trained only on European markets forecasts Asian markets nearly as well as the all-market model, but a model trained only on Asian markets is 14% worse on European markets at 4–5 years (test). For Asian markets, the Asia-only model is best at long horizons (test RMSE ratio 0.86 [0.73, 0.94]) because the larger pool overstates Asian price growth. Holding out 9 markets across all regions changed their error by −1.5% to +3%, all intervals including 1. [Details](docs/region_transfer.md)
- **Cross-correlation vs geography:** same-region markets co-move more than others (mean correlation of quarterly real HPI growth about 0.25 vs 0.10) and correlation falls with distance (p ≤ 0.035 in both 2000–2014 and 2015–2025). The effect is driven by Europe; Asian markets barely co-move with each other, and Europe co-moves with North America and Oceania as strongly as within itself. [Details](docs/cross_correlation_geography.md)
- **Exploratory validation:** both Transformer and AR rely most on the latest quarter, while Transformer sensitivity varies with market conditions. The Transformer was more sensitive to input noise. CPI and iMaPP policy features showed no clear accuracy gain; the LLM-derived Taiwan policy index has not been tested for forecasting.

## Limitations

- The test period is short. Five-year forecasts can only be checked for forecast dates up to 2020Q3, so the 20-quarter results rest on 23 forecast dates (actual prices from 2020 to 2025), and these overlap heavily.
- Most test markets rose in real terms, so a model that learns "prices tend to rise" is helped in this period.
- The headline accuracy table has no confidence intervals; the statistical check above is the stricter test.
- Historical release timing and revised HPI vintages are uncertain; 122 days is an assumption based on recent Chilean releases.
- Being more accurate than simple models does not mean the forecasts are accurate enough for housing decisions on their own.

## Run locally

Use Python 3.11 from the repository root.

```bash
conda create -n hpf python=3.11 -y
conda activate hpf
pip install -e ".[dev,dl,stats]" matplotlib
pytest -q
python scripts/build_panel.py
```

Run the frozen final-test pipeline, then draw the horizon charts from the saved forecasts:

```bash
bash scripts/run_test_122.sh
python scripts/plot_horizon_charts.py
```

[Reproduction commands](docs/reproducing.md) cover validation, secondary experiments and exploratory checks. The test runner checks completed outputs before reusing them and archives interrupted runs.

## Repository

| Path | Contents |
|---|---|
| `src/housing_forecast/` | Data preparation, models, backtest and evaluation |
| `scripts/` · `configs/` | Experiment commands and settings |
| `results/` | Saved forecasts, metrics, intervals and figures |
| `tests/` | Data, model and evaluation checks |

[Backtest framework](docs/backtest_framework.md) · [Market coverage](docs/market_list.csv) · [Release timing](docs/hpi_release_lags.md) · [Taiwan pilot](docs/taiwan_pilot.md)
