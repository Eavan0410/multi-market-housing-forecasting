# How the experiment works

Every quarter, we take the latest published house prices, give the last 8 quarters to one shared model, and get 20 forecasts. Later, when the real prices are published, we check each forecast against them.

```
Input data ──► Assumptions ──► Model ──► 20 forecasts ──► Compare with actual prices
    ▲                                                              │
    └──────────── next quarter: new data, new forecast date ◄──────┘
```

## 1. Input data and assumptions

The raw data is one real (inflation-adjusted) house price index per country, recorded every quarter: OECD national real house price indices, plus Taiwan's Sinyi index after removing inflation with CPI.

1. **Only house prices go in.** The model sees the last 8 quarters of real price growth. No other variables are used in the final test.
2. **Real prices, not nominal.** Inflation is removed first.
3. **The base year does not matter.** We forecast the percentage change from the latest value, so rescaling the index (for example 2000 = 100) gives the same results.
4. **A forecast is made 122 days after each quarter ends.** We assume the latest quarter's index has been published by then, based on recent Chilean release delays (the slowest market in our data).
5. **No future information.** At each forecast date, the model only uses data that was already public.
6. **Small gaps are filled.** A missing input value of 1 or 2 quarters is carried forward; windows with longer gaps are dropped.

## 2. Why we make a new forecast every quarter

We pretend each past quarter is "today", give the model only what was known on that day, and ask for the next 1 to 20 quarters (up to 5 years). One starting date would give only one result per horizon; repeating this every quarter gives many results across booms and slowdowns.

- Validation dates: 2000Q1 to 2009Q4, used to choose settings.
- Test dates: 2015Q1 to 2025Q2, used once. There are 42 forecast dates at 1 quarter ahead but only 23 at 20 quarters ahead (up to 2020Q3), because a 20-quarter forecast needs 5 more years of actual data to check.

## 3. Training

One training example is a pair: the 8 quarters of price growth up to quarter t, and the 20 actual price changes that followed (t to t+1, ..., t to t+20).

- Examples from every market train one shared Transformer.
- Before each block of 4 forecast dates, the model is retrained on everything available up to then.
- A 20-quarter answer is only used in training once its actual value had been published.
- Data scaling and the number of training rounds are chosen from training data only; results are averaged over 5 random seeds.

## 4. Comparing forecasts with actual prices

The output is never compared with the input. Each forecast is compared with the actual price once it is published.

1. For each market, forecast date and horizon, the miss is the % difference between the forecast and actual price level.
2. Misses are averaged per market and horizon (a market needs at least 8 forecast dates).
3. The same is done for AR and ARIMA on exactly the same dates and markets.
4. The headline number is the median across markets. A stricter test (RMSE ratios with bootstrap intervals) is in the README.
