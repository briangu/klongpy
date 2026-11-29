# Stocks Examples

Market data feeds and finance models.

The [ticker plant](tickerplant/README.md) accepts batched IPC trades, maintains the live RDB, publishes to subscribers and rolls completed sessions into an HDB. Its load driver checks every archived trade.

The [resident trade analytics benchmark](analytics/README.md) sizes notional and VWAP queries from a CompuTwin cache model and measures the effect of symbol ordering.

## Simulated feed

`feed/` publishes simulated trades over IPC to a consumer that computes VWAP and a moving average. It needs only `pip install klongpy`. See [feed/README.md](feed/README.md).

```bash
cd feed
kgpy demo.kg
```

## Black-Scholes (Klong and Python)

```bash
kgpy options/black-scholes.kg
python options/black-scholes.py
```

## Yahoo Finance data and LSTM forecasting

These programs download prices over the network and need `pip install yfinance`; the LSTM programs also need `torch`.

```bash
kgpy yfinance/fetch.kg
kgpy yfinance/lstm.kg
kgpy yfinance/compact_lstm.kg
```
