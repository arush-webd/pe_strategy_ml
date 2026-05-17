# PE Strategy with Dynamic ML Ensemble Weights

## Architecture Overview

```
market_data/ ──► feature_engineering ──► [RF model] ──┐
                                         [Ridge model] ──► dynamic_weighter (PyTorch) ──► signal ──► backtest
                                                         ↑
                                               rolling Sharpe scorer
```

## Project Structure
```
pe_strategy/
├── data/           # data fetching + storage
├── features/       # feature engineering (vol + PE + momentum)
├── models/         # RF, Ridge, PyTorch weight learner
├── backtest/       # vectorized backtester + Sharpe computation
├── mlops/          # experiment tracking, model registry, deployment
└── scripts/        # CLI entrypoints
```

## Key Concepts (Interview Answers)

### Why dynamic weights instead of fixed?
Market regimes change. In high-VIX environments, volatility features dominate → RF (non-linear) should get more weight.
In trending, low-vol PE-reversion markets → Ridge (linear) is more stable and less overfit.
A fixed 50/50 blend ignores this regime information.

### How do you prevent lookahead bias?
- All features are lagged by 1 day before use
- Lookback windows are computed on t-1 data only
- Labels are created from *future* returns (properly shifted)
- Walk-forward cross-validation: train on t, validate on t+gap

### What's the loss function for the weight learner?
Negative Sharpe ratio on validation window. Not MSE — we care about risk-adjusted returns, not prediction error.

### How did you reduce drawdown from -66% to -37%?
The ML model learned to reduce position size (or exit early) when:
- Realized vol > threshold (ATR signal)
- PE percentile rank is in extreme territory (>95th)
- Ensemble disagreement is high (RF and Ridge diverge)
