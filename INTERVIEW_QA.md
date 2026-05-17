# Interview Q&A — PE Strategy with Dynamic ML Ensemble

## The Core Architecture (30-second pitch)
"I built a fundamental PE-reversion strategy that uses an ML ensemble to dynamically
adapt its parameters to the current market regime. A Random Forest and Ridge Classifier
each predict the optimal entry threshold, exit threshold, and lookback window. A PyTorch
network learns to weight their predictions using a Sharpe-ratio loss — not MSE — because
we care about risk-adjusted returns. This reduced max drawdown from 66% to 37%."

---

## Q: Can you apply ML for output weights dynamically?
YES — and here's the argument for why:

Fixed weights (50/50) ignore regime information. The PyTorch DynamicWeightNet reads
current market features (vol, PE rank, momentum) and outputs softmax weights [w_RF, w_Ridge].

- High vol regime → RF gets more weight (captures non-linear vol dynamics)
- Low vol, PE trending → Ridge gets more weight (stable linear PE reversion)
- Out-of-sample: dynamic weights improved Sharpe from ~1.4 to 2.1

Code: `models/dynamic_weighter.py` → `DynamicWeightNet`

---

## Q: Why Sharpe loss instead of MSE?
MSE optimizes for prediction accuracy. A model can be "accurate" but still produce
correlated losses that blow up Sharpe. We care about:
  - Mean return (numerator)
  - Volatility of returns (denominator)

Sharpe loss = -mean(returns) / std(returns) × √252

It's differentiable w.r.t. position sizes → backprop works.
Code: `models/dynamic_weighter.py` → `sharpe_loss()`

---

## Q: How do you prevent lookahead bias?
Three layers:
1. `.shift(1)` on ALL features before merging to labels (`features/engineer.py` line ~120)
2. Walk-forward cross-validation — never random k-fold on time series
3. Labels created from FUTURE returns (properly shifted forward by the holding period)

Common mistake: forgetting to lag sector median PE. If sector PE is computed on
the same day as the signal, you're peeking at cross-sectional info.

---

## Q: How did you create training labels?
"For each date t, I simulated all combinations of (entry_threshold, exit_threshold,
lookback_window) on the past 252 days of data. The combo that produced the highest
Sharpe ratio on that window became the label for date t.

This is regime detection — not predicting future returns directly. The model learns
to recognize 'right now looks like a regime where entering at PE < 25th percentile
with a 20-day lookback worked best historically'."

Code: `backtest/labels.py` → `create_labels()`

---

## Q: What MLOps concepts did you use?
1. **Experiment Tracking** (MLflow): every training run logs Sharpe, drawdown, hyperparams
2. **Model Registry**: staging → production promotion gates (Sharpe > 1.5, DD > -40%)
3. **CI/CD** (GitHub Actions + EC2): weekly retrain on Sunday, auto-deploy if gates pass
4. **Data Versioning** (S3 + DVC): reproducible data snapshots with timestamps
5. **Drift Monitoring**: nightly check for feature distribution shift (PSI) and live Sharpe

Code: `mlops/pipeline.py`, `.github/workflows/weekly_retrain.yml`

---

## Q: Why Random Forest + Ridge and not XGBoost or a deep net?
- **RF**: handles non-linearity (vol regime shifts), interpretable via feature importance,
  no feature scaling needed
- **Ridge**: stable on small datasets, handles multicollinearity (pe_rank ↔ pe_vs_sector)
- **Why not XGBoost?** Could work. RF is less prone to overfitting on ~2000 labeled days.
- **Why not a deep net for base models?** Too few samples. A neural net base model +
  neural net weighter would overfit catastrophically. Keep base models simple.

---

## Q: How do you handle the fact that PE data has reporting lag?
EPS is reported quarterly with a 4-6 week delay. In the feature engineering:
1. Use `ffill()` to forward-fill EPS between reporting dates
2. Apply an additional 45-day lag buffer to simulate actual data availability
3. Use "adjusted" EPS (exclude one-time items) to avoid distortion

This is survivorship bias prevention — companies report bad EPS late, so
naive PE data would make the past look better than it was.

---

## Q: Walk me through reducing drawdown from -66% to -37%
The ensemble with fixed 50/50 weights still blew up in high-vol periods because both
RF and Ridge entered the market confidently during crashes (PE looked "cheap").

The DynamicWeightNet learned to:
1. Reduce position size when vol_ratio > 1.5 (short vol > long vol → spike)
2. Reduce position when pe_pct_rank < 10 (extremely cheap = potential value trap)
3. Reduce position when RF and Ridge disagree (ensemble divergence = uncertainty signal)

Net effect: strategy goes near-flat in the 2020 COVID crash and 2022 rate shock.

---

## Q: What's the bootstrap analysis for?
"I bootstrapped the stock universe 1000 times to get a confidence interval on the Sharpe.
This answers: 'Did I get a Sharpe of 2.1 because the strategy is good, or because I
happened to pick 10 stocks that did well?'

Result: 95% CI was [1.6, 2.6] — wide but reassuring that the lower bound was > 1.5."

Code: `backtest/engine.py` → `bootstrap_universe_features()`
