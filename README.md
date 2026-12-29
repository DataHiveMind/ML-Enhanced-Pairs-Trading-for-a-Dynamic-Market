# Dynamic Cointegration Pairs Trading

**Causal State-Space Filtering and Statistical-Shielded Reinforcement Learning**

This project develops a systematic approach to pairs trading that combines dynamic cointegration estimation, causal regime detection, supervised trade filtering, and constrained reinforcement learning. The objective is to isolate transient mean reversion in economically linked sector equities while controlling beta drift, regime breaks, and tail risk under realistic transaction costs.

## Table of Contents

- [Executive Summary](#executive-summary)
- [Research Hypotheses](#research-hypotheses)
- [System Architecture](#system-architecture)
- [Technology Stack](#technology-stack)
- [Backtest Results](#backtest-results)
- [Stress Tests](#stress-tests)
- [Key Findings](#key-findings)
- [Production Gaps](#production-gaps)

## Executive Summary

Classical statistical-arbitrage pipelines often fail as market relationships change. Although sector-peer equities may remain cointegrated over the long run, their short-term spreads can experience structural shifts from changes in leverage, product mix, sector dynamics, or microstructural liquidity imbalances.

This framework addresses those failures with a multi-layer pipeline:

1. **Continuous state-space alignment**

   Recursive dynamic hedge ratios, \( \beta_t \), are estimated with a one-step-ahead Kalman filter.

2. **Causal regime filtering**

   A causal Sticky Gaussian Hidden Markov Model (HMM) separates mean-reverting states from high-volatility trend or structural-break regimes.

3. **Abstention filtering**

   A walk-forward, L2-regularized supervised meta-labeler estimates

   \( P(\text{Net Profitable Reversion} \mid F_t) \) over a triple-barrier horizon. The model vetoes trades when expected return does not cover transaction friction.

4. **Constrained reinforcement learning**

   A Gymnasium-based deep reinforcement learning (DRL) agent maps continuous state features to portfolio weights:

   \[
   (z_t,\hat{\kappa}_t,b_t,\hat{p}_{meta},q_t,\tau_{held})
   \]

   A deterministic statistical shield constrains the proposed action before execution.

## Research Hypotheses

### Null Hypothesis

\[
H_0:\ SR_{\text{net}} \leq 0
\]

A DRL agent without safety constraints and a classical static z-score strategy cannot produce a statistically significant positive net Sharpe ratio after realistic execution friction.

### Alternative Hypothesis

\[
H_1:\ SR_{\text{net}} > 0
\]

A DRL agent equipped with a supervised veto pipeline and deterministic statistical risk shield can achieve a positive net Sharpe ratio while reducing extreme tail risk, including maximum drawdown and 99% conditional value at risk (CVaR).

The research objective is to reduce tail risk by more than 80% relative to the baseline while enforcing capital and exposure constraints.

## System Architecture

```text
Raw prices
    |
    +--> PCA factor neutralization
    |       |
    |       v
    |    Residual asset clusters
    |       |
    |       v
    +--> Engle-Granger cointegration + FDR control + OU half-life
            |
            +--> Kalman filter
            |       |
            |       v
            |    Dynamic beta and standardized z-score
            |
            +--> Sticky Gaussian HMM
                    |
                    v
                 Regime probability b_t
            |
            v
Walk-forward supervised meta-labeler
    |
    v
Profit probability P_meta
    |
    v
Continuous actor-critic DRL policy
    |
    v
Proposed portfolio weights
    |
    v
Deterministic statistical shield
    |- Close position if |z_t| > 3.0
    |- Close position if b_t < 0.3
    |- Close position if P_meta < 0.25
    |- Scale actions to dollar neutrality
    |- Cap gross leverage at 1.0
    |
    v
Executed portfolio orders
```

## Technology Stack

| Component | Purpose |
| --- | --- |
| PyTorch | Continuous stochastic-policy and deep-learning models |
| Gymnasium | Custom continuous-control MDP and trading simulator |
| Statsmodels | Engle-Granger cointegration tests and state-space models |
| Scikit-learn | FDR control, OPTICS clustering, PCA, and supervised learning |
| HMMlearn | Gaussian Hidden Markov Model fitting with the Baum-Welch algorithm |

## Backtest Results

The primary backtest covers 504 trading days using synthetic sector-peer assets and includes a 5-basis-point half-spread, slippage, market impact, and 150-basis-point annualized borrow cost.

| Portfolio Architecture | Annualized Net Sharpe | Max Drawdown | 99% CVaR | Turnover | Contribution |
| --- | ---: | ---: | ---: | ---: | --- |
| Baseline Static z-Score | -0.6415 | 63.12 | -11.59 | 301.45 | Severe drift and vulnerability to structural correlation changes |
| Dynamic Kalman z-Score | -0.7344 | 87.70 | -14.72 | 440.48 | Kalman overfitting caused rapid beta adjustment and fee drag |
| Kalman + Sticky HMM | -0.8902 | 80.62 | -14.23 | 230.94 | Regime gating reduced trading, but overnight breaks remained harmful |
| Unshielded DRL Policy | -0.5122 | 63.68 | -11.36 | 404.43 | Training-data optimization produced deep tail-risk events |
| Shielded DRL Policy | -0.1656 | 16.68 | -1.98 | 257.15 | Reduced maximum drawdown by 81% and tail loss by 86.5% |

These are backtest results on synthetic data and should not be interpreted as evidence of live-trading profitability.

## Stress Tests

### Cointegration-Break Injection

At step 252, a permanent random-walk drift was injected into the pair to break its cointegrating relationship.

- The unshielded DRL policy failed to adapt, producing a drawdown of 94.68 and 99% CVaR of -11.44.
- The shielded DRL policy activated the divergence cutoff at \( |z_t| > 3.0 \), limiting drawdown to 38.33 and 99% CVaR to -2.44.

### Randomized Placebo Test

Shuffling the time indices destroyed the dataset's structural cointegrating relationship.

- The shielded DRL net Sharpe collapsed to -3.26.
- Drawdown exceeded 2,041.

This placebo test is consistent with the model capturing genuine mean-reverting structure rather than a spurious historical pattern.

### Friction Sensitivity Sweep

Execution friction was increased from 1x to 3x, representing a 15-basis-point half-spread and 450 basis points of annualized borrow cost.

- Shielded DRL net Sharpe degraded from -0.165 to -0.187.
- Maximum drawdown remained stable, moving from 16.68 to 16.78.

The result suggests that the veto and risk-shield architecture filters some low-edge, high-friction trades.

## Key Findings

### Dynamic-Beta Overfitting

Dynamic estimators such as the Kalman filter can become sensitive to microstructural noise. When an asset diverges temporarily, an aggressively updating hedge ratio can:

- Chase the spread.
- Move entry boundaries outward.
- Delay execution.
- Increase transaction frequency and fee drag.

Freezing the hedge ratio at trade entry may preserve the structural mean-reverting path and reduce model-chasing behavior.

### Statistical-Shield Effectiveness

The shielded architecture restricts policy output with:

- A hard divergence cutoff at \( |z_t| > 3.0 \).
- Entry gates derived from the HMM regime state.
- An entry veto based on the supervised probability estimate.
- Strict dollar-neutral scaling.
- A maximum gross-leverage limit of 1.0.

These rules reduced tail exposure while preserving policy convergence in the tested synthetic environment.

## Production Gaps

Before deployment, the system requires additional operational and data improvements:

1. **Intraday market data**
   Re-estimate Kalman and HMM parameters using sub-second limit-order-book data and adapt the model to higher-frequency signal decay.

2. **Point-in-time constituents**
   Run OPTICS clustering on historical daily index constituents rather than today's surviving members to avoid survivorship bias.

3. **Live borrow-cost integration**
   Incorporate real-time borrow feeds into the environment and meta-labeler so that entry thresholds respond to changing short-borrow costs.
