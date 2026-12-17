# FinDiff-Transformer

### Adaptive Diffusion Transformers for Financial Time-Series Forecasting

I got curious about how diffusion models and Transformers could be used to forecast financial markets, so here we are!

This project starts with an independent reimplementation of **Diffolio (Information Fusion, 2026)** and explores how we can extend its architecture, experiment with different financial markets, and improve probabilistic forecasting under changing market conditions.

## The Idea

Financial markets are noisy, uncertain, and constantly changing. Instead of predicting a single future return, why not generate an entire distribution of possible outcomes?

The idea is to use diffusion models and hierarchical attention to capture temporal patterns, inter-asset dependencies, and market uncertainty, and then use these predictions for portfolio optimization.

## What I'm Exploring

| Experiment | Research objective |
|---|---|
| Diffolio baseline | Independently implement the original methodology |
| Indian financial markets | Investigate cross-market generalization |
| Adaptive correlation regularization | Dynamically adjust correlation constraints |
| Multi-horizon forecasting | Forecast returns over 1, 5, and 20 trading days |
| Regime-aware attention | Adapt to changing market conditions |
| LSTM vs Transformer | Compare temporal modelling architectures |
| Diffusion vs flow matching | Compare generative modelling approaches |
| Combined architecture | Evaluate the proposed extensions together |

## Proposed Architecture

```text
Multivariate Financial Time Series
                |
       Feature Engineering
                |
        Market Regime Encoder
                |
       Temporal Feature Extraction
         (LSTM / Transformer)
                |
     Asset-Level Cross-Attention
                |
     Market-Level Self-Attention
                |
      Generative Forecasting
      (Diffusion / Flow Matching)
                |
    Multi-Horizon Return Distributions
                |
    Portfolio Optimization & Risk Analysis
```

Adaptive correlation regularization will be incorporated into the training objective to investigate whether dynamic correlation constraints improve dependency modelling.

## Technical Components

- Denoising Diffusion Probabilistic Models (DDPM)
- Denoising Diffusion Implicit Models (DDIM)
- Multi-head cross-attention and self-attention
- Hierarchical attention mechanisms
- Flow matching
- Adaptive correlation regularization
- Market regime modelling
- Multivariate probabilistic forecasting
- Mean-variance portfolio optimization

## Datasets

The project aims to experiment with two financial markets:

- **US market:** Fama–French industry portfolios.
- **Indian market:** NIFTY sectoral indices.

Historical returns, momentum, volatility, correlations, and macroeconomic indicators will be explored as conditioning features.

All experiments will use chronological data splits and causal feature engineering to avoid look-ahead bias.

## Evaluation

| Category | Metrics |
|---|---|
| Forecasting | MAE, RMSE |
| Probabilistic forecasting | CRPS, Energy Score |
| Dependency modelling | Correlation Score |
| Calibration | PICP, ACE |
| Portfolio performance | Sharpe Ratio, Sortino Ratio, annualized returns |
| Risk modelling | VaR, Expected Shortfall, maximum drawdown |
| Computational efficiency | Training time, inference time, GPU memory |

## Tech Stack

- Python
- PyTorch
- NumPy
- Pandas
- SciPy
- Scikit-learn
- Matplotlib
- Google Colab

## Reference

Cho, S.-Y., Kim, J.-Y., Ban, K., Koo, H. K., & Kim, H.-G. (2026). *Diffolio: A diffusion model for multivariate probabilistic financial time-series forecasting and portfolio construction.* Information Fusion.

[Original Research Paper](https://doi.org/10.1016/j.inffus.2026.104286)

## A Little Note

This is an ongoing independent research project. The original processed dataset has been requested from the authors, and the initial implementation will use alternative publicly available data.

The goal isn't just to reproduce a paper, but to understand why things work, question the existing design choices, experiment with new ideas, and see where they take us.

Hopefully, something interesting comes out of it!
