# Dynamic Risk Management: GARCH Volatility Forecasting

An automated risk management pipeline that uses GARCH(1,1) modeling to dynamically adjust stop-losses and prevent "whipsaw" losses during high-volatility market regimes.

![GARCH Risk Bands](garch_risk_bands.png)

## The Problem: Static Risk Management Fails
Most trading algorithms and retail traders use **static stop-losses** (e.g., "sell if the asset drops 2%"). However, market volatility is not constant. 
* On a quiet day, a 2% drop indicates a broken trade.
* On a highly volatile day, a 2% drop is just normal market "noise." 

Using a static stop-loss during high-volatility regimes results in **"whipsawing"**—getting sold out of a profitable position right before the price reverts.

## The Solution: Dynamic GARCH Risk Bands
This project implements a **GARCH(1,1)** (Generalized Autoregressive Conditional Heteroskedasticity) model to forecast the next day's expected volatility. 

Instead of a fixed 2% stop-loss, the system calculates a **Dynamic Risk Band** (Price +/- 2 Standard Deviations of Predicted Volatility).
* **When the market is calm:** The bands tighten, protecting capital.
* **When the market experiences a shock:** The bands automatically widen, giving the trade "room to breathe" and preventing false stop-loss triggers.

## How the Math Works (Simplified)
The GARCH model predicts today's volatility based on two things:
1. **The ARCH term:** The magnitude of yesterday's unexpected price shock.
2. **The GARCH term:** Yesterday's baseline volatility level.

This allows the model to capture "volatility clustering" (the financial phenomenon where large price movements are followed by more large price movements).

## How to Run Locally
1. Clone this repository: `git clone <repo_url>`
2. Install dependencies: `pip install -r requirements.txt`
3. Run the model: `python garch_risk_model.py`
4. View the generated `garch_risk_bands.png` chart.

## Automation
This pipeline runs automatically every weekday at 5:00 PM UTC via GitHub Actions, recalibrating the volatility bands immediately after the US market close to prepare for the next trading day.

*Disclaimer: This is an educational quantitative finance project demonstrating advanced risk management techniques. It does not constitute financial advice.*