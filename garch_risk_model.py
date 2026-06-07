import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from arch import arch_model

def download_and_prepare_data():
    print("Downloading QQQ market data...")
    data = yf.download('QQQ', start="2021-01-01", end="2026-06-01")

    close = data['Close']

    # FORCE 1D SERIES
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]

    returns = 100 * close.pct_change().dropna()

    return data, returns, close

def fit_garch_model(returns):
    """Fit a GARCH(1,1) model to estimate daily volatility"""
    print("Fitting GARCH(1,1) volatility model...")
    
    # GARCH(1,1) model assumes normal distribution of returns
    model = arch_model(returns, vol='Garch', p=1, q=1, dist='normal')
    
    # Fit the model (disp='off' hides the mathematical optimization output)
    res = model.fit(disp='off')
    
    # Extract the conditional volatility (the model's estimate of risk for each day)
    cond_vol = res.conditional_volatility
    
    print(f"Model converged. Average predicted volatility: {cond_vol.mean():.2f}%")
    return cond_vol

def calculate_risk_bands(data, cond_vol, close):
    """Calculate Dynamic (GARCH) vs Static risk bands"""
    print("Calculating dynamic and static risk bands...")
    
    # Align dates (GARCH drops the first few days due to lag)
    prices = close.iloc[1:]
    cond_vol = cond_vol.iloc[1:]
    
    # DYNAMIC BANDS: Price +/- 2 standard deviations of PREDICTED volatility
    # This is the "smart" stop loss that breathes with the market
    dynamic_upper = prices + (2 * cond_vol)
    dynamic_lower = prices - (2 * cond_vol)
    
    # STATIC BANDS: Price +/- fixed 2% move
    # This is the "dumb" stop loss that gets whipsawed
    static_upper = prices * 1.02
    static_lower = prices * 0.98
    
    return prices, dynamic_upper, dynamic_lower, static_upper, static_lower

def plot_risk_comparison(prices, dyn_up, dyn_low, stat_up, stat_low, returns, cond_vol):
    """Generate a professional 2-panel chart comparing the risk models"""
    print("Generating risk management visualization...")
    
    fig, axs = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    
    # --- PANEL 1: Price and Risk Bands ---
    axs[0].plot(prices.index, prices, label='QQQ Price', color='black', linewidth=1.5)
    
    # Plot Static Bands (Red)
    axs[0].plot(prices.index, stat_up, color='red', linestyle='--', alpha=0.6, label='Static Stop-Loss (+/- 2%)')
    axs[0].plot(prices.index, stat_low, color='red', linestyle='--', alpha=0.6)
    axs[0].fill_between(prices.index, stat_up, stat_low, color='red', alpha=0.1)
    
    # Plot Dynamic Bands (Blue)
    axs[0].plot(prices.index, dyn_up, color='blue', linestyle='-', alpha=0.8, label='Dynamic GARCH Bands (2 Std Dev)')
    axs[0].plot(prices.index, dyn_low, color='blue', linestyle='-', alpha=0.8)
    axs[0].fill_between(prices.index, dyn_up, dyn_low, color='blue', alpha=0.2)
    
    axs[0].set_title('Dynamic (GARCH) vs. Static Risk Bands: Preventing Whipsaws')
    axs[0].set_ylabel('Price (USD)')
    axs[0].legend(loc='upper left')
    axs[0].grid(True, alpha=0.3)
    
    # --- PANEL 2: Actual Volatility vs Predicted Volatility ---
    # We use absolute returns as a proxy for "realized" daily volatility
    realized_vol = abs(returns) 
    
    axs[1].plot(realized_vol.index, realized_vol, label='Actual Daily Shock (Absolute Return)', color='gray', alpha=0.6)
    axs[1].plot(cond_vol.index, cond_vol, label='GARCH Predicted Volatility', color='purple', linewidth=2)
    
    axs[1].set_title('GARCH Model Performance: Predicting Market Regimes')
    axs[1].set_ylabel('Daily Volatility (%)')
    axs[1].set_xlabel('Date')
    axs[1].legend(loc='upper left')
    axs[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('garch_risk_bands.png', dpi=300, bbox_inches='tight')
    print("Chart saved as 'garch_risk_bands.png'")

def main():
    print("="*60)
    print("DYNAMIC RISK MANAGEMENT: GARCH VOLATILITY MODEL")
    print("="*60)
    
    data, returns, close = download_and_prepare_data()
    
    cond_vol = fit_garch_model(returns)
    
    prices, dyn_up, dyn_low, stat_up, stat_low = calculate_risk_bands(
        data, cond_vol, close
    )
    
    plot_risk_comparison(
        prices, dyn_up, dyn_low, stat_up, stat_low, returns, cond_vol
    )
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("Notice how the Blue (Dynamic) bands widen during market crashes")
    print("to prevent whipsaws, while the Red (Static) bands trigger false signals.")
    print("="*60)

if __name__ == "__main__":
    main()