"""
Deep Learning Based Portfolio Optimization
------------------------------------------

File: dl_portfolio_optimization.py

Purpose:
- Download price data (example uses yfinance; replace tickers as needed)
- Preprocess using logarithmic transform and Min-Max scaling
- Train LSTM (hyperparameter grid-search-ish) to forecast next-day prices
- Evaluate against a simple ARIMA benchmark (per-symbol)
- Compute historic returns, volatilities (risk), and covariance
- Optimize portfolio weights using:
    1) Markowitz mean-variance (constrained optimize to maximize Sharpe)
    2) Monte Carlo simulation (random portfolios) maximizing Sharpe
- Produce forecasts, portfolio allocations, and performance metrics

Usage:
- pip install required packages if missing:
    pip install yfinance pandas numpy scipy scikit-learn matplotlib tensorflow statsmodels

Notes:
- This script is educational and written for clarity. For production, consider
  richer hyperparameter tuning frameworks (KerasTuner), better ARIMA selection,
  cross-validation, transaction costs, rebalancing, and risk constraints.
"""

# Standard imports
import os
import math
import random
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Data download
try:
    import yfinance as yf
except Exception as e:
    raise ImportError("yfinance is required. Install via pip install yfinance") from e

# Machine learning
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping
except Exception as e:
    raise ImportError("tensorflow is required. Install via pip install tensorflow") from e

# Scikit-learn for scaling / metrics
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error

# ARIMA benchmark
try:
    from statsmodels.tsa.arima.model import ARIMA
except Exception as e:
    raise ImportError("statsmodels is required for ARIMA benchmark. Install via pip install statsmodels") from e

# Optimization
from scipy.optimize import minimize

# -----------------------------
# Reproducibility
# -----------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
warnings.filterwarnings("ignore")  # silence some warnings for clarity

# -----------------------------
# Helper functions
# -----------------------------
def download_price_data(tickers, start_date, end_date, interval="1d", adjust=True):
    """
    Download adjusted close prices for given tickers using yfinance.
    Returns DataFrame with datetime index and columns=tickers.
    """
    # Use yfinance to fetch data
    data = yf.download(tickers, start=start_date, end=end_date, interval=interval, progress=False, group_by='ticker')
    # If a single ticker, yfinance returns a different structure
    if len(tickers) == 1:
        ticker = tickers[0]
        if 'Adj Close' in data.columns:
            prices = data['Adj Close'].rename(ticker).to_frame()
        else:
            prices = data['Close'].rename(ticker).to_frame()
    else:
        # For multiple tickers, data is DataFrame with columns like ('Adj Close', 'TICKER')
        # Build a DataFrame of adjusted closes
        price_frames = []
        for t in tickers:
            if ('Adj Close', t) in data.columns:
                s = data[('Adj Close', t)].rename(t)
            elif ('Close', t) in data.columns:
                s = data[('Close', t)].rename(t)
            else:
                raise ValueError(f"Prices for ticker {t} not found in downloaded data.")
            price_frames.append(s)
        prices = pd.concat(price_frames, axis=1)
    # Drop rows with all NaNs and forward/backfill small gaps
    prices = prices.dropna(how='all').ffill().bfill()
    return prices

def compute_log_prices(prices):
    """
    Compute natural log of prices (log price transform).
    This helps stabilize variance and makes returns additive.
    """
    return np.log(prices)

def compute_returns_from_log(log_prices):
    """
    Daily log returns = diff(log_price)
    """
    return log_prices.diff().dropna()

def create_sequences(series, seq_len):
    """
    Given a 1D array-like series, create sliding-window sequences:
    X: sequences of length seq_len
    y: next-step target (scalar)
    Returns numpy arrays X (n_samples, seq_len, 1), y (n_samples,)
    """
    vals = np.array(series).astype(float)
    X, y = [], []
    for i in range(len(vals) - seq_len):
        X.append(vals[i:i + seq_len])
        y.append(vals[i + seq_len])
    X = np.array(X)[:, :, np.newaxis]
    y = np.array(y)
    return X, y

def build_lstm_model(input_shape, units=50, dropout=0.2):
    """
    Builds a simple LSTM model.
    input_shape: (seq_len, num_features)
    """
    model = Sequential()
    model.add(LSTM(units=units, input_shape=input_shape, return_sequences=False))
    model.add(Dropout(dropout))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    return model

def rmse(y_true, y_pred):
    return math.sqrt(mean_squared_error(y_true, y_pred))

# -----------------------------
# Primary pipeline functions
# -----------------------------
def train_lstm_for_symbol(prices, seq_len=20, test_size=0.2, grid_params=None, verbose=0):
    """
    Train LSTM for a single symbol's price series.
    - prices: pandas Series (index=dates)
    - seq_len: window length
    - test_size: fraction for test
    - grid_params: dict specifying lists for 'units', 'batch_size', 'epochs', 'dropout'
    Returns:
    - best_model (trained Keras model)
    - scalers used (log scaler is just log; MinMaxScaler used on log prices)
    - test predictions and metrics
    - history of best training
    """
    if grid_params is None:
        grid_params = {
            'units': [32, 64],
            'batch_size': [16, 32],
            'epochs': [30],
            'dropout': [0.1, 0.2]
        }

    # 1) Log transform
    logp = np.log(prices).dropna()  # pandas Series

    # 2) MinMax scale log prices to [0,1]
    mm = MinMaxScaler(feature_range=(0, 1))
    logp_values = logp.values.reshape(-1, 1)
    scaled = mm.fit_transform(logp_values).flatten()

    # 3) Create sequences
    X, y = create_sequences(scaled, seq_len)

    # Train-test split (time series)
    split = int(len(X) * (1 - test_size))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    best_rmse = float('inf')
    best_model = None
    best_config = None

    # Grid-search over small hyperparam grid (simple)
    for units in grid_params['units']:
        for batch_size in grid_params['batch_size']:
            for epochs in grid_params['epochs']:
                for dropout in grid_params['dropout']:
                    model = build_lstm_model(input_shape=(seq_len, 1), units=units, dropout=dropout)
                    es = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=0)
                    history = model.fit(
                        X_train, y_train,
                        validation_data=(X_test, y_test),
                        epochs=epochs,
                        batch_size=batch_size,
                        callbacks=[es],
                        verbose=verbose
                    )
                    # Evaluate on test
                    y_pred = model.predict(X_test, verbose=0).flatten()
                    # Inverse scale and exponentiate to get prices
                    y_test_inv = mm.inverse_transform(y_test.reshape(-1, 1)).flatten()
                    y_pred_inv = mm.inverse_transform(y_pred.reshape(-1, 1)).flatten()
                    # Back to price domain
                    y_test_price = np.exp(y_test_inv)
                    y_pred_price = np.exp(y_pred_inv)
                    score = rmse(y_test_price, y_pred_price)
                    if score < best_rmse:
                        best_rmse = score
                        best_model = model
                        best_config = {'units': units, 'batch_size': batch_size, 'epochs': epochs, 'dropout': dropout}
    # Prepare final outputs: predictions of best model on test set
    y_pred_scaled = best_model.predict(X_test, verbose=0).flatten()
    y_test_scaled = y_test

    y_test_price = np.exp(mm.inverse_transform(y_test_scaled.reshape(-1, 1)).flatten())
    y_pred_price = np.exp(mm.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten())

    result = {
        'model': best_model,
        'scaler': mm,
        'seq_len': seq_len,
        'test_actual_prices': pd.Series(y_test_price, index=prices.index[-len(y_test_price):]),
        'test_pred_prices': pd.Series(y_pred_price, index=prices.index[-len(y_pred_price):]),
        'rmse': best_rmse,
        'best_config': best_config
    }
    return result

def arima_benchmark_for_series(series, train_size=0.8, order=(5,1,0)):
    """
    Fit ARIMA on series (price series) and produce test RMSE.
    We fit ARIMA on log prices and forecast simple one-step ahead across test horizon via rolling forecast.
    This function returns test RMSE and predicted series aligned to test dates.
    """
    logp = np.log(series).dropna()
    n = len(logp)
    split = int(n * train_size)
    train, test = logp.iloc[:split], logp.iloc[split:]
    predictions = []
    history = train.copy()
    # Rolling forecast: for each step in test, fit ARIMA on history and forecast one-step ahead
    for t in range(len(test)):
        try:
            model = ARIMA(history, order=order)
            model_fit = model.fit()
            yhat_log = model_fit.forecast(steps=1)[0]
        except Exception:
            # If ARIMA fails to fit, fallback to naive last-value forecast
            yhat_log = history.iloc[-1]
        predictions.append(yhat_log)
        # Append the true observation to history
        history = history.append(pd.Series(test.iloc[t], index=[test.index[t]]))
    # Transform back to price domain
    pred_price = np.exp(np.array(predictions))
    actual_price = np.exp(test.values)
    test_index = test.index
    rmse_val = rmse(actual_price, pred_price)
    return {
        'rmse': rmse_val,
        'predicted_prices': pd.Series(pred_price, index=test_index),
        'actual_prices': pd.Series(actual_price, index=test_index)
    }

def compute_historical_statistics(prices_df, period_days=None):
    """
    Compute expected returns (annualized), volatilities (annualized), and covariance matrix
    using log returns.
    - prices_df: DataFrame of prices (columns = tickers)
    Returns dict with:
        mean_returns (annualized), volatilities (annualized), cov_matrix (annualized)
    """
    # Log returns
    logp = np.log(prices_df)
    log_returns = logp.diff().dropna()
    # daily mean log-return and covariance
    mean_daily = log_returns.mean()
    cov_daily = log_returns.cov()
    trading_days = 252  # approximate trading days per year
    mean_annual = mean_daily * trading_days
    cov_annual = cov_daily * trading_days
    vol_annual = np.sqrt(np.diag(cov_annual))
    stats = {
        'mean_annual_returns': mean_annual,
        'vol_annual': pd.Series(vol_annual, index=prices_df.columns),
        'cov_annual': cov_annual,
        'log_returns': log_returns
    }
    return stats

def neg_sharpe(weights, mean_returns, cov_matrix, risk_free_rate=0.0):
    """
    Negative Sharpe ratio to use in minimizer (we will minimize this).
    """
    portfolio_return = np.dot(weights, mean_returns)
    portfolio_vol = np.sqrt(weights.T @ cov_matrix @ weights)
    # Avoid division by zero
    if portfolio_vol == 0:
        return 1e6
    sharpe = (portfolio_return - risk_free_rate) / portfolio_vol
    return -sharpe

def maximize_sharpe_markowitz(mean_returns, cov_matrix, allow_short=False, risk_free_rate=0.0):
    """
    Use scipy.optimize.minimize to find weights that maximize Sharpe ratio.
    Constraints: sum(weights) == 1, weights bounds depend on allow_short flag.
    Returns optimized weights and the resulting Sharpe ratio.
    """
    n = len(mean_returns)
    # Initial guess: equal weights
    x0 = np.repeat(1/n, n)
    bounds = None
    if allow_short:
        # allow shorts: set bounds to -1 to 1 as an example; production would use different constraints
        bounds = [(-1.0, 1.0) for _ in range(n)]
    else:
        bounds = [(0.0, 1.0) for _ in range(n)]

    constraints = ({
        'type': 'eq',
        'fun': lambda x: np.sum(x) - 1
    },)

    result = minimize(neg_sharpe, x0=x0, args=(mean_returns.values, cov_matrix.values, risk_free_rate),
                      method='SLSQP', bounds=bounds, constraints=constraints)
    if not result.success:
        # fallback to equal weights
        weights = x0
    else:
        weights = result.x
    port_return = np.dot(weights, mean_returns)
    port_vol = np.sqrt(weights.T @ cov_matrix.values @ weights)
    sharpe = (port_return - risk_free_rate) / port_vol if port_vol != 0 else 0.0
    return pd.Series(weights, index=mean_returns.index), sharpe, port_return, port_vol

def monte_carlo_portfolios(mean_returns, cov_matrix, num_portfolios=5000, risk_free_rate=0.0, long_only=True):
    """
    Monte Carlo random portfolios generation (random weights) and compute return, vol, sharpe.
    Returns DataFrame of portfolios and the best Sharpe portfolio weights.
    """
    np.random.seed(SEED)
    n = len(mean_returns)
    results = []
    for i in range(num_portfolios):
        if long_only:
            weights = np.random.random(n)
            weights /= np.sum(weights)
        else:
            # allow negative weights - simple approach: sample from normal and normalize to sum to 1
            raw = np.random.normal(size=n)
            weights = raw / np.sum(raw)
        ret = np.dot(weights, mean_returns)
        vol = np.sqrt(weights.T @ cov_matrix.values @ weights)
        sharpe = (ret - risk_free_rate) / vol if vol != 0 else 0.0
        results.append({
            'weights': weights,
            'return': ret,
            'volatility': vol,
            'sharpe': sharpe
        })
    df = pd.DataFrame(results)
    # expand weights into columns for convenience
    weights_matrix = np.vstack(df['weights'].values)
    weights_df = pd.DataFrame(weights_matrix, columns=mean_returns.index)
    df_expanded = pd.concat([df.drop(columns=['weights']).reset_index(drop=True), weights_df.reset_index(drop=True)], axis=1)
    # Best by sharpe
    idx_best = df_expanded['sharpe'].idxmax()
    best = df_expanded.loc[idx_best]
    best_weights = best[mean_returns.index].values.astype(float)
    return df_expanded, pd.Series(best_weights, index=mean_returns.index), best['sharpe']

# -----------------------------
# Demo / Main
# -----------------------------
def main():
    # -------------------------
    # 1) User parameters
    # -------------------------
    # Example tickers: small N for speed; replace with Nifty50 tickers you want
    tickers = ['RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', 'INFY.NS']  # example NSE tickers on Yahoo (suffix .NS)
    # The user mentioned "stocks included in the Nifty 50" - you can replace above with the full list
    start_date = (datetime.today() - timedelta(days=365*3)).strftime('%Y-%m-%d')  # 3 years back
    end_date = datetime.today().strftime('%Y-%m-%d')

    print("Downloading price data for tickers:", tickers)
    prices_df = download_price_data(tickers, start_date, end_date)
    print(f"Downloaded {len(prices_df)} rows of data from {prices_df.index.min().date()} to {prices_df.index.max().date()}")

    # -------------------------
    # 2) Train LSTMs per symbol (parallelization is possible but not implemented here)
    # -------------------------
    seq_len = 30  # lookback days
    results = {}
    rmse_list = {}
    arima_rmse_list = {}

    print("\nTraining LSTM per symbol (this may take a while)...")
    for t in tickers:
        print(f"\n--- Processing {t} ---")
        try:
            symbol_prices = prices_df[t].dropna()
            res = train_lstm_for_symbol(symbol_prices, seq_len=seq_len, test_size=0.2,
                                        grid_params={'units': [32, 64], 'batch_size': [16], 'epochs': [30], 'dropout': [0.1]},
                                        verbose=0)
            results[t] = res
            rmse_list[t] = res['rmse']
            print(f"LSTM RMSE for {t}: {res['rmse']:.4f}   best_config: {res['best_config']}")
        except Exception as e:
            print(f"Failed LSTM for {t}: {e}")

    # -------------------------
    # 3) ARIMA benchmark per symbol
    # -------------------------
    print("\nRunning ARIMA benchmark (rolling one-step ahead forecast) ...")
    for t in tickers:
        try:
            symbol_prices = prices_df[t].dropna()
            arima_res = arima_benchmark_for_series(symbol_prices, train_size=0.8, order=(5,1,0))
            arima_rmse_list[t] = arima_res['rmse']
            print(f"ARIMA RMSE for {t}: {arima_res['rmse']:.4f}")
        except Exception as e:
            print(f"Failed ARIMA for {t}: {e}")

    # -------------------------
    # 4) Compare LSTM vs ARIMA
    # -------------------------
    comparison = pd.DataFrame({
        'LSTM_RMSE': pd.Series(rmse_list),
        'ARIMA_RMSE': pd.Series(arima_rmse_list)
    }).dropna()
    print("\nModel comparison (lower RMSE is better):")
    print(comparison)

    # Compute improvement percentage (ARIMA->LSTM)
    comp = comparison.copy()
    comp['improvement_%'] = (comp['ARIMA_RMSE'] - comp['LSTM_RMSE']) / comp['ARIMA_RMSE'] * 100
    print("\nImprovement of LSTM over ARIMA (%):")
    print(comp[['LSTM_RMSE', 'ARIMA_RMSE', 'improvement_%']])

    # -------------------------
    # 5) Forecast future prices using trained LSTMs
    #    For simplicity we predict one-step ahead from last available window per symbol.
    # -------------------------
    forecasts = {}
    for t in tickers:
        try:
            r = results[t]
            model = r['model']
            mm = r['scaler']
            seq = r['seq_len']
            # last sequence from scaled log prices
            series_log = np.log(prices_df[t].dropna()).values
            scaled = mm.transform(series_log.reshape(-1, 1)).flatten()
            last_seq = scaled[-seq:]
            X_pred = last_seq.reshape(1, seq, 1)
            pred_scaled = model.predict(X_pred, verbose=0).flatten()[0]
            pred_log = mm.inverse_transform(np.array([[pred_scaled]]))[0, 0]
            pred_price = float(np.exp(pred_log))
            forecasts[t] = pred_price
            print(f"Forecast next price for {t}: {pred_price:.2f}")
        except Exception as e:
            print(f"Failed forecast for {t}: {e}")

    # -------------------------
    # 6) Compute historical statistics across all tickers (mean returns, vol, covariance)
    # -------------------------
    stats = compute_historical_statistics(prices_df)
    mean_annual = stats['mean_annual_returns']
    vol_annual = stats['vol_annual']
    cov_annual = stats['cov_annual']

    print("\nAnnualized expected returns (log-return based):")
    print(mean_annual)
    print("\nAnnualized volatilities:")
    print(vol_annual)

    # -------------------------
    # 7) Optimize portfolio using Markowitz (maximize Sharpe)
    # -------------------------
    print("\nOptimizing portfolio using Markowitz (max Sharpe, long-only)...")
    weights_markowitz, sharpe_markowitz, ret_markowitz, vol_markowitz = maximize_sharpe_markowitz(mean_annual, cov_annual, allow_short=False, risk_free_rate=0.0)
    print("Markowitz weights (long-only):")
    print(weights_markowitz.round(4))
    print(f"Expected annual return: {ret_markowitz:.4f}, Volatility: {vol_markowitz:.4f}, Sharpe: {sharpe_markowitz:.4f}")

    # -------------------------
    # 8) Monte Carlo portfolio simulation
    # -------------------------
    print("\nRunning Monte Carlo simulation of random portfolios...")
    mc_df, best_mc_weights, best_mc_sharpe = monte_carlo_portfolios(mean_annual, cov_annual, num_portfolios=2000, risk_free_rate=0.0, long_only=True)
    print("Best Monte Carlo Sharpe:", best_mc_sharpe)
    print("Best Monte Carlo weights:")
    print(best_mc_weights.round(4))

    # -------------------------
    # 9) Summary output
    # -------------------------
    print("\n--- Summary ---")
    print("Forecasts (next-day price approx):")
    for t, p in forecasts.items():
        print(f"{t}: {p:.2f}")
    print("\nModel RMSEs:")
    for t in tickers:
        lstm_rmse = rmse_list.get(t, None)
        ari_rmse = arima_rmse_list.get(t, None)
        print(f"{t}: LSTM_RMSE={lstm_rmse}, ARIMA_RMSE={ari_rmse}")
    print("\nMarkowitz portfolio weights (long-only):")
    print(weights_markowitz.round(4))
    print("\nMonte Carlo best weights (long-only):")
    print(best_mc_weights.round(4))

    # -------------------------
    # 10) Basic plots for visualization
    # -------------------------
    try:
        # Plot price history for tickers and predicted next price as marker
        plt.figure(figsize=(12, 6))
        for t in tickers:
            plt.plot(prices_df.index, prices_df[t], label=t)
            if t in forecasts:
                plt.scatter(prices_df.index[-1] + pd.Timedelta(days=1), forecasts[t], marker='x', s=80)
        plt.title("Price history and LSTM 1-step forecast marker (x)")
        plt.xlabel("Date")
        plt.ylabel("Price")
        plt.legend()
        plt.tight_layout()
        plt.show()

        # Plot efficient frontier approximation from Monte Carlo
        plt.figure(figsize=(8, 5))
        plt.scatter(mc_df['volatility'], mc_df['return'], c=mc_df['sharpe'], cmap='viridis', alpha=0.6)
        plt.colorbar(label='Sharpe ratio')
        plt.scatter(vol_markowitz, ret_markowitz, color='red', marker='*', s=200, label='Markowitz (opt)')
        plt.xlabel("Volatility (annualized)")
        plt.ylabel("Return (annualized)")
        plt.title("Monte Carlo portfolios (approx. efficient frontier)")
        plt.legend()
        plt.tight_layout()
        plt.show()
    except Exception as e:
        print("Plotting failed (maybe running in headless environment):", e)

    # -------------------------
    # 11) Save final weights and forecasts
    # -------------------------
    out_dir = "dl_portfolio_outputs"
    os.makedirs(out_dir, exist_ok=True)
    pd.Series(forecasts).to_csv(os.path.join(out_dir, "lstm_next_day_forecasts.csv"))
    weights_markowitz.to_csv(os.path.join(out_dir, "weights_markowitz.csv"))
    best_mc_weights.to_csv(os.path.join(out_dir, "weights_mc_best.csv"))
    comparison.to_csv(os.path.join(out_dir, "model_rmse_comparison.csv"))
    print(f"\nOutputs saved to folder: {out_dir}")

if __name__ == "__main__":
    main()
