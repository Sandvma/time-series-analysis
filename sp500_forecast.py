"""
Script to download S&P 500 price data via Yahoo Finance and evaluate modern
time‑series forecasting models using Nixtla's `neuralforecast` library.

This script is intended for local execution. It fetches historical
close prices for the S&P 500 index (ticker `^GSPC`), prepares a time
series for modelling, trains several neural models (NBEATS, TSMixer,
TiDE) implemented in Nixtla's `neuralforecast` package, and reports
commonly used error metrics: mean absolute error (MAE), mean squared
error (MSE), root mean squared error (RMSE) and symmetric mean absolute
percentage error (sMAPE).  The user can adjust the date range,
forecast horizon and list of models according to their quantitative
trading needs.

Note: This script requires the dependencies listed in ``requirements.txt``.
To install them run ``pip install -r requirements.txt`` inside a
virtual environment. A GPU is recommended for training neural models.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

try:
    import yfinance as yf
except ImportError as exc:
    raise ImportError(
        "The yfinance package is required to download data.\n"
        "Install it with `pip install yfinance`."
    ) from exc

try:
    from neuralforecast import NeuralForecast
    from neuralforecast.models import NBEATS, TSMixer, TiDE
except ImportError as exc:
    raise ImportError(
        "The neuralforecast package is required to run Nixtla models.\n"
        "Install it with `pip install neuralforecast`."
    ) from exc


@dataclass
class ModelResult:
    """Structure to hold evaluation metrics for a single model."""

    mae: float
    mse: float
    rmse: float
    smape: float

    @classmethod
    def from_arrays(cls, y_true: np.ndarray, y_pred: np.ndarray) -> "ModelResult":
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        smape = 100 * np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred)))
        return cls(mae, mse, rmse, smape)


def download_sp500(start: str = "2015-01-01", end: str | None = None, interval: str = "1d") -> pd.DataFrame:
    """Download S&P 500 close prices from Yahoo Finance.

    Parameters
    ----------
    start : str
        Start date in YYYY-MM-DD format.
    end : str or None
        End date; if None, downloads up to the present.
    interval : str
        Interval between data points (e.g. '1d' for daily, '1wk' for weekly).

    Returns
    -------
    pandas.DataFrame
        DataFrame with columns ``ds`` (datetime) and ``y`` (close price).
    """
    print(f"Downloading SP500 data from {start} to {end or 'today'} with interval {interval}…")
    data = yf.download("^GSPC", start=start, end=end, interval=interval, progress=False)
    if data.empty:
        raise RuntimeError("No data returned; check your internet connection and date range.")
    df = data[["Close"]].reset_index().rename(columns={"Date": "ds", "Close": "y"})
    # Ensure chronological order
    df = df.sort_values("ds").reset_index(drop=True)
    return df


def split_train_test(df: pd.DataFrame, test_size: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split time series into training and test sets.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame with columns ``ds`` and ``y``.
    test_size : int
        Number of observations to reserve for testing.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        Training and test DataFrames.
    """
    if test_size <= 0 or test_size >= len(df):
        raise ValueError("test_size must be positive and less than the number of observations")
    train = df.iloc[:-test_size].reset_index(drop=True)
    test = df.iloc[-test_size:].reset_index(drop=True)
    return train, test


def evaluate_models(train: pd.DataFrame, test: pd.DataFrame, models: Dict[str, object]) -> Dict[str, ModelResult]:
    """Fit models and evaluate on the test set.

    Parameters
    ----------
    train : pandas.DataFrame
        Training data with columns ``ds`` and ``y``.
    test : pandas.DataFrame
        Test data with columns ``ds`` and ``y``.
    models : dict
        Dictionary mapping model names to uninitialised neuralforecast model objects.

    Returns
    -------
    dict
        Mapping from model names to evaluation metrics (ModelResult).
    """
    # Determine forecast horizon from test length
    horizon = len(test)
    print(f"Training {len(models)} model(s) with forecast horizon = {horizon}…")
    # Instantiate models with same horizon; some models require input_size parameter
    instantiated_models = {}
    for name, model_cls in models.items():
        if name.lower() in {"nbeats", "tsmixer"}:
            # Use 7 * horizon as input size heuristically
            instantiated_models[name] = model_cls(h=horizon, input_size=7 * horizon)
        else:
            instantiated_models[name] = model_cls(h=horizon)
    # Create NeuralForecast object
    nf = NeuralForecast(models=list(instantiated_models.values()), freq="D")
    # Fit on training data
    nf.fit(train)
    # Generate forecasts for the entire dataset (train + test horizon)
    forecasts = nf.predict().reset_index()
    # Extract last ``horizon`` forecasts corresponding to test period
    results: Dict[str, ModelResult] = {}
    for name in instantiated_models.keys():
        preds = forecasts[name].iloc[-horizon:].to_numpy()
        metrics = ModelResult.from_arrays(test["y"].to_numpy(), preds)
        results[name] = metrics
        print(f"{name}: MAE={metrics.mae:.2f}, RMSE={metrics.rmse:.2f}, sMAPE={metrics.smape:.2f}%")
    return results


def main(args: argparse.Namespace) -> None:
    # Download data
    df = download_sp500(start=args.start_date, end=args.end_date, interval=args.interval)
    # Optionally resample to a different frequency
    if args.resample_freq:
        df = (
            df.set_index("ds")["y"]
            .resample(args.resample_freq)
            .last()
            .dropna()
            .reset_index()
            .rename(columns={"index": "ds"})
        )
    # Split data
    train, test = split_train_test(df, args.test_size)
    # Define models to train
    available_models: Dict[str, object] = {
        "NBEATS": NBEATS,
        "TSMixer": TSMixer,
        "TiDE": TiDE,
    }
    # Filter models if user provided list
    if args.models:
        selected = {}
        for m in args.models:
            key = m.strip()
            if key in available_models:
                selected[key] = available_models[key]
            else:
                raise ValueError(f"Unknown model '{key}'. Available models: {list(available_models.keys())}")
        available_models = selected
    # Evaluate
    evaluate_models(train, test, available_models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Forecast S&P 500 with Nixtla models")
    parser.add_argument(
        "--start-date", default="2015-01-01", help="Start date for downloading data (YYYY-MM-DD)"
    )
    parser.add_argument(
        "--end-date", default=None, help="End date for downloading data. Defaults to today."
    )
    parser.add_argument(
        "--interval", default="1d", help="Data interval for yfinance (e.g. '1d', '1wk', '1mo')"
    )
    parser.add_argument(
        "--resample-freq",
        default=None,
        help="Optional pandas frequency string to resample the downloaded data (e.g. 'M' for monthly)."
    )
    parser.add_argument(
        "--test-size",
        type=int,
        default=30,
        help="Number of observations to reserve as the test set. For daily data, 30 implies one month of testing."
    )
    parser.add_argument(
        "--models",
        nargs="*",
        help="Optional list of model names to run. If omitted, all available models are used."
    )
    args = parser.parse_args()
    main(args)
