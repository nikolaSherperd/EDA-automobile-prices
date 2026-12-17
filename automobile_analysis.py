"""Reusable analysis helpers for the automobile datasets."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


import utils.transport
import utils.session
REPOSITORY_ROOT = Path(__file__).resolve().parent
DEFAULT_FUEL_EFFICIENCY = REPOSITORY_ROOT / "car_fuel_efficiency.csv"
DEFAULT_CAR_PRICES = REPOSITORY_ROOT / "Prediction" / "data.csv"


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load a CSV and raise a useful error when it cannot be found."""
    csv_path = Path(path)
    if not csv_path.is_absolute():
        csv_path = REPOSITORY_ROOT / csv_path
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")
    return pd.read_csv(csv_path)


def load_fuel_efficiency(path: str | Path = DEFAULT_FUEL_EFFICIENCY) -> pd.DataFrame:
    return load_csv(path)


def load_car_prices(path: str | Path = DEFAULT_CAR_PRICES) -> pd.DataFrame:
    return load_csv(path)


def fill_numeric_missing_values(
    frame: pd.DataFrame, strategy: str = "median"
) -> pd.DataFrame:
    """Return a copy with missing numeric values filled consistently."""
    if strategy not in {"median", "mean"}:
        raise ValueError("strategy must be 'median' or 'mean'")

    corrected = frame.copy()
    numeric_columns = corrected.select_dtypes(include="number").columns
    for column in numeric_columns:
        if not corrected[column].isna().any():
            continue
        fill_value = (
            corrected[column].median()
            if strategy == "median"
            else corrected[column].mean()
        )
        if pd.notna(fill_value):
            corrected[column] = corrected[column].fillna(fill_value)
    return corrected


def asian_fuel_efficiency_stats(frame: pd.DataFrame) -> dict[str, float]:
    asian = frame.loc[frame["origin"].eq("Asia")]
    if asian.empty:
        raise ValueError("No Asian vehicles found")
    return {
        "vehicle_count": float(len(asian)),
        "max_fuel_efficiency_mpg": float(
            asian["fuel_efficiency_mpg"].max()
        ),
    }


def least_squares_weights(
    features: Sequence[Sequence[float]], targets: Sequence[float]
) -> np.ndarray:
    """Solve X.T @ X @ w = X.T @ y without creating a pseudo-inverse shortcut."""
    x = np.asarray(features, dtype=float)
    y = np.asarray(targets, dtype=float)
    if x.ndim != 2:
        raise ValueError("features must be a two-dimensional array")
    if y.ndim != 1:
        raise ValueError("targets must be a one-dimensional array")
    if x.shape[0] != y.shape[0]:
        raise ValueError("features and targets must contain the same number of rows")
    if x.shape[1] == 0:
        raise ValueError("features must contain at least one column")
    return np.linalg.solve(x.T @ x, x.T @ y)


def price_median_summary(frame: pd.DataFrame) -> float:
    if "MSRP" not in frame.columns:
        raise KeyError("Expected an MSRP column")
    return float(frame["MSRP"].median())


def build_report(
    fuel_efficiency_path: str | Path = DEFAULT_FUEL_EFFICIENCY,
    car_prices_path: str | Path = DEFAULT_CAR_PRICES,
) -> dict[str, object]:
    fuel = load_fuel_efficiency(fuel_efficiency_path)
    prices = load_car_prices(car_prices_path)
    asian = asian_fuel_efficiency_stats(fuel)

    return {
        "fuel_efficiency_rows": len(fuel),
        "fuel_efficiency_missing": int(fuel.isna().sum().sum()),
        "horsepower_median": float(fuel["horsepower"].median()),
        "horsepower_mode": float(fuel["horsepower"].mode().iloc[0]),
        "asian_vehicle_count": int(asian["vehicle_count"]),
        "asian_max_fuel_efficiency_mpg": asian["max_fuel_efficiency_mpg"],
        "car_price_rows": len(prices),
        "car_price_missing": int(prices.isna().sum().sum()),
        "median_msrp": price_median_summary(prices),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run automobile data analysis")
    parser.add_argument(
        "--fuel-efficiency",
        default=str(DEFAULT_FUEL_EFFICIENCY),
        help="Path to the fuel-efficiency CSV",
    )
    parser.add_argument(
        "--car-prices",
        default=str(DEFAULT_CAR_PRICES),
        help="Path to the car-prices CSV",
    )
    args = parser.parse_args()

    for key, value in build_report(args.fuel_efficiency, args.car_prices).items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
