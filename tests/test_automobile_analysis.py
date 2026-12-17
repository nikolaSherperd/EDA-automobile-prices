import numpy as np
import pandas as pd
import pytest

from automobile_analysis import (
    asian_fuel_efficiency_stats,
    fill_numeric_missing_values,
    least_squares_weights,
)


def test_numeric_missing_values_use_median():
    frame = pd.DataFrame({"horsepower": [100.0, np.nan, 200.0]})

    corrected = fill_numeric_missing_values(frame)

    assert corrected["horsepower"].tolist() == [100.0, 150.0, 200.0]
    assert frame["horsepower"].isna().sum() == 1


def test_asian_fuel_efficiency_stats():
    frame = pd.DataFrame(
        {
            "origin": ["Asia", "Europe", "Asia"],
            "fuel_efficiency_mpg": [20.0, 30.0, 25.0],
        }
    )

    stats = asian_fuel_efficiency_stats(frame)

    assert stats == {"vehicle_count": 2.0, "max_fuel_efficiency_mpg": 25.0}


def test_least_squares_weights():
    weights = least_squares_weights([[1.0, 0.0], [0.0, 1.0]], [2.0, 3.0])

    np.testing.assert_allclose(weights, [2.0, 3.0])


@pytest.mark.parametrize(
    ("features", "targets"),
    [
        ([[1.0], [2.0]], [1.0]),
        ([[1.0, 2.0]], [1.0, 2.0]),
        ([[], []], [1.0, 2.0]),
    ],
)
def test_least_squares_rejects_invalid_shapes(features, targets):
    with pytest.raises(ValueError):
        least_squares_weights(features, targets)
