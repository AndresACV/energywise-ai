"""Non-learned reference forecasts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from energywise.forecasting.features import to_gwh


def seasonal_naive(frame: pd.DataFrame) -> np.ndarray:
    """y_hat_t = y_{t-12}: same month last year (predicted target of zero)."""
    return to_gwh(frame, np.zeros(len(frame)))
