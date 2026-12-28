"""Offline smoke tests covering core math, labeling, and metrics helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CRYPTO_ROOT = REPO_ROOT / "crypto"
if str(CRYPTO_ROOT) not in sys.path:
    sys.path.insert(0, str(CRYPTO_ROOT))

from src.backtesting.metrics import compute_full_metrics  # noqa: E402
from src.features.target import HOLD, LONG, SHORT, TargetBuilder  # noqa: E402


def _synthetic_ohlcv(n_bars: int = 80) -> pd.DataFrame:
    idx = pd.date_range("2025-01-01", periods=n_bars, freq="h", tz="UTC")
    close = np.linspace(100.0, 120.0, n_bars)
    return pd.DataFrame(
        {
            "open": close - 0.5,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": np.full(n_bars, 1000.0),
        },
        index=idx,
    )


def test_target_builder_classification_invalidates_tail():
    df = _synthetic_ohlcv(60)
    horizon = 6
    target = TargetBuilder().build_classification(df, horizon=horizon, threshold=0.01)

    assert len(target) == len(df)
    assert target.iloc[-horizon:].isna().all()
    valid_vals = set(target.dropna().unique())
    assert valid_vals.issubset({float(SHORT), float(HOLD), float(LONG)})
    # Monotonically rising series should emit LONG signals before tail
    assert float(LONG) in valid_vals


def test_target_builder_regression_matches_log_return():
    df = _synthetic_ohlcv(40)
    horizon = 5
    target = TargetBuilder().build_regression(df, horizon=horizon)

    assert target.iloc[-horizon:].isna().all()
    expected_0 = np.log(df["close"].iloc[horizon] / df["close"].iloc[0])
    assert target.iloc[0] == pytest.approx(expected_0)


def test_compute_full_metrics_continuous_returns():
    df = _synthetic_ohlcv(10)
    returns = pd.Series(
        [0.0, 0.01, 0.0, -0.005, 0.0, 0.02, 0.0, 0.0, -0.01, 0.0],
        index=df.index,
    )
    initial_capital = 10_000.0
    equity = initial_capital * (1.0 + returns).cumprod()
    positions = (returns != 0).astype(int)
    trades = pd.DataFrame(
        {
            "win": [True, False],
            "pnl_pct": [2.0, -1.0],
            "duration_h": [4, 2],
        }
    )

    metrics = compute_full_metrics(
        equity=equity,
        returns=returns,
        trades=trades,
        df=df,
        positions=positions,
        initial_capital=initial_capital,
    )

    expected_total = (equity.iloc[-1] / initial_capital - 1.0) * 100.0
    assert metrics["total_return_pct"] == pytest.approx(expected_total, abs=1e-3)
    assert metrics["total_trades"] == 2
    assert metrics["win_rate_pct"] == pytest.approx(50.0)
    assert metrics["max_drawdown_pct"] <= 0.0
    assert np.isfinite(metrics["sharpe"])
