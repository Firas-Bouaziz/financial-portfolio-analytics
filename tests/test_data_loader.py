"""Tests du module data_loader.

Aucun test n'accède à internet : yfinance est remplacé par une fausse
fonction (monkeypatch). Les tests sont ainsi rapides, reproductibles
et indépendants de Yahoo Finance.
"""

import logging

import numpy as np
import pandas as pd
import pytest

from portfolio_analytics import data_loader
from portfolio_analytics.data_loader import (
    DataLoadError,
    clean_prices,
    download_prices,
    find_stale_prices,
    load_prices,
    validate_inputs,
)

START = pd.Timestamp("2024-01-01")
END = pd.Timestamp("2024-01-10")


def make_yf_frame(data: dict[str, list[float]]) -> pd.DataFrame:
    """Construit un faux résultat au format de yf.download (colonnes à deux niveaux)."""
    n_days = len(next(iter(data.values())))
    dates = pd.date_range("2024-01-02", periods=n_days, freq="B", name="Date")
    close = pd.DataFrame(data, index=dates)
    return pd.concat({"Close": close}, axis=1)


# ---------------------------------------------------------------------------
# validate_inputs
# ---------------------------------------------------------------------------


def test_validate_inputs_normalizes_tickers():
    tickers, _, _ = validate_inputs([" aapl", "MSFT", "AAPL"], "2024-01-01", "2024-12-31")
    assert tickers == ["AAPL", "MSFT"]


def test_validate_inputs_rejects_single_string():
    with pytest.raises(ValueError):
        validate_inputs("AAPL", "2024-01-01", "2024-12-31")


def test_validate_inputs_rejects_empty_list():
    with pytest.raises(ValueError):
        validate_inputs([], "2024-01-01", "2024-12-31")


def test_validate_inputs_rejects_start_after_end():
    with pytest.raises(ValueError):
        validate_inputs(["AAPL"], "2024-12-31", "2024-01-01")


def test_validate_inputs_rejects_invalid_date():
    with pytest.raises(ValueError):
        validate_inputs(["AAPL"], "pas-une-date", "2024-12-31")


# ---------------------------------------------------------------------------
# clean_prices
# ---------------------------------------------------------------------------


def test_clean_prices_drops_incomplete_days():
    prices = pd.DataFrame(
        {"A": [1.0, 2.0, np.nan, 4.0], "B": [10.0, 20.0, 30.0, 40.0]},
        index=pd.date_range("2024-01-01", periods=4),
    )
    cleaned = clean_prices(prices, max_dropped_ratio=0.5)

    assert len(cleaned) == 3
    assert cleaned.isna().sum().sum() == 0


def test_clean_prices_raises_when_too_few_days():
    prices = pd.DataFrame({"A": [1.0, np.nan], "B": [np.nan, 2.0]})
    with pytest.raises(DataLoadError):
        clean_prices(prices)


def test_clean_prices_warns_when_many_days_dropped(caplog):
    prices = pd.DataFrame(
        {"A": [np.nan, np.nan, 3.0, 4.0], "B": [1.0, 2.0, 3.0, 4.0]},
        index=pd.date_range("2024-01-01", periods=4),
    )
    with caplog.at_level(logging.WARNING):
        clean_prices(prices, max_dropped_ratio=0.05)

    assert "historique plus court" in caplog.text


# ---------------------------------------------------------------------------
# find_stale_prices
# ---------------------------------------------------------------------------


def test_find_stale_prices_detects_repeated_price():
    dates = pd.date_range("2024-01-01", periods=3)
    prices = pd.DataFrame({"A": [10.0, 10.0, 11.0], "B": [1.0, 2.0, 3.0]}, index=dates)

    stale = find_stale_prices(prices)

    assert stale == {"A": [dates[1]]}


def test_find_stale_prices_returns_empty_when_no_issue():
    prices = pd.DataFrame({"A": [1.0, 2.0, 3.0]}, index=pd.date_range("2024-01-01", periods=3))
    assert find_stale_prices(prices) == {}


# ---------------------------------------------------------------------------
# download_prices (yfinance remplacé par une fausse fonction)
# ---------------------------------------------------------------------------


def test_download_prices_ignores_failed_tickers(monkeypatch):
    fake = make_yf_frame({"AAPL": [1.0, 2.0, 3.0], "FAKE": [np.nan, np.nan, np.nan]})
    monkeypatch.setattr(data_loader.yf, "download", lambda *args, **kwargs: fake)

    prices = download_prices(["AAPL", "FAKE"], START, END)

    assert list(prices.columns) == ["AAPL"]


def test_download_prices_raises_when_all_tickers_fail(monkeypatch):
    fake = make_yf_frame({"FAKE": [np.nan, np.nan, np.nan]})
    monkeypatch.setattr(data_loader.yf, "download", lambda *args, **kwargs: fake)

    with pytest.raises(DataLoadError):
        download_prices(["FAKE"], START, END)


def test_download_prices_raises_on_empty_result(monkeypatch):
    monkeypatch.setattr(data_loader.yf, "download", lambda *args, **kwargs: pd.DataFrame())

    with pytest.raises(DataLoadError):
        download_prices(["AAPL"], START, END)


def test_download_prices_raises_on_network_error(monkeypatch):
    def failing_download(*args, **kwargs):
        raise ConnectionError("réseau indisponible")

    monkeypatch.setattr(data_loader.yf, "download", failing_download)

    with pytest.raises(DataLoadError):
        download_prices(["AAPL"], START, END)


# ---------------------------------------------------------------------------
# load_prices (cache)
# ---------------------------------------------------------------------------


def test_load_prices_uses_cache_on_second_call(monkeypatch, tmp_path):
    fake = make_yf_frame({"AAPL": [1.0, 2.0, 3.0]})
    calls = {"count": 0}

    def fake_download(*args, **kwargs):
        calls["count"] += 1
        return fake

    monkeypatch.setattr(data_loader.yf, "download", fake_download)

    first = load_prices(["AAPL"], "2024-01-01", "2024-01-10", cache_dir=tmp_path)
    second = load_prices(["AAPL"], "2024-01-01", "2024-01-10", cache_dir=tmp_path)

    assert calls["count"] == 1  # un seul téléchargement : le 2e appel a lu le cache
    pd.testing.assert_frame_equal(first, second, check_freq=False)  

def test_validate_inputs_rejects_blank_ticker():
    with pytest.raises(ValueError):
        validate_inputs(["AAPL", "   "], "2024-01-01", "2024-12-31")


def test_download_prices_handles_flat_columns(monkeypatch):
    # Cas où yfinance renvoie des colonnes à un seul niveau (un seul ticker)
    dates = pd.date_range("2024-01-02", periods=3, freq="B")
    fake = pd.DataFrame({"Close": [1.0, 2.0, 3.0]}, index=dates)
    monkeypatch.setattr(data_loader.yf, "download", lambda *args, **kwargs: fake)

    prices = download_prices(["AAPL"], START, END)

    assert list(prices.columns) == ["AAPL"]    