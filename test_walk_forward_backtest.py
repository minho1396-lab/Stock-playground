import numpy as np
import pandas as pd
import pytest

from walk_forward_backtest import (
    BacktestConfig,
    CandidateOutcome,
    WalkForwardFold,
    _wilder,
    apply_benchmark_filter,
    build_model_features,
    make_walk_forward_folds,
    performance_metrics,
    predict_validation_signals,
    run_out_of_sample,
    training_candidates,
)


def test_model_features_are_lagged_one_bar():
    index = pd.date_range("2020-01-01", periods=25)
    bars = pd.DataFrame({"close": np.arange(10.0, 35.0)}, index=index)
    indicators = pd.DataFrame(
        {
            "fast_ema": np.arange(20.0, 45.0),
            "slow_ema": np.arange(15.0, 40.0),
            "rsi": np.arange(25.0, 50.0),
            "adx": np.arange(30.0, 55.0),
            "atr": np.arange(1.0, 26.0),
        },
        index=index,
    )

    features = build_model_features(bars, indicators)

    assert features.iloc[0].isna().all()
    assert features.iloc[2]["ema_gap"] == (
        (indicators["fast_ema"].iloc[1] - indicators["slow_ema"].iloc[1])
        / bars["close"].iloc[1]
    )
    assert features.iloc[21]["return_20"] == bars["close"].pct_change(20).iloc[20]


def test_wilder_smoothing_starts_with_simple_average_seed():
    index = pd.RangeIndex(5)

    values = _wilder(pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=index), 3)

    assert values.iloc[:2].isna().all()
    assert values.iloc[2] == pytest.approx(2.0)
    assert values.iloc[3] == pytest.approx(8.0 / 3.0)


def test_benchmark_filter_uses_only_completed_prior_session():
    index = pd.date_range("2020-01-01", periods=201)
    bars = pd.DataFrame(index=index)
    indicators = pd.DataFrame({"adx": np.zeros(len(index))}, index=index)
    benchmark = pd.DataFrame(
        {"close": np.arange(100.0, 301.0)},
        index=index,
    )
    changed_today = benchmark.copy()
    changed_today.iloc[-1, 0] = 100000.0

    original = apply_benchmark_filter(index, indicators, benchmark)
    changed = apply_benchmark_filter(index, indicators, changed_today)

    assert original["market_pass"].iloc[-1]
    assert changed["market_pass"].iloc[-1] == original["market_pass"].iloc[-1]


def test_walk_forward_uses_rolling_70_30_windows():
    folds = make_walk_forward_folds(100)

    assert folds == [
        WalkForwardFold(0, 70, 80),
        WalkForwardFold(10, 80, 90),
        WalkForwardFold(20, 90, 100),
    ]


def test_training_only_uses_labels_resolved_before_validation():
    fold = WalkForwardFold(10, 70, 80)
    candidates = [
        CandidateOutcome(60, 69, (0.1,), 0.02),
        CandidateOutcome(68, 70, (0.2,), -0.01),
        CandidateOutcome(5, 9, (0.3,), 0.01),
    ]

    assert training_candidates(candidates, fold) == [candidates[0]]


def test_logistic_meta_filter_predicts_validation_signals():
    index = pd.date_range("2020-01-01", periods=100)
    feature_values = np.zeros(100, dtype=float)
    training_values = np.arange(-5.0, 5.0)
    feature_values[20:30] = training_values
    feature_values[70] = 100.0
    feature_values[80] = -100.0
    feature_values[90] = 100.0
    features = pd.DataFrame({"signal_strength": feature_values}, index=index)
    entry_signals = pd.Series(False, index=index)
    entry_signals.iloc[[70, 80, 90]] = True
    candidates = [
        CandidateOutcome(
            signal_index=20 + offset,
            exit_index=21 + offset,
            features=(float(value),),
            net_return=-0.01 if value >= 0.0 else 0.01,
        )
        for offset, value in enumerate(training_values)
    ]
    config = BacktestConfig(minimum_training_trades=10)

    predictions, _ = predict_validation_signals(
        candidates,
        entry_signals,
        features,
        make_walk_forward_folds(100),
        config,
    )

    assert predictions[70] > config.p_bad_threshold
    assert predictions[80] < config.p_bad_threshold


def test_p_bad_at_threshold_blocks_entry():
    index = pd.date_range("2024-01-01", periods=3)
    bars = pd.DataFrame(
        {
            "open": [10.0, 10.0, 10.0],
            "high": [11.0, 11.0, 11.0],
            "low": [9.0, 9.0, 9.0],
            "close": [10.0, 10.0, 10.0],
        },
        index=index,
    )
    indicators = pd.DataFrame({"atr": [1.0, 1.0, 1.0]}, index=index)
    sell_signals = pd.Series(False, index=index)
    config = BacktestConfig(
        slippage_ticks=0.0,
        commission_fraction=0.0,
        p_bad_threshold=0.6,
    )

    _, trades = run_out_of_sample(
        bars, indicators, sell_signals, {1: 0.6}, 1, config
    )

    assert trades == []


def test_metrics_include_initial_equity_in_drawdown():
    metrics = performance_metrics([100.0, 90.0, 95.0], [])

    assert metrics["max_drawdown"] == pytest.approx(-0.1)
    assert metrics["trades"] == 0
