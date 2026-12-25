"""Tests for verified Qlib Alpha30 + López de Prado AFML Purged-CV ML Engine."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from ai_decider import evaluate_quant_ai_structured
from quant_ml_engine import (
    FEATURE_NAMES,
    QuantMLConfig,
    compute_kelly_vol_sizing,
    evaluate_connors_rsi2,
    evaluate_minervini_sepa,
    extract_qlib_alpha_features,
    generate_triple_barrier_labels,
    load_saved_ml_report,
    predict_symbol_ml,
    purged_walk_forward_panel_splits,
    train_panel_quant_ml_model,
)


def _make_synthetic_ohlcv(seed: int = 7, n: int = 280, drift: float = 0.0012, vol: float = 0.018) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    rets = rng.normal(drift, vol, size=n)
    # Inject weak mean-reverting + momentum signal so ML model sees real learnable structure
    for i in range(5, n):
        if rets[i - 1] < -0.015 and rets[i - 2] < 0:
            rets[i] += 0.006
    close = 100.0 * np.exp(np.cumsum(rets))
    open_p = np.roll(close, 1) * (1.0 + rng.normal(0.0, 0.003, size=n))
    open_p[0] = close[0]
    spread = np.abs(rng.normal(0.01, 0.004, size=n))
    high = np.maximum(open_p, close) * (1.0 + spread)
    low = np.minimum(open_p, close) * (1.0 - spread)
    volume = rng.integers(500_000, 3_000_000, size=n).astype(float)
    return pd.DataFrame(
        {"open": open_p, "high": high, "low": low, "close": close, "volume": volume},
        index=dates,
    )


def test_qlib_alpha_features_are_causal_and_scale_invariant():
    df = _make_synthetic_ohlcv(seed=11, n=120)
    feats1 = extract_qlib_alpha_features(df)
    assert list(feats1.columns) == list(FEATURE_NAMES)
    assert len(FEATURE_NAMES) == 30
    assert not np.isinf(feats1.to_numpy(dtype=float)).any()

    # Causal check: drastically altering future bar 105 must NOT change features at bar 100
    df_perturbed = df.copy()
    df_perturbed.iloc[105:, df_perturbed.columns.get_loc("close")] *= 3.0
    df_perturbed.iloc[105:, df_perturbed.columns.get_loc("high")] *= 3.0
    feats2 = extract_qlib_alpha_features(df_perturbed)
    pd.testing.assert_series_equal(feats1.iloc[100], feats2.iloc[100], check_exact=False, rtol=1e-9)

    # Scale invariance: multiplying all prices by 1000x produces identical feature ratios
    df_scaled = df.copy()
    for col in ("open", "high", "low", "close"):
        df_scaled[col] = df_scaled[col] * 1000.0
    feats_scaled = extract_qlib_alpha_features(df_scaled)
    # Exclude corr_cv which is invariant to linear scaling anyway
    np.testing.assert_allclose(
        feats1.iloc[90].to_numpy(dtype=float),
        feats_scaled.iloc[90].to_numpy(dtype=float),
        rtol=1e-4,
        atol=1e-4,
        equal_nan=True,
    )


def test_triple_barrier_labels_respect_order_and_exit_dates():
    df = _make_synthetic_ohlcv(seed=21, n=140)
    labels = generate_triple_barrier_labels(df, pt_atr_mult=2.0, sl_atr_mult=1.2, max_holding_bars=5)
    assert not labels.empty
    assert set(labels["barrier"].unique()).issubset({"TP", "SL", "TIME"})
    assert set(labels["label"].unique()).issubset({0, 1})
    assert (labels["exit_date"] >= labels["event_date"]).all()


def test_purged_walk_forward_panel_splits_eliminate_overlap_leakage():
    dates = pd.bdate_range("2024-01-02", periods=160)
    # Multi-symbol panel with 5-business-day holding windows
    rows = []
    for sym in ("AAA", "BBB", "CCC"):
        for i in range(0, 150):
            rows.append(
                {
                    "symbol": sym,
                    "event_date": dates[i],
                    "exit_date": dates[i + 5],
                }
            )
    panel = pd.DataFrame(rows).sort_values(["event_date", "symbol"]).reset_index(drop=True)
    splits = purged_walk_forward_panel_splits(
        panel["event_date"],
        panel["exit_date"],
        n_folds=4,
        min_train_fraction=0.45,
        embargo_days=3,
    )
    assert len(splits) >= 3
    for sp in splits:
        val_start = pd.Timestamp(sp["val_start"])
        tr_df = panel.iloc[sp["train_idx"]]
        va_df = panel.iloc[sp["val_idx"]]
        # Strictly zero overlap: every training exit_date is BEFORE validation start!
        assert (tr_df["exit_date"] < val_start).all()
        assert (tr_df["event_date"] <= (val_start - timedelta(days=3))).all()
        assert (va_df["event_date"] >= val_start).all()
        assert sp["purged_count"] > 0


def test_minervini_sepa_connors_rsi2_and_kelly_sizing():
    # Construct steady Stage-2 uptrend with sharp 2-day pullback at the end
    dates = pd.bdate_range("2024-01-02", periods=260)
    close = np.linspace(100.0, 220.0, 260)
    close[-2] = 211.0
    close[-1] = 205.0
    df = pd.DataFrame(
        {
            "open": close * 1.002,
            "high": close * 1.012,
            "low": close * 0.992,
            "close": close,
            "volume": np.full(260, 1_500_000.0),
        },
        index=dates,
    )
    sepa = evaluate_minervini_sepa(df)
    assert sepa["passed"] >= 7
    assert sepa["total"] == 8

    conn = evaluate_connors_rsi2(df)
    assert conn["above_macro_ma"] is True
    assert conn["rsi2"] < 25.0

    sizing = compute_kelly_vol_sizing(
        win_prob=0.60,
        rr_ratio=2.0,
        annualized_vol=0.20,
        budget=1_000_000.0,
        entry_price=50_000.0,
    )
    assert sizing["half_kelly_pct"] == 20.0
    assert sizing["recommended_weight_pct"] > 0
    assert sizing["recommended_qty"] >= 1
    assert sizing["recommended_amount"] + sizing["remaining_cash"] == 1_000_000.0


def test_train_save_predict_and_ai_decider_integration(tmp_path):
    frames = {
        f"SYM{i}": _make_synthetic_ohlcv(seed=100 + i, n=260, drift=0.0008 + i * 0.0002)
        for i in range(6)
    }
    cfg = QuantMLConfig(n_folds=3, max_holding_bars=5, pt_atr_mult=1.8, sl_atr_mult=1.2)
    report = train_panel_quant_ml_model("US", frames, config=cfg, save_dir=tmp_path)

    assert report["market"] == "US"
    assert report["total_samples"] > 400
    assert report["total_purged_samples"] > 0
    assert 0.0 <= report["metrics"]["oos_roc_auc"] <= 1.0
    assert len(report["folds"]) >= 2
    assert len(report["feature_importances"]) >= 10

    reloaded_rep = load_saved_ml_report("US", model_dir=tmp_path)
    assert reloaded_rep is not None
    assert reloaded_rep["total_samples"] == report["total_samples"]

    sample_df = frames["SYM0"]
    last_close = float(sample_df["close"].iloc[-1])
    pred = predict_symbol_ml(
        "US",
        sample_df,
        rr_ratio=2.0,
        budget=10_000.0,
        entry_price=last_close,
        model_dir=tmp_path,
    )
    assert pred["model_loaded"] is True
    assert 0.05 <= pred["win_prob"] <= 0.95
    assert pred["freqai_di"] >= 0.0
    assert len(pred["top_drivers"]) > 0

    # Verify full end-to-end integration inside ai_decider.evaluate_quant_ai_structured
    decision = evaluate_quant_ai_structured(
        market="US",
        action="BUY",
        symbol="SYM0",
        name="Test Symbol",
        price=last_close,
        stop_price=last_close * 0.95,
        target_price=last_close * 1.12,
        ohlcv=sample_df,
        budget=10_000.0,
        model_dir=tmp_path,
    )
    assert decision.model == "quant-ml-v3"
    assert decision.details is not None
    assert decision.details["ml_model_loaded"] is True
    assert decision.details["ml_win_prob_pct"] is not None
    assert decision.details["minervini_sepa"]["total"] == 8
    assert decision.details["kelly_sizing"]["budget"] == 10_000.0
    assert len(decision.details["checklist"]) == 8
