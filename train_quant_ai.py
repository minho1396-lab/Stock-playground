"""CLI runner to train & Purged-CV validate Qlib+AFML models for US, KRX, and UPBIT."""

from __future__ import annotations

import argparse
import logging
import sys

from quant_ml_engine import DEFAULT_MODEL_DIR, QuantMLConfig, train_market_model_live

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train verified Qlib+AFML Quant ML models")
    parser.add_argument(
        "--markets",
        nargs="+",
        default=["US", "KRX", "UPBIT"],
        help="Target markets to train (US, KRX, UPBIT)",
    )
    parser.add_argument("--hold-days", type=int, default=7, help="Triple-Barrier vertical holding bars")
    parser.add_argument("--pt-atr", type=float, default=2.0, help="Take-Profit ATR multiple")
    parser.add_argument("--sl-atr", type=float, default=1.6, help="Stop-Loss ATR multiple")
    parser.add_argument("--folds", type=int, default=4, help="Purged Walk-Forward CV folds")
    parser.add_argument("--period", type=str, default="5y", help="Multi-cycle history period (e.g., 5y)")
    args = parser.parse_args(argv)

    cfg = QuantMLConfig(
        pt_atr_mult=args.pt_atr,
        sl_atr_mult=args.sl_atr,
        max_holding_bars=args.hold_days,
        n_folds=args.folds,
    )

    ok_count = 0
    for market in args.markets:
        try:
            print(f"\n=== [{market}] Qlib Alpha30 + Macro 42팩터 + LightGBM + Purged Walk-Forward CV 학습 시작 ===")
            report = train_market_model_live(market, config=cfg, period=args.period, save_dir=DEFAULT_MODEL_DIR)
            m = report["metrics"]
            lgbm_tag = "LightGBM ON" if report.get("lgbm_enabled") else "LightGBM OFF"
            print(
                f"완료 [{report['market']} · {report.get('engine_version')} · {lgbm_tag}] "
                f"종목 {report['symbols_count']}개 · 피처 {report.get('feature_count', 36)}개 · "
                f"샘플 {report['total_samples']:,}건 (누수차단 Purged {report['total_purged_samples']:,}건)\n"
                f"  OOS ROC-AUC: {m['oos_roc_auc']:.4f} | Brier: {m['oos_brier_score']:.4f}\n"
                f"  OOS 승률: 기본 {m['oos_base_win_rate']:.1f}% -> AI 필터 {m['oos_ai_win_rate']:.1f}% "
                f"({m['oos_win_rate_lift']:+.1f}%p) | PF {m['oos_base_pf']:.2f} -> {m['oos_ai_pf']:.2f}"
            )
            ok_count += 1
        except Exception as exc:
            print(f"[ERROR] {market} 학습 실패: {exc}", file=sys.stderr)
    return 0 if ok_count > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
