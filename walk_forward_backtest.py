"""Offline walk-forward backtest for the TradingView swing strategy."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class BacktestConfig:
    fast_ema: int = 20
    slow_ema: int = 60
    rsi_length: int = 14
    max_entry_rsi: float = 30.0
    atr_length: int = 14
    adx_length: int = 14
    min_adx: float = 20.0
    stop_atr_multiple: float = 2.5
    reward_risk: float = 2.0
    risk_fraction: float = 0.005
    max_position_fraction: float = 0.20
    commission_fraction: float = 0.001
    slippage_ticks: float = 1.0
    tick_size: float = 0.01
    p_bad_threshold: float = 0.6
    initial_capital: float = 10000.0
    minimum_training_trades: int = 10
    periods_per_year: int = 252
    folds: int = 3


@dataclass(frozen=True)
class WalkForwardFold:
    train_start: int
    validation_start: int
    validation_end: int


@dataclass(frozen=True)
class CandidateOutcome:
    signal_index: int
    exit_index: int
    features: tuple[float, ...]
    net_return: float

    @property
    def is_bad(self) -> int:
        return int(self.net_return <= 0.0)


@dataclass(frozen=True)
class ExecutedTrade:
    signal_index: int
    exit_index: int
    p_bad: float
    net_pnl: float
    exit_reason: str


@dataclass
class Position:
    signal_index: int
    quantity: float
    entry_cost: float
    stop_price: float
    target_price: float
    p_bad: float


def load_ohlcv(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    columns = {str(column).strip().lower(): column for column in data.columns}
    date_column = next(
        (columns[name] for name in ("date", "datetime", "timestamp", "time") if name in columns),
        None,
    )
    if date_column is None:
        raise ValueError(f"{path}: expected a Date, Datetime, Timestamp, or Time column")

    missing = [name for name in ("open", "high", "low", "close") if name not in columns]
    if missing:
        raise ValueError(f"{path}: missing required OHLC columns: {', '.join(missing)}")

    bars = data.rename(
        columns={columns[name]: name for name in ("open", "high", "low", "close")}
    )[["open", "high", "low", "close"]].copy()
    bars.index = pd.DatetimeIndex(pd.to_datetime(data[date_column], errors="raise")).normalize()
    bars.index.name = "date"
    bars = bars.sort_index()

    if bars.index.has_duplicates:
        raise ValueError(f"{path}: dates must be unique")
    for column in bars.columns:
        bars[column] = pd.to_numeric(bars[column], errors="raise")
    if not np.isfinite(bars.to_numpy(dtype=float)).all():
        raise ValueError(f"{path}: OHLC values must be finite")
    if (bars["low"] > bars["high"]).any():
        raise ValueError(f"{path}: low must not be greater than high")
    if (
        (bars["open"] <= 0).any()
        or (bars["close"] <= 0).any()
        or (bars["low"] <= 0).any()
        or (bars["high"] <= 0).any()
        or (bars["open"] > bars["high"]).any()
        or (bars["open"] < bars["low"]).any()
        or (bars["close"] > bars["high"]).any()
        or (bars["close"] < bars["low"]).any()
    ):
        raise ValueError(f"{path}: invalid or non-positive OHLC prices")
    if bars.empty:
        raise ValueError(f"{path}: no OHLC rows found")
    return bars


def _wilder(series: pd.Series, length: int) -> pd.Series:
    values = series.to_numpy(dtype=float)
    result = np.full(values.size, np.nan, dtype=float)
    valid_indices = np.flatnonzero(np.isfinite(values))
    if valid_indices.size < length:
        return pd.Series(result, index=series.index)

    seed_indices = valid_indices[:length]
    seed_index = int(seed_indices[-1])
    result[seed_index] = float(np.mean(values[seed_indices]))
    for index in range(seed_index + 1, values.size):
        previous = result[index - 1]
        if np.isfinite(values[index]) and np.isfinite(previous):
            result[index] = (previous * (length - 1) + values[index]) / length
        elif np.isfinite(previous):
            result[index] = previous
    return pd.Series(result, index=series.index)


def calculate_indicators(bars: pd.DataFrame, config: BacktestConfig) -> pd.DataFrame:
    close = bars["close"]
    previous_close = close.shift(1)
    true_range = pd.concat(
        [
            bars["high"] - bars["low"],
            (bars["high"] - previous_close).abs(),
            (bars["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = _wilder(true_range, config.atr_length)

    change = close.diff()
    average_gain = _wilder(change.clip(lower=0.0), config.rsi_length)
    average_loss = _wilder(-change.clip(upper=0.0), config.rsi_length)
    relative_strength = average_gain / average_loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + relative_strength)
    rsi = rsi.mask((average_loss == 0.0) & (average_gain > 0.0), 100.0)
    rsi = rsi.mask((average_loss == 0.0) & (average_gain == 0.0), 50.0)

    upward_move = bars["high"].diff()
    downward_move = -bars["low"].diff()
    positive_dm = upward_move.where(
        (upward_move > downward_move) & (upward_move > 0.0), 0.0
    )
    negative_dm = downward_move.where(
        (downward_move > upward_move) & (downward_move > 0.0), 0.0
    )
    positive_di = 100.0 * _wilder(positive_dm, config.adx_length) / atr.replace(0.0, np.nan)
    negative_di = 100.0 * _wilder(negative_dm, config.adx_length) / atr.replace(0.0, np.nan)
    di_sum = (positive_di + negative_di).replace(0.0, np.nan)
    dx = 100.0 * (positive_di - negative_di).abs() / di_sum
    adx = _wilder(dx, config.adx_length)

    return pd.DataFrame(
        {
            "fast_ema": close.ewm(
                span=config.fast_ema, adjust=False, min_periods=config.fast_ema
            ).mean(),
            "slow_ema": close.ewm(
                span=config.slow_ema, adjust=False, min_periods=config.slow_ema
            ).mean(),
            "rsi": rsi,
            "atr": atr,
            "adx": adx,
            "positive_di": positive_di,
            "negative_di": negative_di,
        },
        index=bars.index,
    )


def build_model_features(bars: pd.DataFrame, indicators: pd.DataFrame) -> pd.DataFrame:
    close = bars["close"]
    unshifted = pd.DataFrame(
        {
            "ema_gap": (indicators["fast_ema"] - indicators["slow_ema"]) / close,
            "rsi": indicators["rsi"] / 100.0,
            "adx": indicators["adx"] / 100.0,
            "atr_percent": indicators["atr"] / close,
            "return_5": close.pct_change(5),
            "return_20": close.pct_change(20),
        },
        index=bars.index,
    )
    return unshifted.shift(1)


def build_signals(
    indicators: pd.DataFrame, config: BacktestConfig
) -> tuple[pd.Series, pd.Series]:
    regime_pass = (
        indicators["adx"].ge(config.min_adx)
        & indicators["positive_di"].gt(indicators["negative_di"])
    )
    crossed_up = (
        indicators["fast_ema"].gt(indicators["slow_ema"])
        & indicators["fast_ema"].shift(1).le(indicators["slow_ema"].shift(1))
    )
    crossed_down = (
        indicators["fast_ema"].lt(indicators["slow_ema"])
        & indicators["fast_ema"].shift(1).ge(indicators["slow_ema"].shift(1))
    )
    entry = (
        crossed_up
        & indicators["rsi"].lt(config.max_entry_rsi)
        & regime_pass
        & indicators["atr"].notna()
    ).fillna(False)
    return entry, crossed_down.fillna(False)


def apply_benchmark_filter(
    bar_index: pd.DatetimeIndex,
    indicators: pd.DataFrame,
    benchmark: pd.DataFrame,
) -> pd.DataFrame:
    benchmark_close = benchmark["close"]
    prior_close = benchmark_close.shift(1)
    prior_sma_50 = benchmark_close.rolling(50, min_periods=50).mean().shift(1)
    prior_sma_200 = benchmark_close.rolling(200, min_periods=200).mean().shift(1)
    aligned = pd.DataFrame(
        {
            "close": prior_close,
            "sma_50": prior_sma_50,
            "sma_200": prior_sma_200,
        },
        index=benchmark.index,
    ).reindex(bar_index, method="ffill")
    market_pass = (
        aligned["close"].gt(aligned["sma_200"])
        & aligned["sma_50"].gt(aligned["sma_200"])
    )
    result = indicators.copy()
    result["market_pass"] = market_pass.fillna(False)
    return result


def make_walk_forward_folds(
    bar_count: int, train_fraction: float = 0.7, validation_folds: int = 3
) -> list[WalkForwardFold]:
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between 0 and 1")
    if validation_folds < 1:
        raise ValueError("validation_folds must be at least 1")
    train_size = int(bar_count * train_fraction)
    validation_size = bar_count - train_size
    if train_size < 1 or validation_size < validation_folds:
        raise ValueError("not enough bars for the requested walk-forward splits")

    base_size, remainder = divmod(validation_size, validation_folds)
    folds: list[WalkForwardFold] = []
    validation_start = train_size
    for fold_number in range(validation_folds):
        size = base_size + (1 if fold_number < remainder else 0)
        validation_end = validation_start + size
        folds.append(
            WalkForwardFold(
                train_start=max(0, validation_start - train_size),
                validation_start=validation_start,
                validation_end=validation_end,
            )
        )
        validation_start = validation_end
    return folds


def training_candidates(
    candidates: list[CandidateOutcome], fold: WalkForwardFold
) -> list[CandidateOutcome]:
    return [
        candidate
        for candidate in candidates
        if fold.train_start <= candidate.signal_index < fold.validation_start
        and candidate.exit_index < fold.validation_start
    ]


def _net_return(entry_price: float, exit_price: float, commission: float) -> float:
    return exit_price * (1.0 - commission) / (entry_price * (1.0 + commission)) - 1.0


def _resolve_exit(
    bars: pd.DataFrame,
    sell_signal: pd.Series,
    index: int,
    stop_price: float,
    target_price: float,
    slippage: float,
) -> tuple[float, str] | None:
    open_price = float(bars["open"].iloc[index])
    high = float(bars["high"].iloc[index])
    low = float(bars["low"].iloc[index])
    close = float(bars["close"].iloc[index])

    if open_price <= stop_price:
        result = (open_price - slippage, "gap_stop")
    elif open_price >= target_price:
        result = (open_price - slippage, "gap_target")
    elif low <= stop_price:
        result = (stop_price - slippage, "stop")
    elif high >= target_price:
        result = (target_price - slippage, "target")
    elif bool(sell_signal.iloc[index]):
        result = (close - slippage, "ema_cross")
    else:
        return None

    if result[0] <= 0.0:
        raise ValueError("slippage produced a non-positive exit price")
    return result


def build_candidate_outcomes(
    bars: pd.DataFrame,
    indicators: pd.DataFrame,
    features: pd.DataFrame,
    entry_signals: pd.Series,
    sell_signals: pd.Series,
    config: BacktestConfig,
) -> list[CandidateOutcome]:
    outcomes: list[CandidateOutcome] = []
    slippage = config.slippage_ticks * config.tick_size

    for signal_index in np.flatnonzero(entry_signals.to_numpy(dtype=bool)):
        if signal_index >= len(bars) - 1:
            continue
        feature_row = features.iloc[signal_index]
        atr = float(indicators["atr"].iloc[signal_index])
        if feature_row.isna().any() or not np.isfinite(atr) or atr <= 0.0:
            continue

        entry_price = float(bars["close"].iloc[signal_index]) + slippage
        stop_price = entry_price - atr * config.stop_atr_multiple
        target_price = entry_price + atr * config.stop_atr_multiple * config.reward_risk
        exit_index = len(bars) - 1
        exit_price = float(bars["close"].iloc[-1]) - slippage
        for index in range(signal_index + 1, len(bars)):
            resolved = _resolve_exit(
                bars, sell_signals, index, stop_price, target_price, slippage
            )
            if resolved is not None:
                exit_index = index
                exit_price = resolved[0]
                break

        if exit_price <= 0.0:
            raise ValueError("slippage produced a non-positive exit price")
        outcomes.append(
            CandidateOutcome(
                signal_index=signal_index,
                exit_index=exit_index,
                features=tuple(float(value) for value in feature_row.to_numpy()),
                net_return=_net_return(entry_price, exit_price, config.commission_fraction),
            )
        )
    return outcomes


def predict_validation_signals(
    candidates: list[CandidateOutcome],
    entry_signals: pd.Series,
    features: pd.DataFrame,
    folds: list[WalkForwardFold],
    config: BacktestConfig,
) -> tuple[dict[int, float], list[tuple[WalkForwardFold, int, int]]]:
    predictions: dict[int, float] = {}
    fold_counts: list[tuple[WalkForwardFold, int, int]] = []

    for fold in folds:
        training = training_candidates(candidates, fold)
        if len(training) < config.minimum_training_trades:
            raise ValueError(
                f"fold starting at bar {fold.validation_start} has "
                f"{len(training)} fully resolved training trades; "
                f"need {config.minimum_training_trades}"
            )
        labels = np.asarray([candidate.is_bad for candidate in training], dtype=int)
        if np.unique(labels).size < 2:
            raise ValueError(
                f"fold starting at bar {fold.validation_start} needs both "
                "winning and losing training trades"
            )

        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=42),
        )
        model.fit(
            np.asarray([candidate.features for candidate in training], dtype=float),
            labels,
        )
        approved = 0
        rejected = 0
        indices = np.flatnonzero(entry_signals.to_numpy(dtype=bool))
        for signal_index in indices:
            if not fold.validation_start <= signal_index < fold.validation_end:
                continue
            if signal_index >= len(entry_signals) - 1 or features.iloc[signal_index].isna().any():
                continue
            probabilities = model.predict_proba(
                features.iloc[[signal_index]].to_numpy(dtype=float)
            )[0]
            bad_class_index = int(np.flatnonzero(model.classes_ == 1)[0])
            p_bad = float(probabilities[bad_class_index])
            predictions[int(signal_index)] = p_bad
            if p_bad >= config.p_bad_threshold:
                rejected += 1
            else:
                approved += 1
        fold_counts.append((fold, approved, rejected))
    return predictions, fold_counts


def run_out_of_sample(
    bars: pd.DataFrame,
    indicators: pd.DataFrame,
    sell_signals: pd.Series,
    predictions: dict[int, float],
    start_index: int,
    config: BacktestConfig,
) -> tuple[list[float], list[ExecutedTrade]]:
    cash = config.initial_capital
    position: Position | None = None
    equity_values = [cash]
    trades: list[ExecutedTrade] = []
    slippage = config.slippage_ticks * config.tick_size

    for index in range(start_index, len(bars)):
        exited_this_bar = False
        if position is not None:
            resolved = _resolve_exit(
                bars,
                sell_signals,
                index,
                position.stop_price,
                position.target_price,
                slippage,
            )
            if resolved is not None:
                exit_price, reason = resolved
                proceeds = position.quantity * exit_price * (
                    1.0 - config.commission_fraction
                )
                cash += proceeds
                trades.append(
                    ExecutedTrade(
                        signal_index=position.signal_index,
                        exit_index=index,
                        p_bad=position.p_bad,
                        net_pnl=proceeds - position.entry_cost,
                        exit_reason=reason,
                    )
                )
                position = None
                exited_this_bar = True

        if (
            position is None
            and not exited_this_bar
            and index in predictions
            and predictions[index] < config.p_bad_threshold
        ):
            atr = float(indicators["atr"].iloc[index])
            close = float(bars["close"].iloc[index])
            entry_price = close + slippage
            stop_distance = atr * config.stop_atr_multiple
            if np.isfinite(stop_distance) and stop_distance > 0.0:
                risk_quantity = cash * config.risk_fraction / stop_distance
                capped_quantity = (
                    cash
                    * config.max_position_fraction
                    / (entry_price * (1.0 + config.commission_fraction))
                )
                quantity = min(risk_quantity, capped_quantity)
                if quantity > 0.0:
                    entry_cost = (
                        quantity * entry_price * (1.0 + config.commission_fraction)
                    )
                    cash -= entry_cost
                    position = Position(
                        signal_index=index,
                        quantity=quantity,
                        entry_cost=entry_cost,
                        stop_price=entry_price - stop_distance,
                        target_price=entry_price
                        + stop_distance * config.reward_risk,
                        p_bad=predictions[index],
                    )

        mark_to_market = cash
        if position is not None:
            mark_to_market += position.quantity * float(bars["close"].iloc[index])
        equity_values.append(mark_to_market)

    if position is not None:
        exit_price = float(bars["close"].iloc[-1]) - slippage
        if exit_price <= 0.0:
            raise ValueError("slippage produced a non-positive exit price")
        proceeds = position.quantity * exit_price * (1.0 - config.commission_fraction)
        cash += proceeds
        trades.append(
            ExecutedTrade(
                signal_index=position.signal_index,
                exit_index=len(bars) - 1,
                p_bad=position.p_bad,
                net_pnl=proceeds - position.entry_cost,
                exit_reason="end_of_data",
            )
        )
        equity_values[-1] = cash

    return equity_values, trades


def performance_metrics(
    equity_values: list[float],
    trades: list[ExecutedTrade],
    periods_per_year: int = 252,
) -> dict[str, float | int]:
    equity = np.asarray(equity_values, dtype=float)
    returns = np.diff(equity) / equity[:-1]
    volatility = float(np.std(returns, ddof=0)) if returns.size else 0.0
    sharpe = (
        float(np.mean(returns) / volatility * np.sqrt(periods_per_year))
        if volatility > 0.0
        else float("nan")
    )
    drawdowns = equity / np.maximum.accumulate(equity) - 1.0
    wins = sum(trade.net_pnl > 0.0 for trade in trades)
    return {
        "net_return": float(equity[-1] / equity[0] - 1.0),
        "sharpe": sharpe,
        "max_drawdown": float(np.min(drawdowns)),
        "win_rate": wins / len(trades) if trades else float("nan"),
        "trades": len(trades),
        "wins": wins,
    }


def _date_range(bars: pd.DataFrame, start: int, end: int) -> str:
    return f"{bars.index[start].date()} to {bars.index[end - 1].date()}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the swing strategy's rolling walk-forward backtest."
    )
    parser.add_argument("csv", type=Path, help="OHLCV CSV with daily bars")
    parser.add_argument(
        "--benchmark-csv",
        type=Path,
        help="optional benchmark OHLCV CSV for the confirmed-prior-day 50/200 SMA filter",
    )
    parser.add_argument("--adx-min", type=float, default=20.0)
    parser.add_argument("--p-bad-threshold", type=float, default=0.6)
    parser.add_argument("--commission-percent", type=float, default=0.1)
    parser.add_argument("--slippage-ticks", type=float, default=1.0)
    parser.add_argument("--tick-size", type=float, default=0.01)
    parser.add_argument("--initial-capital", type=float, default=10000.0)
    parser.add_argument("--minimum-training-trades", type=int, default=10)
    parser.add_argument("--periods-per-year", type=int, default=252)
    args = parser.parse_args(argv)

    if not math.isfinite(args.p_bad_threshold) or not 0.0 <= args.p_bad_threshold <= 1.0:
        parser.error("--p-bad-threshold must be between 0 and 1")
    if (
        not math.isfinite(args.adx_min)
        or not 0.0 <= args.adx_min <= 100.0
    ):
        parser.error("--adx-min must be between 0 and 100")
    if (
        not math.isfinite(args.commission_percent)
        or not 0.0 <= args.commission_percent < 100.0
    ):
        parser.error("--commission-percent must be between 0 and 100")
    if (
        not math.isfinite(args.slippage_ticks)
        or not math.isfinite(args.tick_size)
        or args.slippage_ticks < 0.0
        or args.tick_size <= 0.0
    ):
        parser.error("--slippage-ticks must be non-negative and --tick-size positive")
    if (
        not math.isfinite(args.initial_capital)
        or args.initial_capital <= 0.0
        or args.minimum_training_trades < 2
    ):
        parser.error("capital must be positive and minimum training trades at least 2")
    if args.periods_per_year < 1:
        parser.error("--periods-per-year must be positive")

    config = BacktestConfig(
        min_adx=args.adx_min,
        commission_fraction=args.commission_percent / 100.0,
        slippage_ticks=args.slippage_ticks,
        tick_size=args.tick_size,
        p_bad_threshold=args.p_bad_threshold,
        initial_capital=args.initial_capital,
        minimum_training_trades=args.minimum_training_trades,
        periods_per_year=args.periods_per_year,
    )
    bars = load_ohlcv(args.csv)
    indicators = calculate_indicators(bars, config)
    if args.benchmark_csv:
        indicators = apply_benchmark_filter(
            bars.index, indicators, load_ohlcv(args.benchmark_csv)
        )
    entry_signals, sell_signals = build_signals(indicators, config)
    if "market_pass" in indicators:
        entry_signals &= indicators["market_pass"]

    features = build_model_features(bars, indicators)
    candidates = build_candidate_outcomes(
        bars, indicators, features, entry_signals, sell_signals, config
    )
    folds = make_walk_forward_folds(len(bars))
    predictions, fold_counts = predict_validation_signals(
        candidates, entry_signals, features, folds, config
    )
    equity_values, trades = run_out_of_sample(
        bars,
        indicators,
        sell_signals,
        predictions,
        folds[0].validation_start,
        config,
    )
    metrics = performance_metrics(equity_values, trades, config.periods_per_year)

    print("Rolling walk-forward folds (70% training window / 30% validation)")
    for fold_number, (fold, approved, rejected) in enumerate(fold_counts, start=1):
        training_count = len(training_candidates(candidates, fold))
        print(
            f"Fold {fold_number}: train {_date_range(bars, fold.train_start, fold.validation_start)} "
            f"({training_count} resolved labels); "
            f"validate {_date_range(bars, fold.validation_start, fold.validation_end)}; "
            f"ML approved={approved}, rejected={rejected}"
        )

    print("\nOut-of-sample performance")
    print(f"Period: {_date_range(bars, folds[0].validation_start, len(bars))}")
    print(f"Initial capital: {config.initial_capital:.2f}")
    print(f"Ending equity: {equity_values[-1]:.2f}")
    print(f"Net return: {metrics['net_return']:.2%}")
    print(f"Annualized Sharpe: {metrics['sharpe']:.3f}")
    print(f"Maximum drawdown: {metrics['max_drawdown']:.2%}")
    print(f"Win rate: {metrics['win_rate']:.2%} ({metrics['wins']}/{metrics['trades']})")
    print(
        f"Costs: commission {args.commission_percent:.3g}% per side, "
        f"slippage {config.slippage_ticks:g} tick(s) per fill"
    )
    if not args.benchmark_csv:
        print("Broad-market SPY filter: not applied (ADX/+DI regime filter is active)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
