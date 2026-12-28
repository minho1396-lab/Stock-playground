"""Korean stock swing-candidate scanner using PyKRX daily data.

This program reports research candidates only. It does not place or route orders.
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

LOGGER = logging.getLogger("kr_swing_scanner")
OHLCV_COLUMNS = ("시가", "고가", "저가", "종가", "거래량")
_stock_api: Any | None = None

load_dotenv()


@dataclass(frozen=True)
class ScannerConfig:
    min_market_cap: int = 300_000_000_000
    min_trade_value: int = 10_000_000_000
    supply_days: int = 5
    rsi_pullback_max: float = 45.0
    telegram_token: str = ""
    telegram_chat_id: str = ""
    request_delay_seconds: float = 1.0
    ohlcv_calendar_days: int = 160
    supply_calendar_days: int = 45
    strategy_mode: str = "classic"  # "classic" | "swing_3d"
    min_3day_score: int = 62
    require_ichimoku: bool = False
    require_dmi_adx: bool = False

    def __post_init__(self) -> None:
        if self.min_market_cap < 0 or self.min_trade_value < 0:
            raise ValueError("시가총액과 거래대금 기준은 0 이상이어야 합니다.")
        if self.supply_days < 1:
            raise ValueError("수급 집계 거래일은 1 이상이어야 합니다.")
        if not 0.0 <= self.rsi_pullback_max <= 100.0:
            raise ValueError("RSI 눌림 기준은 0~100 사이여야 합니다.")
        if self.request_delay_seconds < 0.0:
            raise ValueError("요청 대기시간은 0 이상이어야 합니다.")
        if self.ohlcv_calendar_days < 70 or self.supply_calendar_days < 7:
            raise ValueError("조회 기간이 너무 짧습니다.")
        if bool(self.telegram_token) != bool(self.telegram_chat_id):
            raise ValueError("텔레그램을 쓰려면 TELEGRAM_TOKEN과 TELEGRAM_CHAT_ID를 모두 설정하세요.")

    @property
    def telegram_enabled(self) -> bool:
        return bool(self.telegram_token and self.telegram_chat_id)

    @classmethod
    def from_environment(cls) -> ScannerConfig:
        load_dotenv()
        return cls(
            min_market_cap=int(os.getenv("MIN_MARKET_CAP", "300000000000")),
            min_trade_value=int(os.getenv("MIN_TRADE_VALUE", "10000000000")),
            supply_days=int(os.getenv("SUPPLY_DAYS", "5")),
            rsi_pullback_max=float(os.getenv("RSI_PULLBACK_MAX", "45")),
            telegram_token=os.getenv("TELEGRAM_TOKEN", "").strip(),
            telegram_chat_id=os.getenv("TELEGRAM_CHAT_ID", "").strip(),
            request_delay_seconds=float(os.getenv("REQUEST_DELAY_SECONDS", "1.0")),
        )


def add_indicators(data: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in OHLCV_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"OHLCV 데이터에 필요한 열이 없습니다: {', '.join(missing)}")
    if data.empty:
        raise ValueError("OHLCV 데이터가 비어 있습니다.")

    result = data.copy()
    for column in OHLCV_COLUMNS:
        result[column] = pd.to_numeric(result[column], errors="raise")

    close = result["종가"]
    result["MA20"] = close.rolling(20, min_periods=20).mean()
    result["MA60"] = close.rolling(60, min_periods=60).mean()
    result["VOL_MA20"] = result["거래량"].rolling(20, min_periods=20).mean()

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    average_gain = gain.ewm(alpha=1.0 / 14, min_periods=14, adjust=False).mean()
    average_loss = loss.ewm(alpha=1.0 / 14, min_periods=14, adjust=False).mean()
    relative_strength = average_gain / average_loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + relative_strength)
    rsi = rsi.mask((average_loss == 0.0) & (average_gain > 0.0), 100.0)
    rsi = rsi.mask((average_loss == 0.0) & (average_gain == 0.0), 50.0)
    result["RSI14"] = rsi

    previous_close = close.shift(1)
    true_range = pd.concat(
        [
            result["고가"] - result["저가"],
            (result["고가"] - previous_close).abs(),
            (result["저가"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    result["ATR14"] = true_range.ewm(
        alpha=1.0 / 14, min_periods=14, adjust=False
    ).mean()
    return result


def find_swing_candidate(
    ticker: str,
    name: str,
    data: pd.DataFrame,
    foreign_net_value: int,
    institution_net_value: int,
    config: ScannerConfig,
) -> dict[str, Any] | None:
    if len(data) < 70:
        return None

    if config.strategy_mode == "swing_3d":
        from swing_3day_engine import evaluate_3day_swing

        foreign_eok = foreign_net_value / 100_000_000.0
        inst_eok = institution_net_value / 100_000_000.0
        res = evaluate_3day_swing(
            data,
            foreign_3d_eok=foreign_eok,
            institution_3d_eok=inst_eok,
        )
        if res.score < config.min_3day_score:
            return None
        if config.require_ichimoku and not res.ichimoku_bull:
            return None
        if config.require_dmi_adx and not res.dmi_bull:
            return None
        return {
            "종목명": name,
            "티커": ticker,
            "현재가": int(round(res.close)),
            "등락률(%)": res.change_pct,
            "3일 점수": res.score,
            "셋업 유형": res.setup_type,
            "RSI14": res.rsi14,
            "일목추세": "통과" if res.ichimoku_bull else "미통과",
            "+DI": res.plus_di,
            "-DI": res.minus_di,
            "ADX14": res.adx14,
            "외인(억)": int(foreign_eok),
            "기관(억)": int(inst_eok),
            "추천손절(-2ATR)": int(round(res.stop_3d)),
            "1차익절(+3ATR)": int(round(res.target_3d)),
        }

    frame = add_indicators(data)
    today = frame.iloc[-1]
    yesterday = frame.iloc[-2]
    recent = frame.iloc[-5:]

    required = [
        today["MA20"],
        today["MA60"],
        today["RSI14"],
        yesterday["RSI14"],
        today["ATR14"],
    ]
    if not np.isfinite(np.asarray(required, dtype=float)).all():
        return None
    if today["ATR14"] <= 0.0:
        return None

    trend_ok = today["종가"] > today["MA60"] and today["MA20"] > today["MA60"]
    pullback_ok = (
        recent["RSI14"].min() <= config.rsi_pullback_max
        or recent["저가"].min() <= today["MA20"] * 1.03
    )
    bounce_ok = (
        today["종가"] > today["시가"]
        and today["RSI14"] > yesterday["RSI14"]
        and today["거래량"] > yesterday["거래량"]
    )
    if not (trend_ok and pullback_ok and bounce_ok):
        return None

    close_price = int(today["종가"])
    atr = float(today["ATR14"])
    previous_close = float(yesterday["종가"])
    change_pct = (
        (close_price / previous_close - 1.0) * 100.0
        if previous_close > 0
        else 0.0
    )
    return {
        "종목명": name,
        "티커": ticker,
        "현재가": close_price,
        "등락률(%)": round(change_pct, 2),
        "RSI14": round(float(today["RSI14"]), 1),
        "외인(억)": int(foreign_net_value / 100_000_000),
        "기관(억)": int(institution_net_value / 100_000_000),
        "추천손절(-2ATR)": int(close_price - 2.0 * atr),
        "1차익절(+3ATR)": int(close_price + 3.0 * atr),
    }


def _ticker_set(index: pd.Index) -> set[str]:
    return {str(ticker).zfill(6) for ticker in index}


def _get_stock_api() -> Any:
    global _stock_api
    if _stock_api is None:
        try:
            from pykrx import stock
        except Exception as exc:
            raise RuntimeError(
                "현재 한국거래소(KRX) 서버 점검 중이라 마감 데이터를 불러올 수 없습니다. "
                "평일 장 마감 후(16:00~20:00) 다시 시도해 주세요."
            ) from exc

        _stock_api = stock
    return _stock_api


def _require_krx_credentials() -> None:
    if not os.getenv("KRX_ID") or not os.getenv("KRX_PW"):
        raise RuntimeError(
            "현재 PyKRX는 KRX_ID와 KRX_PW 설정이 필요합니다. "
            ".env에 직접 입력한 뒤 다시 실행하세요. 이 채팅에는 비밀번호를 보내지 마세요."
        )


def get_recent_business_day(api: Any | None = None) -> str:
    stock_api = api or _get_stock_api()
    return stock_api.get_nearest_business_day_in_a_week()


def get_recent_supply_start(
    end_date: str, supply_days: int, api: Any | None = None
) -> str:
    end = datetime.strptime(end_date, "%Y%m%d")
    search_start = (end - timedelta(days=45)).strftime("%Y%m%d")
    stock_api = api or _get_stock_api()
    trading_days = stock_api.get_market_ohlcv(search_start, end_date, "005930").index
    if len(trading_days) < supply_days:
        raise RuntimeError(
            f"{search_start}~{end_date} 구간에서 수급 계산에 필요한 "
            f"{supply_days}거래일 데이터를 찾지 못했습니다. PyKRX 응답을 확인하세요."
        )
    return trading_days[-supply_days].strftime("%Y%m%d")


def send_telegram(message: str, config: ScannerConfig) -> None:
    if not config.telegram_enabled:
        LOGGER.info("텔레그램 설정이 없어 메시지 전송을 생략합니다.")
        return

    url = f"https://api.telegram.org/bot{config.telegram_token}/sendMessage"
    response = requests.post(
        url,
        json={"chat_id": config.telegram_chat_id, "text": message},
        timeout=15,
    )
    response.raise_for_status()
    payload = response.json()
    if not payload.get("ok"):
        raise RuntimeError(f"텔레그램 API가 메시지를 거부했습니다: {payload}")


def _validate_market_data(data: pd.DataFrame, required_columns: tuple[str, ...], source: str) -> None:
    if data.empty:
        raise RuntimeError(f"{source}에서 데이터가 비어 있는 응답을 받았습니다.")
    missing = [column for column in required_columns if column not in data.columns]
    if missing:
        raise RuntimeError(f"{source} 응답에 필요한 열이 없습니다: {', '.join(missing)}")


def run_scanner(
    config: ScannerConfig,
    end_date: str | None = None,
    send_alert: bool = True,
    max_duration_seconds: float | None = None,
) -> pd.DataFrame:
    from concurrent.futures import ThreadPoolExecutor

    started_at = time.monotonic()
    _require_krx_credentials()
    stock_api = _get_stock_api()
    try:
        if end_date is None:
            end_date = get_recent_business_day(stock_api)
        datetime.strptime(end_date, "%Y%m%d")
        start_ohlcv = (
            datetime.strptime(end_date, "%Y%m%d") - timedelta(days=config.ohlcv_calendar_days)
        ).strftime("%Y%m%d")
        supply_start_date = get_recent_supply_start(end_date, config.supply_days, stock_api)

        LOGGER.info("기준일: %s | 코스피·코스닥 스윙 후보 스캔 시작", end_date)
        cap_data = stock_api.get_market_cap(end_date, market="ALL")
        _validate_market_data(cap_data, ("시가총액", "거래대금"), "시가총액 조회")
        liquid = cap_data[
            (cap_data["시가총액"] >= config.min_market_cap)
            & (cap_data["거래대금"] >= config.min_trade_value)
        ]
        liquid_tickers = _ticker_set(liquid.index)
        LOGGER.info("1차 유동성 필터 통과: %d개", len(liquid_tickers))
        if not liquid_tickers:
            return _report_no_results(end_date, config, send_alert)

        foreign_data = stock_api.get_market_net_purchases_of_equities_by_ticker(
            supply_start_date, end_date, market="ALL", investor="외국인"
        )
        institution_data = stock_api.get_market_net_purchases_of_equities_by_ticker(
            supply_start_date, end_date, market="ALL", investor="기관합계"
        )
    except requests.RequestException as exc:
        raise RuntimeError(
            "한국거래소(KRX) 서버 응답이 지연되거나 점검 중입니다. "
            "상단 '⚡ 주도주 30종목 · 실시간 3일 스윙' 탭은 장중·야간 언제든 즉시 검색할 수 있습니다."
        ) from exc

    supply_column = "순매수거래대금"
    _validate_market_data(foreign_data, (supply_column,), "외국인 수급 조회")
    _validate_market_data(institution_data, (supply_column,), "기관 수급 조회")

    foreign_data = foreign_data.copy()
    institution_data = institution_data.copy()
    foreign_data.index = foreign_data.index.map(lambda ticker: str(ticker).zfill(6))
    institution_data.index = institution_data.index.map(lambda ticker: str(ticker).zfill(6))
    foreign_buy = _ticker_set(
        foreign_data.index[foreign_data[supply_column] > 0]
    )
    institution_buy = _ticker_set(
        institution_data.index[institution_data[supply_column] > 0]
    )
    candidates = sorted(
        liquid_tickers & foreign_buy & institution_buy,
        key=lambda t: float(foreign_data.loc[t, supply_column]) + float(institution_data.loc[t, supply_column]),
        reverse=True,
    )
    if max_duration_seconds is not None and len(candidates) > 60:
        LOGGER.info("빠른 웹 스캔을 위해 수급 상위 60종목으로 압축합니다 (전체 %d개).", len(candidates))
        candidates = candidates[:60]

    LOGGER.info(
        "2차 수급 필터 통과: %d개 (%s~%s)",
        len(candidates),
        supply_start_date,
        end_date,
    )

    results: list[dict[str, Any]] = []
    skipped = 0

    def _analyze_one(ticker: str) -> dict[str, Any] | None:
        if max_duration_seconds is not None and (time.monotonic() - started_at) > max_duration_seconds:
            return None
        history = stock_api.get_market_ohlcv(start_ohlcv, end_date, ticker)
        if history.empty:
            LOGGER.warning("%s: OHLCV 데이터가 없습니다.", ticker)
            return None
        return find_swing_candidate(
            ticker=ticker,
            name=stock_api.get_market_ticker_name(ticker),
            data=history,
            foreign_net_value=int(foreign_data.loc[ticker, supply_column]),
            institution_net_value=int(institution_data.loc[ticker, supply_column]),
            config=config,
        )

    if config.request_delay_seconds <= 0.05 and len(candidates) > 1:
        with ThreadPoolExecutor(max_workers=6) as pool:
            for fut in [pool.submit(_analyze_one, ticker) for ticker in candidates]:
                try:
                    res = fut.result(timeout=15)
                    if res is not None:
                        results.append(res)
                except Exception as exc:
                    LOGGER.warning("KRX 종목 병렬 분석 건너뜀: %s", exc)
                    skipped += 1
    else:
        for ticker in candidates:
            if max_duration_seconds is not None and (time.monotonic() - started_at) > max_duration_seconds:
                LOGGER.warning("KRX 스캔 제한시간(%.0fs) 도달로 현재까지 결과를 반환합니다.", max_duration_seconds)
                break
            try:
                result = _analyze_one(ticker)
                if result is not None:
                    results.append(result)
            except (KeyError, ValueError, TypeError, requests.RequestException, RuntimeError) as exc:
                LOGGER.warning("%s: 종목 분석을 건너뜁니다: %s", ticker, exc)
                skipped += 1
            except Exception:
                LOGGER.exception("%s: 예상하지 못한 오류로 종목 분석을 건너뜁니다.", ticker)
                skipped += 1
            finally:
                if config.request_delay_seconds:
                    time.sleep(config.request_delay_seconds)

    if skipped:
        LOGGER.warning("데이터 오류 등으로 건너뛴 종목: %d개", skipped)

    result_frame = pd.DataFrame(results)
    if result_frame.empty:
        _report_no_results(end_date, config, send_alert)
        return result_frame

    result_frame = result_frame.sort_values(
        by="외인(억)", ascending=False, kind="stable"
    ).reset_index(drop=True)
    print("\n[검색 결과]")
    print(result_frame.to_string(index=False))
    if send_alert:
        send_telegram(_format_alert(end_date, result_frame), config)
    return result_frame


def _report_no_results(
    end_date: str, config: ScannerConfig, send_alert: bool
) -> pd.DataFrame:
    message = f"[민호 놀이터] [{end_date}] 조건에 맞는 수급·눌림목 종목이 없습니다."
    print(f"\n{message}")
    if send_alert:
        send_telegram(message, config)
    return pd.DataFrame()


def _format_alert(end_date: str, results: pd.DataFrame) -> str:
    lines = [
        f"[민호 놀이터] [{end_date}] 국내 수급·눌림목 스윙 후보 ({len(results)}건)"
    ]
    for _, row in results.iterrows():
        lines.append(
            f"\n{row['종목명']} ({row['티커']})\n"
            f"현재가: {row['현재가']:,}원 | RSI: {row['RSI14']}\n"
            f"5일 수급: 외인 {row['외인(억)']:+}억 / 기관 {row['기관(억)']:+}억\n"
            f"참고 손절가(-2ATR): {row['추천손절(-2ATR)']:,}원 | "
            f"참고 목표가(+3ATR): {row['1차익절(+3ATR)']:,}원"
        )
    return "\n".join(lines)


def _parse_date(value: str) -> str:
    try:
        datetime.strptime(value, "%Y%m%d")
    except ValueError as exc:
        raise argparse.ArgumentTypeError("날짜는 YYYYMMDD 형식이어야 합니다.") from exc
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="PyKRX로 국내 주식 수급·눌림목 후보를 찾습니다. 주문은 실행하지 않습니다."
    )
    parser.add_argument("--date", type=_parse_date, help="기준일 (YYYYMMDD, 생략하면 최근 영업일)")
    parser.add_argument("--no-telegram", action="store_true", help="텔레그램 알림 전송 안 함")
    parser.add_argument("--verbose", action="store_true", help="상세 로그 표시")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    try:
        config = ScannerConfig.from_environment()
        if args.no_telegram:
            config = replace(config, telegram_token="", telegram_chat_id="")
        run_scanner(config=config, end_date=args.date, send_alert=not args.no_telegram)
    except (ValueError, RuntimeError, requests.RequestException) as exc:
        LOGGER.error("스캐너 실행 실패: %s", exc)
        return 1
    except Exception:
        LOGGER.exception("예상하지 못한 오류로 스캐너가 종료되었습니다.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
