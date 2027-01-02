"""Expanded US universe catalog, liquidity/tradability verification, regime routing, and inverse ETF risk controls.

Combines (deduplicated):
  1. Legacy 30 US leader equities
  2. Latest Nasdaq-100 constituents (103 verified symbols)
  3. Major US index & sector/defensive ETFs (19 liquid ETFs)
  4. 1x / 2x / 3x Inverse ETFs across S&P 500, Nasdaq-100, Dow 30, Russell 2000, and Semiconductors (15 ETFs)

All symbols are tagged with `asset_type`, `leverage`, `underlying_index`, and `risk_group`
so regime filtering, leverage-scaled position sizing, single-index exposure caps, daily-reset
decay guards, and SQLite decision/outcome attribution stay consistent across the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd

# Liquidity & tradability verification thresholds (excludes halted / thinly traded products like DXD, TWM)
MIN_AVG20_DOLLAR_VOLUME_USD = 15_000_000.0
MIN_AVG20_SHARE_VOLUME = 250_000.0
MIN_VALID_PRICE_USD = 3.0
MAX_INVERSE_TOTAL_HOLDINGS = 2
MAX_INVERSE_PER_INDEX = 1

# Intraday Kiwoom screening budget cap per 1-minute cron cycle (keeps 148-symbol universe well under timeout 180s)
US_INTRADAY_SCREEN_LIMIT = 36


@dataclass(frozen=True)
class USInstrument:
    ticker: str
    name: str
    asset_type: str  # "stock" | "etf" | "inverse_etf"
    leverage: int  # 1, -1, -2, -3
    underlying_index: str  # "EQUITY", "SP500", "NDX100", "DOW30", "RUSSELL2000", "SEMI", "SECTOR_*", "BOND", "GOLD"
    risk_group: str
    defensive: bool = False  # Non-equity defensive hedge ETF (e.g., TLT, GLD, XLP, XLU)


@dataclass(frozen=True)
class LeverageRiskProfile:
    leverage: int
    max_weight_nav: float        # Max single-position weight of portfolio NAV
    max_risk_per_trade_nav: float  # Max stop-loss risk as fraction of NAV
    stop_atr_mult: float         # Initial stop distance in ATR multiples
    max_stop_pct: float          # Hard stop-loss cap (%)
    target_atr_mult: float       # Target distance in ATR multiples
    min_rr: float                # Minimum required planned R:R
    max_hold_days: int           # Maximum trading days before mandatory exit/rotation
    est_slippage: float          # Estimated one-way execution slippage
    annual_expense_ratio: float  # Approximate annual fee drag for daily-reset simulation
    allow_in_range: bool         # Whether allowed during choppy/range regime


LEVERAGE_RISK_PROFILES: dict[int, LeverageRiskProfile] = {
    1: LeverageRiskProfile(
        leverage=1,
        max_weight_nav=0.20,
        max_risk_per_trade_nav=0.010,
        stop_atr_mult=2.0,
        max_stop_pct=0.10,
        target_atr_mult=3.0,
        min_rr=1.15,
        max_hold_days=60,
        est_slippage=0.0005,
        annual_expense_ratio=0.001,
        allow_in_range=True,
    ),
    -1: LeverageRiskProfile(
        leverage=-1,
        max_weight_nav=0.12,
        max_risk_per_trade_nav=0.008,
        stop_atr_mult=1.8,
        max_stop_pct=0.045,
        target_atr_mult=2.8,
        min_rr=1.50,
        max_hold_days=7,
        est_slippage=0.0008,
        annual_expense_ratio=0.0090,
        allow_in_range=True,
    ),
    -2: LeverageRiskProfile(
        leverage=-2,
        max_weight_nav=0.07,
        max_risk_per_trade_nav=0.006,
        stop_atr_mult=1.6,
        max_stop_pct=0.065,
        target_atr_mult=2.6,
        min_rr=1.55,
        max_hold_days=4,
        est_slippage=0.0012,
        annual_expense_ratio=0.0095,
        allow_in_range=False,
    ),
    -3: LeverageRiskProfile(
        leverage=-3,
        max_weight_nav=0.045,
        max_risk_per_trade_nav=0.005,
        stop_atr_mult=1.4,
        max_stop_pct=0.080,
        target_atr_mult=2.4,
        min_rr=1.60,
        max_hold_days=3,
        est_slippage=0.0018,
        annual_expense_ratio=0.0095,
        allow_in_range=False,
    ),
}

# 1) Existing 30 US stocks
US_LEGACY_30: tuple[tuple[str, str], ...] = (
    ("NVDA", "엔비디아"),
    ("AAPL", "애플"),
    ("MSFT", "마이크로소프트"),
    ("AMZN", "아마존"),
    ("GOOGL", "알파벳A"),
    ("META", "메타"),
    ("TSLA", "테슬라"),
    ("AVGO", "브로드컴"),
    ("LLY", "일라이릴리"),
    ("JPM", "JP모건"),
    ("V", "비자"),
    ("MA", "마스터카드"),
    ("UNH", "유나이티드헬스"),
    ("XOM", "엑슨모빌"),
    ("COST", "코스트코"),
    ("NFLX", "넷플릭스"),
    ("AMD", "AMD"),
    ("PLTR", "팔란티어"),
    ("ORCL", "오라클"),
    ("CRM", "세일즈포스"),
    ("ADBE", "어도비"),
    ("QCOM", "퀄컴"),
    ("MU", "마이크론"),
    ("CRWD", "크라우드스트라이크"),
    ("PANW", "팔로알토"),
    ("HD", "홈디포"),
    ("WMT", "월마트"),
    ("JNJ", "존슨앤드존슨"),
    ("PG", "프록터앤드갬블"),
    ("BAC", "뱅크오브아메리카"),
)

# 2) Latest Nasdaq-100 constituents (verified listed in Kiwoom US exchange map)
US_NASDAQ100_STOCKS: tuple[tuple[str, str], ...] = (
    ("AAPL", "애플"),
    ("ABNB", "에어비앤비"),
    ("ADBE", "어도비"),
    ("ADI", "아날로그디바이스"),
    ("ADP", "ADP"),
    ("ADSK", "오토데스크"),
    ("AEP", "아메리칸일렉트릭파워"),
    ("ALNY", "앨나일람파마슈티컬스"),
    ("AMAT", "어플라이드머티어리얼즈"),
    ("AMD", "AMD"),
    ("AMGN", "암젠"),
    ("AMZN", "아마존"),
    ("APP", "앱러빈"),
    ("ARM", "ARM홀딩스"),
    ("ASML", "ASML"),
    ("AVGO", "브로드컴"),
    ("AXON", "액손엔터프라이즈"),
    ("AZN", "아스트라제네카"),
    ("BIIB", "바이오젠"),
    ("BKNG", "부킹홀딩스"),
    ("BKR", "베이커휴즈"),
    ("CCEP", "코카콜라유로퍼시픽"),
    ("CDNS", "케이던스디자인"),
    ("CDW", "CDW"),
    ("CEG", "콘스텔레이션에너지"),
    ("CHTR", "차터커뮤니케이션즈"),
    ("CMCSA", "컴캐스트"),
    ("COST", "코스트코"),
    ("CPRT", "코파트"),
    ("CRWD", "크라우드스트라이크"),
    ("CSCO", "시스코"),
    ("CSGP", "코스타그룹"),
    ("CSX", "CSX"),
    ("CTAS", "신타스"),
    ("CTSH", "코그니전트"),
    ("DASH", "도어대시"),
    ("DDOG", "데이터독"),
    ("DXCM", "덱스콤"),
    ("EXC", "엑셀론"),
    ("FANG", "다이아몬드백에너지"),
    ("FAST", "패스널"),
    ("FTNT", "포티넷"),
    ("GEHC", "GE헬스케어"),
    ("GFS", "글로벌파운드리스"),
    ("GILD", "길리어드사이언스"),
    ("GOOG", "알파벳C"),
    ("GOOGL", "알파벳A"),
    ("HON", "허니웰"),
    ("IDXX", "아이덱스래버러토리스"),
    ("INTC", "인텔"),
    ("INTU", "인튜이트"),
    ("ISRG", "인튜이티브서지컬"),
    ("KDP", "큐리그닥터페퍼"),
    ("KHC", "크래프트하인즈"),
    ("KLAC", "KLA"),
    ("LIN", "린데"),
    ("LRCX", "램리서치"),
    ("LULU", "룰루레몬"),
    ("MAR", "메리어트인터내셔널"),
    ("MCHP", "마이크로칩테크놀로지"),
    ("MDB", "몽고DB"),
    ("MDLZ", "몬델리즈"),
    ("MELI", "메르카도리브레"),
    ("META", "메타"),
    ("MNST", "몬스터베버리지"),
    ("MPWR", "모놀리식파워"),
    ("MRVL", "마벨테크놀로지"),
    ("MSFT", "마이크로소프트"),
    ("MSTR", "스트래티지"),
    ("MU", "마이크론"),
    ("NFLX", "넷플릭스"),
    ("NVDA", "엔비디아"),
    ("NXPI", "NXP반도체"),
    ("ODFL", "올드도미니언프레이트"),
    ("ON", "온세미컨덕터"),
    ("ORLY", "오라일리오토모티브"),
    ("PANW", "팔로알토"),
    ("PAYX", "페이첵스"),
    ("PCAR", "파카"),
    ("PDD", "핀둬둬"),
    ("PEP", "펩시코"),
    ("PLTR", "팔란티어"),
    ("PYPL", "페이팔"),
    ("QCOM", "퀄컴"),
    ("REGN", "리제네론"),
    ("ROP", "로퍼테크놀로지스"),
    ("ROST", "로스스토어스"),
    ("SBUX", "스타벅스"),
    ("SHOP", "쇼피파이"),
    ("SNPS", "시놉시스"),
    ("STX", "시게이트"),
    ("TEAM", "아틀라시안"),
    ("TMUS", "T모바일US"),
    ("TSLA", "테슬라"),
    ("TTD", "트레이드데스크"),
    ("TTWO", "테이크투인터랙티브"),
    ("TXN", "텍사스인스트루먼트"),
    ("VRSK", "베리스크"),
    ("VRTX", "버텍스파마"),
    ("WDAY", "워크데이"),
    ("WDC", "웨스턴디지털"),
    ("XEL", "엑셀에너지"),
    ("ZS", "지스케일러"),
)

# 3) Major Index, Sector & Defensive ETFs (19 liquid ETFs verified in Kiwoom)
US_INDEX_SECTOR_ETFS: tuple[USInstrument, ...] = (
    USInstrument("SPY", "S&P500 ETF(SPY)", "etf", 1, "SP500", "IDX_SP500"),
    USInstrument("QQQ", "나스닥100 ETF(QQQ)", "etf", 1, "NDX100", "IDX_NDX100"),
    USInstrument("DIA", "다우30 ETF(DIA)", "etf", 1, "DOW30", "IDX_DOW30"),
    USInstrument("IWM", "러셀2000 ETF(IWM)", "etf", 1, "RUSSELL2000", "IDX_RUT2000"),
    USInstrument("XLK", "미국 기술 섹터 ETF", "etf", 1, "SECTOR_TECH", "SEC_TECH"),
    USInstrument("XLF", "미국 금융 섹터 ETF", "etf", 1, "SECTOR_FIN", "SEC_FIN"),
    USInstrument("XLE", "미국 에너지 섹터 ETF", "etf", 1, "SECTOR_ENERGY", "SEC_ENERGY"),
    USInstrument("XLV", "미국 헬스케어 섹터 ETF", "etf", 1, "SECTOR_HEALTH", "SEC_HEALTH", defensive=True),
    USInstrument("XLI", "미국 산업재 섹터 ETF", "etf", 1, "SECTOR_IND", "SEC_IND"),
    USInstrument("XLY", "미국 경기소비재 ETF", "etf", 1, "SECTOR_CONS_D", "SEC_CONS_D"),
    USInstrument("XLP", "미국 필수소비재 ETF", "etf", 1, "SECTOR_CONS_S", "SEC_DEFENSIVE", defensive=True),
    USInstrument("XLU", "미국 유틸리티 ETF", "etf", 1, "SECTOR_UTIL", "SEC_DEFENSIVE", defensive=True),
    USInstrument("XLB", "미국 소재 섹터 ETF", "etf", 1, "SECTOR_MAT", "SEC_MAT"),
    USInstrument("XLC", "미국 커뮤니케이션 ETF", "etf", 1, "SECTOR_COMM", "SEC_COMM"),
    USInstrument("XLRE", "미국 부동산 섹터 ETF", "etf", 1, "SECTOR_RE", "SEC_RE"),
    USInstrument("SMH", "반도체 ETF(SMH)", "etf", 1, "SEMI", "SEC_SEMI"),
    USInstrument("SOXX", "반도체 ETF(SOXX)", "etf", 1, "SEMI", "SEC_SEMI"),
    USInstrument("TLT", "미국 장기국채 ETF(TLT)", "etf", 1, "BOND", "DEF_BOND", defensive=True),
    USInstrument("GLD", "금 현물 ETF(GLD)", "etf", 1, "GOLD", "DEF_GOLD", defensive=True),
)

# 4) 1x / 2x / 3x Inverse ETFs across S&P 500, Nasdaq-100, Dow 30, Russell 2000 & Semi
# All 15 verified listed in Kiwoom; runtime liquidity gate auto-excludes low-liquidity issues (e.g., DXD, TWM).
US_INVERSE_ETFS: tuple[USInstrument, ...] = (
    # S&P 500 Inverse
    USInstrument("SH", "S&P500 1배 인버스(SH)", "inverse_etf", -1, "SP500", "INV_SP500"),
    USInstrument("SDS", "S&P500 2배 인버스(SDS)", "inverse_etf", -2, "SP500", "INV_SP500"),
    USInstrument("SPXU", "S&P500 3배 인버스(SPXU)", "inverse_etf", -3, "SP500", "INV_SP500"),
    USInstrument("SPXS", "S&P500 3배 인버스(SPXS)", "inverse_etf", -3, "SP500", "INV_SP500"),
    # Nasdaq-100 Inverse
    USInstrument("PSQ", "나스닥100 1배 인버스(PSQ)", "inverse_etf", -1, "NDX100", "INV_NDX100"),
    USInstrument("QID", "나스닥100 2배 인버스(QID)", "inverse_etf", -2, "NDX100", "INV_NDX100"),
    USInstrument("SQQQ", "나스닥100 3배 인버스(SQQQ)", "inverse_etf", -3, "NDX100", "INV_NDX100"),
    # Dow 30 Inverse
    USInstrument("DOG", "다우30 1배 인버스(DOG)", "inverse_etf", -1, "DOW30", "INV_DOW30"),
    USInstrument("DXD", "다우30 2배 인버스(DXD)", "inverse_etf", -2, "DOW30", "INV_DOW30"),
    USInstrument("SDOW", "다우30 3배 인버스(SDOW)", "inverse_etf", -3, "DOW30", "INV_DOW30"),
    # Russell 2000 Inverse
    USInstrument("RWM", "러셀2000 1배 인버스(RWM)", "inverse_etf", -1, "RUSSELL2000", "INV_RUT2000"),
    USInstrument("TWM", "러셀2000 2배 인버스(TWM)", "inverse_etf", -2, "RUSSELL2000", "INV_RUT2000"),
    USInstrument("SRTY", "러셀2000 3배 인버스(SRTY)", "inverse_etf", -3, "RUSSELL2000", "INV_RUT2000"),
    USInstrument("TZA", "러셀2000 3배 인버스(TZA)", "inverse_etf", -3, "RUSSELL2000", "INV_RUT2000"),
    # Semiconductor Inverse
    USInstrument("SOXS", "반도체 3배 인버스(SOXS)", "inverse_etf", -3, "SEMI", "INV_SEMI"),
)


def _equity_risk_group(ticker: str) -> str:
    for basket in (
        "NVDA AMD AVGO MU QCOM AMAT LRCX KLAC ASML ARM MRVL MCHP NXPI ON TXN ADI GFS INTC MPWR",
        "MSFT CRM ADBE ORCL PLTR CRWD PANW FTNT ZS DDOG MDB INTU ADSK CDNS SNPS TEAM WDAY",
        "BAC JPM V MA PYPL",
        "LLY JNJ UNH AMGN GILD REGN VRTX BIIB ISRG DXCM GEHC IDXX ALNY",
        "AMZN HD COST WMT ROST ORLY LULU SBUX MAR ABNB BKNG DASH MELI PDD",
        "META GOOGL GOOG NFLX CMCSA CHTR TMUS TTD TTWO APP",
    ):
        if ticker in basket.split():
            return basket.split()[0]
    return ticker


def build_us_instrument_catalog() -> tuple[tuple[USInstrument, ...], dict[str, USInstrument]]:
    """Build the canonical deduplicated US catalog (legacy 30 + Nasdaq-100 + ETFs + inverse ETFs)."""
    ordered: list[USInstrument] = []
    by_ticker: dict[str, USInstrument] = {}

    def _add(inst: USInstrument) -> None:
        tk = inst.ticker.upper()
        if tk not in by_ticker:
            by_ticker[tk] = inst
            ordered.append(inst)

    for tk, name in US_LEGACY_30:
        _add(USInstrument(tk, name, "stock", 1, "EQUITY", _equity_risk_group(tk)))
    for tk, name in US_NASDAQ100_STOCKS:
        _add(USInstrument(tk, name, "stock", 1, "EQUITY", _equity_risk_group(tk)))
    for inst in US_INDEX_SECTOR_ETFS:
        _add(inst)
    for inst in US_INVERSE_ETFS:
        _add(inst)

    return tuple(ordered), by_ticker


US_INSTRUMENTS, US_INSTRUMENT_MAP = build_us_instrument_catalog()
US_EXPANDED_UNIVERSE: tuple[tuple[str, str], ...] = tuple((i.ticker, i.name) for i in US_INSTRUMENTS)
INVERSE_ETF_TICKERS: frozenset[str] = frozenset(i.ticker for i in US_INVERSE_ETFS)
LONG_ETF_TICKERS: frozenset[str] = frozenset(i.ticker for i in US_INDEX_SECTOR_ETFS)


def get_instrument_meta(ticker: str) -> USInstrument:
    """Return canonical metadata for any US symbol (defaults to 1x equity for unlisted tickers)."""
    tk = str(ticker or "").strip().upper()
    hit = US_INSTRUMENT_MAP.get(tk)
    if hit is not None:
        return hit
    return USInstrument(tk, tk, "stock", 1, "EQUITY", _equity_risk_group(tk))


def get_risk_profile(ticker_or_leverage: str | int) -> LeverageRiskProfile:
    if isinstance(ticker_or_leverage, int) and not isinstance(ticker_or_leverage, bool):
        lev = ticker_or_leverage
    else:
        lev = get_instrument_meta(str(ticker_or_leverage)).leverage
    return LEVERAGE_RISK_PROFILES.get(lev, LEVERAGE_RISK_PROFILES[1])


def is_inverse_etf(ticker: str) -> bool:
    return get_instrument_meta(ticker).asset_type == "inverse_etf"


def check_instrument_tradability(
    ticker: str,
    frame: pd.DataFrame | None,
    *,
    min_avg20_dollar_vol: float = MIN_AVG20_DOLLAR_VOLUME_USD,
    min_avg20_shares: float = MIN_AVG20_SHARE_VOLUME,
    min_price: float = MIN_VALID_PRICE_USD,
) -> tuple[bool, str, dict[str, Any]]:
    """Verify listing bar integrity, non-halted recent volume, and minimum dollar/share liquidity."""
    if frame is None or frame.empty or len(frame) < 20:
        return False, "데이터 부족(일봉 20개 미만)", {}

    tail20 = frame.tail(20)
    closes = pd.to_numeric(tail20["close"], errors="coerce")
    vols = pd.to_numeric(tail20["volume"], errors="coerce")
    if closes.isna().any() or vols.isna().any():
        return False, "시세 결측(NaN)", {}

    last = frame.iloc[-1]
    o, h, l, c, v = (float(last[k]) for k in ("open", "high", "low", "close", "volume"))
    if not all(math.isfinite(x) for x in (o, h, l, c, v)):
        return False, "비정상 가격/거래량", {}
    if c < min_price or not (0 < l <= min(o, c) <= max(o, c) <= h):
        return False, f"가격 기준 미달(${c:.2f})", {"close": c}
    if v <= 0 or (vols.tail(3) <= 0).any():
        return False, "거래정지 또는 최근 거래량 0", {"last_volume": v}

    avg20_vol = float(vols.mean())
    avg20_dv = float((closes * vols).mean())
    metrics = {"avg20_vol": round(avg20_vol, 1), "avg20_dollar_vol": round(avg20_dv, 2), "close": round(c, 4)}
    if avg20_dv < min_avg20_dollar_vol or avg20_vol < min_avg20_shares:
        return (
            False,
            f"저유동성 제외(20일 평균 거래대금 ${avg20_dv / 1e6:.1f}M · 거래량 {avg20_vol / 1e3:.0f}K)",
            metrics,
        )
    return True, "ok", metrics


def classify_us_market_regime(spy_frame: pd.DataFrame | None) -> tuple[str, dict[str, Any]]:
    """Classify US market regime into breakout / pullback / range / weak / crash / unknown."""
    if spy_frame is None or len(spy_frame) < 20:
        return "unknown", {"spy_close": None, "spy_ma20": None, "spy_ma50": None, "spy_below_ma20": False}

    closes = pd.to_numeric(spy_frame["close"], errors="coerce").dropna()
    if len(closes) < 20:
        return "unknown", {"spy_close": None, "spy_ma20": None, "spy_ma50": None, "spy_below_ma20": False}

    c = float(closes.iloc[-1])
    c_prev = float(closes.iloc[-2])
    c_5d = float(closes.iloc[-6]) if len(closes) >= 6 else c_prev
    ma20 = float(closes.tail(20).mean())
    ma50 = float(closes.tail(50).mean()) if len(closes) >= 50 else ma20
    ret_1d = (c / c_prev - 1.0) * 100.0 if c_prev > 0 else 0.0
    ret_5d = (c / c_5d - 1.0) * 100.0 if c_5d > 0 else 0.0
    ret_20d = (c / float(closes.iloc[-21]) - 1.0) * 100.0 if len(closes) >= 21 else 0.0

    # Align identically with swing_lab.regime() thresholds so UI, ranking, and sizing agree 100%
    if len(closes) < 50:
        regime = "breakout" if c > ma20 else "weak"
    elif c / c_prev < 0.96 or c / c_5d < 0.92:
        regime = "crash"
    elif c < ma50 * 0.98 and c < ma20:
        regime = "weak"
    elif c > ma20 > ma50:
        regime = "breakout" if (len(closes) >= 21 and c / float(closes.iloc[-21]) > 1.05) else "pullback"
    else:
        regime = "range"

    return regime, {
        "spy_close": round(c, 4),
        "spy_ma20": round(ma20, 4),
        "spy_ma50": round(ma50, 4),
        "spy_ret_1d_pct": round(ret_1d, 2),
        "spy_ret_5d_pct": round(ret_5d, 2),
        "spy_ret_20d_pct": round(ret_20d, 2),
        "spy_below_ma20": bool(c < ma20),
    }


def is_allowed_in_regime(
    ticker: str,
    regime: str,
    *,
    spy_meta: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    """Return (allowed, rejection_reason) for an instrument under the current US market regime."""
    meta = get_instrument_meta(ticker)
    if regime == "unknown":
        return False, "SPY 시장 국면 미확인"

    if meta.asset_type == "inverse_etf":
        if regime in {"breakout", "pullback"}:
            return False, f"상승장({regime}) 인버스 진입 차단"
        if regime == "range":
            prof = get_risk_profile(meta.leverage)
            if not prof.allow_in_range:
                return False, f"횡보장({regime}) {abs(meta.leverage)}배 레버리지 인버스(변동성 끌림) 차단"
            # Even 1x inverse in range requires SPY strictly below MA20 with negative 5d drift
            smeta = spy_meta or {}
            if not smeta.get("spy_below_ma20") or float(smeta.get("spy_ret_5d_pct") or 0.0) > -1.0:
                return False, "횡보장 하락 모멘텀 미충족(1배 인버스 보류)"
            return True, "ok"
        # weak or crash -> inverse ETFs eligible (still subject to strict technical + volume + Astra checks!)
        return True, "ok"

    # Normal stocks and long ETFs
    if regime == "crash":
        return False, "급락장(crash) 일반 롱 진입 차단"
    if regime == "weak":
        if meta.defensive:
            return True, "ok"
        return False, "약세장(weak) 일반 주식·지수 롱 진입 차단"
    if regime == "range":
        smeta = spy_meta or {}
        if smeta.get("spy_below_ma20") and not meta.defensive:
            return False, "횡보장 SPY 20일선 하회(일반 롱 보류)"
        return True, "ok"
    # breakout or pullback -> normal stocks & long ETFs eligible
    return True, "ok"


def check_inverse_exposure_limits(
    holdings: dict[str, dict[str, Any]],
    candidate_ticker: str,
) -> tuple[bool, str]:
    """Enforce duplicate index exposure caps and forbid simultaneous opposing ETF & inverse ETF on same index."""
    cand = get_instrument_meta(candidate_ticker)

    inverse_count = 0
    for held_tk in holdings:
        held = get_instrument_meta(held_tk)
        if held.asset_type == "inverse_etf":
            inverse_count += 1
        # Prevent contradictory simultaneous long ETF and inverse ETF on the same underlying index
        if (
            cand.underlying_index not in {"EQUITY", ""}
            and held.underlying_index == cand.underlying_index
            and ((cand.leverage < 0 and held.leverage > 0) or (cand.leverage > 0 and held.leverage < 0))
        ):
            return False, f"동일 지수({cand.underlying_index}) 정방향·인버스 동시 보유 차단({held_tk})"
        # Prevent stacking multiple inverse ETFs on the same underlying index (e.g., SQQQ + QID or SPXU + SH)
        if (
            cand.asset_type == "inverse_etf"
            and held.asset_type == "inverse_etf"
            and held.underlying_index == cand.underlying_index
        ):
            return False, f"동일 지수({cand.underlying_index}) 인버스 중복 노출 차단({held_tk} 보유 중)"

    if cand.asset_type == "inverse_etf" and inverse_count >= MAX_INVERSE_TOTAL_HOLDINGS:
        return False, f"전체 인버스 ETF 최대 보유 한도({MAX_INVERSE_TOTAL_HOLDINGS}종목) 도달"

    return True, "ok"


def select_intraday_screen_tickers(
    frames: dict[str, pd.DataFrame],
    holdings: dict[str, Any],
    daily_candidates: pd.DataFrame,
    regime: str,
    spy_meta: dict[str, Any] | None = None,
    *,
    limit: int = US_INTRADAY_SCREEN_LIMIT,
) -> list[str]:
    """Select a bounded, regime-focused shortlist for 1-minute Kiwoom intraday polling.

    Always includes:
      1. Held positions (highest priority for stop-loss/take-profit)
      2. Daily-qualified candidates
      3. All regime-eligible inverse ETFs (in weak/crash/downward-range)
      4. Top regime-eligible stocks/ETFs ranked by dollar liquidity & proximity to MA20
    """
    chosen: list[str] = []
    seen: set[str] = set()

    def _push(tk: str) -> None:
        if tk in frames and tk not in seen:
            seen.add(tk)
            chosen.append(tk)

    for tk in holdings:
        _push(tk)

    if daily_candidates is not None and not daily_candidates.empty and "ticker" in daily_candidates.columns:
        for tk in daily_candidates["ticker"].tolist():
            _push(str(tk))

    scored: list[tuple[int, float, str]] = []
    for tk, df in frames.items():
        if tk in seen or df is None or len(df) < 20:
            continue
        ok_reg, _ = is_allowed_in_regime(tk, regime, spy_meta=spy_meta)
        if not ok_reg:
            continue
        ok_liq, _, liq = check_instrument_tradability(tk, df)
        if not ok_liq:
            continue
        meta = get_instrument_meta(tk)
        # Priority bucket: inverse ETFs in bear/crash first, then index/sector ETFs, then stocks by dollar volume
        if meta.asset_type == "inverse_etf":
            prio = 3
        elif meta.asset_type == "etf":
            prio = 2
        else:
            prio = 1
        scored.append((prio, float(liq.get("avg20_dollar_vol") or 0.0), tk))

    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    for _prio, _dv, tk in scored:
        if len(chosen) >= max(limit, len(holdings) + 10):
            break
        _push(tk)

    return chosen


def simulate_inverse_daily_reset(
    index_daily_returns: list[float] | np.ndarray,
    *,
    leverage: int = -3,
    buy_fee_rate: float = 0.0007,
    sell_fee_rate: float = 0.0007,
    slippage_rate: float | None = None,
    annual_expense_ratio: float | None = None,
) -> dict[str, float]:
    """Simulate daily-reset inverse ETF compounding, volatility decay, fees, and slippage."""
    prof = get_risk_profile(leverage)
    slip = prof.est_slippage if slippage_rate is None else float(slippage_rate)
    er = prof.annual_expense_ratio if annual_expense_ratio is None else float(annual_expense_ratio)
    daily_er = er / 252.0

    idx_val = 1.0
    etf_val = 1.0
    for r in index_daily_returns:
        rf = float(r)
        idx_val *= 1.0 + rf
        daily_etf_r = max(-0.99, leverage * rf - daily_er)
        etf_val *= 1.0 + daily_etf_r

    idx_cum_pct = (idx_val - 1.0) * 100.0
    naive_linear_pct = leverage * idx_cum_pct
    gross_etf_pct = (etf_val - 1.0) * 100.0
    # Apply realistic round-trip commission + slippage
    entry_mult = (1.0 + buy_fee_rate) * (1.0 + slip)
    exit_mult = (1.0 - sell_fee_rate) * (1.0 - slip)
    net_etf_pct = (etf_val * exit_mult / entry_mult - 1.0) * 100.0
    decay_drag_pct = gross_etf_pct - naive_linear_pct
    cost_drag_pct = net_etf_pct - gross_etf_pct

    return {
        "leverage": float(leverage),
        "days": float(len(index_daily_returns)),
        "index_return_pct": round(idx_cum_pct, 4),
        "naive_linear_pct": round(naive_linear_pct, 4),
        "gross_etf_return_pct": round(gross_etf_pct, 4),
        "net_etf_return_pct": round(net_etf_pct, 4),
        "volatility_decay_pct": round(decay_drag_pct, 4),
        "cost_drag_pct": round(cost_drag_pct, 4),
    }
