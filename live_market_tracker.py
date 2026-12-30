"""Real-time market tracking, multi-timeframe OHLCV loader, and live symbol resolver.

Provides:
1. Live mark-to-market price quotes for Korean (Naver), US (yfinance), and Upbit crypto bots.
2. Universal Korean/English/ticker stock search with Naver Stock live autocomplete.
3. Multi-timeframe OHLCV loading (15m, 1h, 4h, 1d, 1w) across KR/US/Upbit with live KRX sync.
4. Pure-data live ticker ribbon items for a zero-iframe, zero-overlap top ticker bar.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
import logging
import re
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from kr_fast_scanner import KR_LEADER_UNIVERSE
from us_stock_scanner import US_SCAN_UNIVERSE

LOGGER = logging.getLogger(__name__)
KST = ZoneInfo("Asia/Seoul")

NAVER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://m.stock.naver.com/",
}
UPBIT_HEADERS = {"Accept": "application/json"}

NAVER_AC_URL = "https://ac.stock.naver.com/ac"
NAVER_STOCK_BASIC_URL = "https://m.stock.naver.com/api/stock/{code}/basic"
NAVER_INDEX_BASIC_URL = "https://m.stock.naver.com/api/index/{market}/basic"
UPBIT_TICKER_URL = "https://api.upbit.com/v1/ticker"
UPBIT_CANDLE_BASE = "https://api.upbit.com/v1/candles"

KNOWN_COIN_ALIASES: dict[str, tuple[str, str]] = {
    "BTC": ("BTC", "비트코인"),
    "비트코인": ("BTC", "비트코인"),
    "ETH": ("ETH", "이더리움"),
    "이더리움": ("ETH", "이더리움"),
    "SOL": ("SOL", "솔라나"),
    "솔라나": ("SOL", "솔라나"),
    "XRP": ("XRP", "리플"),
    "리플": ("XRP", "리플"),
    "DOGE": ("DOGE", "도지코인"),
    "도지": ("DOGE", "도지코인"),
    "도지코인": ("DOGE", "도지코인"),
    "ADA": ("ADA", "에이다"),
    "에이다": ("ADA", "에이다"),
    "SUI": ("SUI", "수이"),
    "수이": ("SUI", "수이"),
    "AVAX": ("AVAX", "아발란체"),
    "LINK": ("LINK", "체인링크"),
    "SHIB": ("SHIB", "시바이누"),
}

HANGUL_RE = re.compile(r"[가-힣ㄱ-ㅎㅏ-ㅣ]")
ASCII_TICKER_RE = re.compile(r"^[A-Z0-9][A-Z0-9.\-]{0,11}$")


@dataclass(frozen=True)
class LiveQuote:
    symbol: str
    price: float
    change_pct: float | None = None
    market_status: str = "LIVE"
    fetched_at: str = ""


@dataclass(frozen=True)
class TickerRibbonItem:
    label: str
    price_text: str
    change_pct: float | None = None


def _parse_float(raw: Any) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if val == val else None
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip().replace(",", "").replace("+", "").replace("%", "")
    if not cleaned or cleaned in {"-", "--", "N/A"}:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _naver_autocomplete(
    query: str,
    *,
    session: Any = requests,
    timeout: float = 4.0,
) -> dict[str, str] | None:
    try:
        resp = session.get(
            NAVER_AC_URL,
            params={"q": query, "target": "stock,etf,index"},
            headers=NAVER_HEADERS,
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:
        LOGGER.warning("네이버 종목 자동완성 조회 실패(%s): %s", query, exc)
        return None

    items = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(items, list) or not items:
        return None

    # Prefer exact name/code match first, then Korean stock/ETF, then US stock/ETF
    cleaned_lower = query.strip().lower()
    stock_items = [
        item for item in items
        if isinstance(item, dict) and item.get("category") in {"stock", "etf"}
    ]
    if not stock_items:
        return None

    chosen = None
    for item in stock_items:
        name = str(item.get("name") or "").strip().lower()
        code = str(item.get("code") or "").strip().lower()
        if cleaned_lower in {name, code}:
            chosen = item
            break
    if chosen is None:
        chosen = stock_items[0]

    code = str(chosen.get("code") or "").strip()
    name = str(chosen.get("name") or code).strip()
    type_code = str(chosen.get("typeCode") or "").strip().upper()
    nation_code = str(chosen.get("nationCode") or "").strip().upper()
    if not code:
        return None

    if nation_code == "KOR" or type_code in {"KOSPI", "KOSDAQ", "KONEX"}:
        suffix = ".KQ" if type_code == "KOSDAQ" else ".KS"
        padded = code.zfill(6) if code.isdigit() else code
        return {
            "tv": f"KRX:{padded}",
            "data": f"{padded}{suffix}",
            "code": padded,
            "name": name,
            "currency": "KRW",
        }

    exchange_map = {
        "NASDAQ": "NASDAQ",
        "NYSE": "NYSE",
        "AMEX": "AMEX",
        "NAS": "NASDAQ",
        "NYS": "NYSE",
        "AMS": "AMEX",
    }
    tv_exchange = exchange_map.get(type_code, "NASDAQ")
    clean_code = code.upper()
    return {
        "tv": f"{tv_exchange}:{clean_code}",
        "data": clean_code,
        "code": clean_code,
        "name": name,
        "currency": "USD",
    }


def search_symbol_live(
    query: str,
    local_watchlist: dict[str, tuple[dict[str, str], ...]] | None = None,
    *,
    session: Any = requests,
    allow_network: bool = True,
) -> dict[str, str] | None:
    """Resolve Korean names, US names, crypto aliases, or tickers without invalid symbols."""
    cleaned = query.strip()
    if not cleaned:
        return None
    upper = cleaned.upper()

    # 1. Exact or Korean-name match in curated watchlist
    if local_watchlist:
        for items in local_watchlist.values():
            for item in items:
                if upper in {item["tv"].upper(), item["code"].upper(), item["data"].upper()}:
                    return dict(item)
        for items in local_watchlist.values():
            for item in items:
                if cleaned == item["name"] or (len(cleaned) >= 2 and cleaned in item["name"]):
                    return dict(item)

    # 2. Crypto aliases (English or Korean)
    coin_hit = KNOWN_COIN_ALIASES.get(upper) or KNOWN_COIN_ALIASES.get(cleaned)
    if coin_hit is not None:
        coin_code, coin_name = coin_hit
        return {
            "tv": f"UPBIT:{coin_code}KRW",
            "data": f"KRW-{coin_code}",
            "code": coin_code,
            "name": f"{coin_name} (업비트)",
            "currency": "KRW",
        }

    # 3. Explicit exchange-prefixed formats
    if ":" in upper:
        exchange, sym = upper.split(":", 1)
        if not sym or HANGUL_RE.search(sym):
            return None
        if exchange == "UPBIT":
            coin = sym.removesuffix("KRW")
            return {"tv": upper, "data": f"KRW-{coin}", "code": coin, "name": f"{coin} (업비트)", "currency": "KRW"}
        if exchange == "KRX":
            padded = sym.zfill(6) if sym.isdigit() else sym
            return {"tv": f"KRX:{padded}", "data": f"{padded}.KS", "code": padded, "name": f"KRX {padded}", "currency": "KRW"}
        return {"tv": upper, "data": sym, "code": sym, "name": upper, "currency": "USD"}

    if upper.startswith("KRW-"):
        coin = upper.split("-", 1)[1]
        if not coin or HANGUL_RE.search(coin):
            return None
        return {"tv": f"UPBIT:{coin}KRW", "data": upper, "code": coin, "name": f"{coin} (업비트)", "currency": "KRW"}

    # 4. Built-in 30 Korean leaders + 40 US leaders (fast offline resolution)
    for code, yf_sym, kr_name, _sector in KR_LEADER_UNIVERSE:
        if upper in {code, yf_sym.upper()} or cleaned == kr_name or (len(cleaned) >= 2 and cleaned in kr_name):
            return {
                "tv": f"KRX:{code}",
                "data": yf_sym,
                "code": code,
                "name": kr_name,
                "currency": "KRW",
            }
    for us_ticker, us_name, _sector in US_SCAN_UNIVERSE:
        if upper == us_ticker.upper() or cleaned == us_name or (len(cleaned) >= 2 and cleaned in us_name):
            return {
                "tv": us_ticker.upper(),
                "data": us_ticker.upper(),
                "code": us_ticker.upper(),
                "name": us_name,
                "currency": "USD",
            }

    # 5. 6-digit KRX stock code
    if upper.isdigit() and len(upper) == 6:
        if allow_network:
            ac_hit = _naver_autocomplete(upper, session=session)
            if ac_hit is not None:
                return ac_hit
        return {"tv": f"KRX:{upper}", "data": f"{upper}.KS", "code": upper, "name": f"KRX {upper}", "currency": "KRW"}

    # 6. Live Naver Stock autocomplete for ANY Korean or global stock name
    if allow_network:
        ac_hit = _naver_autocomplete(cleaned, session=session)
        if ac_hit is not None:
            return ac_hit

    # 7. Never pass unresolved Korean text to TradingView!
    if HANGUL_RE.search(cleaned):
        return None

    # 8. Pure ASCII US ticker fallback (e.g. AMD, SOXL, TQQQ)
    if ASCII_TICKER_RE.match(upper):
        return {"tv": upper, "data": upper, "code": upper, "name": f"{upper} (US)", "currency": "USD"}

    return None


def _fetch_krx_live_quote(code: str, session: Any = requests, timeout: float = 4.0) -> LiveQuote | None:
    clean = code.strip().upper().replace("KRX:", "").replace(".KS", "").replace(".KQ", "").zfill(6)
    try:
        if session is requests:
            from kiwoom_market import market, number
            r = market().kr_snapshots([clean])[clean]
            price = number(r["cur_prc"])
            if not price:
                return None
            return LiveQuote(symbol=clean,price=price,change_pct=number(r["flu_rt"],True),
                market_status="키움",fetched_at=r["dt"]+" "+r["cntr_tm"])
        resp = session.get(
            NAVER_STOCK_BASIC_URL.format(code=clean),
            headers=NAVER_HEADERS,
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:
        LOGGER.warning("KRX 실시간 시세 조회 실패(%s): %s", clean, exc)
        return None

    price = _parse_float(payload.get("closePrice"))
    if price is None or price <= 0:
        return None
    change_pct = _parse_float(payload.get("fluctuationsRatio"))
    status = str(payload.get("marketStatus") or "LIVE").upper()
    return LiveQuote(
        symbol=clean,
        price=price,
        change_pct=change_pct,
        market_status=status,
        fetched_at=datetime.now(KST).strftime("%H:%M:%S"),
    )


def _fetch_us_live_quote(ticker: str) -> LiveQuote | None:
    if not ticker.startswith("^") and "=" not in ticker:
        from kiwoom_market import market,number
        try:
            r = market().us_snapshot(ticker)
            return LiveQuote(symbol=ticker,price=number(r["cur_prc"]),change_pct=number(r["flu_rt"],True),
                        market_status="키움",fetched_at=r["dt"]+" "+r["bid_tm"]+" ET")
        except Exception as exc:
            LOGGER.warning("Kiwoom US display quote unavailable %s (%s)",ticker,type(exc).__name__)
            return None
    import yfinance as yf

    clean = ticker.strip().upper()
    try:
        t = yf.Ticker(clean)
        price: float | None = None
        prev_close: float | None = None
        try:
            fi = t.fast_info
            lp = getattr(fi, "last_price", None)
            pc = getattr(fi, "previous_close", None)
            if lp is not None and float(lp) > 0:
                price = float(lp)
            if pc is not None and float(pc) > 0:
                prev_close = float(pc)
        except Exception:
            pass

        if price is None:
            hist = t.history(period="5d", interval="1d", auto_adjust=False)
            if hist is not None and not hist.empty and "Close" in hist.columns:
                closes = pd.to_numeric(hist["Close"], errors="coerce").dropna()
                if not closes.empty:
                    price = float(closes.iloc[-1])
                    if len(closes) >= 2:
                        prev_close = float(closes.iloc[-2])

        if price is None or price <= 0:
            return None
        change_pct = ((price / prev_close - 1.0) * 100.0) if (prev_close and prev_close > 0) else None
        return LiveQuote(
            symbol=clean,
            price=round(price, 4),
            change_pct=round(change_pct, 2) if change_pct is not None else None,
            market_status="LIVE",
            fetched_at=datetime.now(KST).strftime("%H:%M:%S"),
        )
    except Exception as exc:
        LOGGER.warning("미국주식 실시간 시세 조회 실패(%s): %s", clean, exc)
        return None


def fetch_live_bot_prices(
    chart_exchange: str,
    tickers: list[str],
    *,
    session: Any = requests,
    timeout: float = 5.0,
) -> dict[str, LiveQuote]:
    """Fetch real-time mark-to-market quotes for held positions of KRX, US, or Upbit bots."""
    unique = [t for t in dict.fromkeys(str(x).strip() for x in tickers) if t]
    if not unique:
        return {}

    exchange = chart_exchange.upper()
    now_str = datetime.now(KST).strftime("%H:%M:%S")
    quotes: dict[str, LiveQuote] = {}

    if exchange == "UPBIT":
        try:
            resp = session.get(
                UPBIT_TICKER_URL,
                params={"markets": ",".join(unique)},
                headers=UPBIT_HEADERS,
                timeout=timeout,
            )
            resp.raise_for_status()
            rows = resp.json()
            if isinstance(rows, list):
                for row in rows:
                    market = str(row.get("market") or "")
                    price = _parse_float(row.get("trade_price"))
                    rate = _parse_float(row.get("signed_change_rate"))
                    if market and price and price > 0:
                        quotes[market] = LiveQuote(
                            symbol=market,
                            price=price,
                            change_pct=round(rate * 100.0, 2) if rate is not None else None,
                            market_status="24H LIVE",
                            fetched_at=now_str,
                        )
        except Exception as exc:
            LOGGER.warning("업비트 실시간 시세 조회 실패: %s", exc)
        return quotes

    if exchange == "KRX":
        with ThreadPoolExecutor(max_workers=min(6, len(unique))) as pool:
            futures = {t: pool.submit(_fetch_krx_live_quote, t, session, timeout) for t in unique}
            for t, fut in futures.items():
                try:
                    q = fut.result()
                    if q is not None:
                        quotes[t] = q
                except Exception:
                    continue
        return quotes

    # US market
    with ThreadPoolExecutor(max_workers=min(6, len(unique))) as pool:
        futures = {t: pool.submit(_fetch_us_live_quote, t) for t in unique}
        for t, fut in futures.items():
            try:
                q = fut.result()
                if q is not None:
                    quotes[t] = q
            except Exception:
                continue
    return quotes


def _normalize_yf_ohlcv(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame()
    df = frame.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [str(c[0]).lower() for c in df.columns]
    else:
        df.columns = [str(c).lower() for c in df.columns]
    needed = ["open", "high", "low", "close", "volume"]
    if not all(col in df.columns for col in needed):
        return pd.DataFrame()
    df = df[needed].dropna(subset=["open", "high", "low", "close"])
    if isinstance(df.index, pd.DatetimeIndex) and df.index.tz is not None:
        df.index = df.index.tz_convert(KST).tz_localize(None)
    return df.sort_index()


def fetch_live_ohlcv(
    data_symbol: str,
    timeframe: str = "일봉",
    *,
    session: Any = requests,
) -> pd.DataFrame:
    """Load real OHLCV candles for 15분 / 1시간 / 4시간 / 일봉 / 주봉 across Upbit, KRX, and US."""
    sym = data_symbol.strip()

    if session is requests and timeframe in {"일봉","주봉"} and not sym.startswith("KRW-"):
        from kiwoom_market import market
        if sym.endswith((".KS",".KQ")) or sym.isdigit():
            f = market().kr_daily(sym.split(".")[0],datetime.now(KST).strftime("%Y%m%d"),live=True)
        elif not sym.startswith("^") and "=" not in sym:
            f = market().us_daily(sym,"1y")
        else:
            f = None
        if f is not None:
            if timeframe=="주봉":
                return f.resample("W-FRI").agg(dict(open="first",high="max",low="min",close="last",volume="sum")).dropna()
            return f

    # 1. Upbit crypto candles (exact native timeframes!)
    if sym.upper().startswith("KRW-"):
        endpoint_map = {
            "15분": ("minutes/15", 200),
            "1시간": ("minutes/60", 200),
            "4시간": ("minutes/240", 200),
            "일봉": ("days", 160),
            "주봉": ("weeks", 140),
        }
        ep, count = endpoint_map.get(timeframe, ("days", 160))
        resp = session.get(
            f"{UPBIT_CANDLE_BASE}/{ep}",
            params={"market": sym.upper(), "count": count},
            headers=UPBIT_HEADERS,
            timeout=8.0,
        )
        resp.raise_for_status()
        rows = resp.json()
        if not isinstance(rows, list) or not rows:
            raise RuntimeError(f"{sym} {timeframe} 캔들 데이터가 비어 있습니다.")
        records = []
        for row in reversed(rows):
            dt_str = str(row.get("candle_date_time_kst") or "")
            records.append(
                {
                    "date": pd.to_datetime(dt_str),
                    "open": float(row["opening_price"]),
                    "high": float(row["high_price"]),
                    "low": float(row["low_price"]),
                    "close": float(row["trade_price"]),
                    "volume": float(row["candle_acc_trade_volume"]),
                }
            )
        return pd.DataFrame(records).set_index("date").sort_index()

    # 2. KRX or US stocks via yfinance
    import yfinance as yf

    yf_plan = {
        "15분": ("1mo", "15m", False),
        "1시간": ("3mo", "60m", False),
        "4시간": ("6mo", "60m", True),
        "일봉": ("6mo", "1d", False),
        "주봉": ("3y", "1wk", False),
    }
    period, interval, resample_4h = yf_plan.get(timeframe, ("6mo", "1d", False))

    candidates = [sym]
    if sym.endswith(".KS"):
        candidates.append(sym[:-3] + ".KQ")
    elif sym.endswith(".KQ"):
        candidates.append(sym[:-3] + ".KS")

    df = pd.DataFrame()
    used_sym = sym
    for cand in candidates:
        try:
            raw = yf.Ticker(cand).history(period=period, interval=interval, auto_adjust=False)
            norm = _normalize_yf_ohlcv(raw)
            if len(norm) >= 20:
                df = norm
                used_sym = cand
                break
        except Exception as exc:
            LOGGER.warning("yfinance %s(%s) 조회 실패: %s", cand, timeframe, exc)

    if df.empty:
        # Fallback to daily if intraday unavailable for a sparse ticker
        if timeframe != "일봉":
            raise RuntimeError(f"{sym} {timeframe} 봉이 부족합니다. 일봉을 선택하세요.")
        raise RuntimeError(f"{sym} 시세 데이터를 불러오지 못했습니다.")

    if resample_4h:
        df = (
            df.resample("4h")
            .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
            .dropna(subset=["open", "high", "low", "close"])
        )

    # Keep live quote labels separate. Mixing a current tick into a previous or
    # completed candle distorts the swing signal and its risk levels.
    return df


def fetch_live_ticker_ribbon(
    *,
    session: Any = requests,
    timeout: float = 4.0,
) -> list[TickerRibbonItem]:
    """Fetch a compact, fast set of live KR/US/Crypto quotes for the zero-iframe top ribbon."""

    def _fetch_naver_index(market: str, label: str) -> TickerRibbonItem | None:
        try:
            r = session.get(NAVER_INDEX_BASIC_URL.format(market=market), headers=NAVER_HEADERS, timeout=timeout)
            r.raise_for_status()
            d = r.json()
            p = _parse_float(d.get("closePrice"))
            c = _parse_float(d.get("fluctuationsRatio"))
            if p is None:
                return None
            return TickerRibbonItem(label=label, price_text=f"{p:,.2f}", change_pct=c)
        except Exception:
            return None

    def _fetch_kr_stock(code: str, label: str) -> TickerRibbonItem | None:
        q = _fetch_krx_live_quote(code, session=session, timeout=timeout)
        if q is None:
            return None
        return TickerRibbonItem(label=label, price_text=f"₩{q.price:,.0f}", change_pct=q.change_pct)

    def _fetch_upbit_coins() -> list[TickerRibbonItem]:
        quotes = fetch_live_bot_prices("UPBIT", ["KRW-BTC", "KRW-ETH", "KRW-SOL"], session=session, timeout=timeout)
        out = []
        for market, label in (("KRW-BTC", "BTC/KRW"), ("KRW-ETH", "ETH/KRW"), ("KRW-SOL", "SOL/KRW")):
            q = quotes.get(market)
            if q is not None:
                out.append(TickerRibbonItem(label=label, price_text=f"₩{q.price:,.0f}", change_pct=q.change_pct))
        return out

    def _fetch_us_item(ticker: str, label: str, prefix: str = "$", decimals: int = 2) -> TickerRibbonItem | None:
        q = _fetch_us_live_quote(ticker)
        if q is None:
            return None
        fmt = f"{prefix}{q.price:,.{decimals}f}"
        return TickerRibbonItem(label=label, price_text=fmt, change_pct=q.change_pct)

    items: list[TickerRibbonItem] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        f_kospi = pool.submit(_fetch_naver_index, "KOSPI", "KOSPI")
        f_kosdaq = pool.submit(_fetch_naver_index, "KOSDAQ", "KOSDAQ")
        f_samsung = pool.submit(_fetch_kr_stock, "005930", "삼성전자")
        f_hynix = pool.submit(_fetch_kr_stock, "000660", "SK하이닉스")
        f_coins = pool.submit(_fetch_upbit_coins)
        f_nvda = pool.submit(_fetch_us_item, "NVDA", "NVDA")
        f_tsla = pool.submit(_fetch_us_item, "TSLA", "TSLA")
        f_spx = pool.submit(_fetch_us_item, "^GSPC", "S&P 500", "", 1)
        f_ndx = pool.submit(_fetch_us_item, "^IXIC", "NASDAQ", "", 1)
        f_fx = pool.submit(_fetch_us_item, "KRW=X", "USD/KRW", "₩", 1)

        for fut in (f_kospi, f_kosdaq, f_samsung, f_hynix, f_nvda, f_tsla, f_spx, f_ndx, f_fx):
            try:
                res = fut.result()
                if res is not None:
                    items.append(res)
            except Exception:
                continue
        try:
            items.extend(f_coins.result())
        except Exception:
            pass

    return items


def get_market_session_badges(as_of: datetime | None = None) -> list[tuple[str, bool]]:
    """Return compact live market session status labels for KR, US, and 24/7 Crypto."""
    from datetime import time as dtime

    ny_tz = ZoneInfo("America/New_York")
    now_kst = (as_of.astimezone(KST) if (as_of and as_of.tzinfo) else (as_of.replace(tzinfo=KST) if as_of else datetime.now(KST)))
    now_ny = now_kst.astimezone(ny_tz)

    kr_open = now_kst.weekday() < 5 and dtime(9, 0) <= now_kst.time() <= dtime(15, 30)
    us_open = now_ny.weekday() < 5 and dtime(9, 30) <= now_ny.time() <= dtime(16, 0)
    return [
        ("KRX 장중" if kr_open else "KRX 마감", kr_open),
        ("US 장중" if us_open else "US 마감", us_open),
        ("코인 24H", True),
    ]


def fetch_sector_heatmap_data(
    market: str = "US",
    *,
    session: Any = requests,
    timeout: float = 4.5,
) -> pd.DataFrame:
    """Fetch live sector treemap data for 40 US leaders or 30 Korean leaders (zero-iframe)."""
    rows: list[dict[str, Any]] = []
    mkt = market.upper()

    if mkt == "KR":
        tier_weights = {
            "005930": 10.0,
            "000660": 8.0,
            "373220": 6.0,
            "207940": 5.5,
            "005380": 5.5,
            "000270": 4.8,
            "068270": 4.5,
            "105560": 4.5,
            "035420": 4.5,
            "012450": 4.2,
        }
        codes = [item[0] for item in KR_LEADER_UNIVERSE]
        quotes = fetch_live_bot_prices("KRX", codes, session=session, timeout=timeout)
        for code, _yf, name, sector in KR_LEADER_UNIVERSE:
            q = quotes.get(code)
            if q is None or q.price <= 0:
                continue
            rows.append(
                {
                    "sector": sector,
                    "ticker": code,
                    "name": name,
                    "price": q.price,
                    "change_pct": round(float(q.change_pct or 0.0), 2),
                    "weight": tier_weights.get(code, 2.8),
                }
            )
        return pd.DataFrame(rows)

    # US 40 leaders in a single fast batch download
    import yfinance as yf

    tier_weights_us = {
        "NVDA": 10.0,
        "AAPL": 9.8,
        "MSFT": 9.5,
        "AMZN": 8.2,
        "GOOGL": 8.0,
        "META": 7.4,
        "AVGO": 6.8,
        "TSLA": 6.5,
        "LLY": 5.8,
        "JPM": 5.4,
        "V": 5.0,
        "WMT": 5.0,
        "NFLX": 4.6,
        "PLTR": 4.4,
    }
    tickers = [item[0] for item in US_SCAN_UNIVERSE]
    try:
        raw = yf.download(
            " ".join(tickers),
            period="5d",
            interval="1d",
            progress=False,
            group_by="ticker",
            auto_adjust=False,
            threads=True,
        )
    except Exception as exc:
        LOGGER.warning("US 섹터 히트맵 배치 조회 실패: %s", exc)
        return pd.DataFrame()

    if raw is None or raw.empty:
        return pd.DataFrame()

    for ticker, name, sector in US_SCAN_UNIVERSE:
        try:
            sub = raw[ticker] if isinstance(raw.columns, pd.MultiIndex) and ticker in raw.columns.get_level_values(0) else raw
            closes = pd.to_numeric(sub["Close"], errors="coerce").dropna()
            if len(closes) < 2:
                continue
            last_p = float(closes.iloc[-1])
            prev_p = float(closes.iloc[-2])
            if last_p <= 0 or prev_p <= 0:
                continue
            chg = (last_p / prev_p - 1.0) * 100.0
            rows.append(
                {
                    "sector": sector,
                    "ticker": ticker,
                    "name": name,
                    "price": round(last_p, 2),
                    "change_pct": round(chg, 2),
                    "weight": tier_weights_us.get(ticker, 3.0),
                }
            )
        except Exception:
            continue
    return pd.DataFrame(rows)

