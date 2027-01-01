"""Official REST broker order adapters for Upbit (Crypto), Kiwoom (Korea & US stocks), and KIS.

All order methods default to safe DRY RUN unless LIVE_TRADING=true and
TRADING_KILL_SWITCH=false, and enforce per-order notional & daily order limits.
"""

from __future__ import annotations

import base64
from datetime import datetime
import hashlib
import hmac
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import requests

LOGGER = logging.getLogger(__name__)

UPBIT_API_BASE = "https://api.upbit.com/v1"
KIWOOM_PAPER_BASE = "https://mockapi.kiwoom.com"
KIWOOM_LIVE_BASE = "https://api.kiwoom.com"
KIS_PAPER_BASE = "https://openapivts.koreainvestment.com:29443"
KIS_LIVE_BASE = "https://openapi.koreainvestment.com:9443"
_KST = ZoneInfo("Asia/Seoul")


def resolve_stock_broker(override: str | None = None) -> str:
    """Resolve active stock broker ('KIWOOM' default, or 'KIS' if explicitly selected)."""
    raw = (override if override is not None else os.getenv("STOCK_BROKER", "kiwoom")).strip().upper()
    if raw in {"KIS", "HANTU", "KOREA_INVESTMENT"}:
        return "KIS"
    return "KIWOOM"


_TRUTHY_VALUES = {"1", "true", "yes", "on"}
_FALSY_VALUES = {"0", "false", "no", "off"}


def _env_bool(name: str, default: bool = False) -> bool:
    """Fail-closed boolean env parser: empty or unrecognized/typo values preserve safe default."""
    raw = os.getenv(name)
    if raw is None:
        return default
    cleaned = raw.strip().lower()
    if not cleaned:
        return default
    if cleaned in _TRUTHY_VALUES:
        return True
    if cleaned in _FALSY_VALUES:
        return False
    return default


def _env_kill_switch(name: str = "TRADING_KILL_SWITCH") -> bool:
    """Fail-closed kill switch: any non-empty value outside explicit falsy set engages kill switch."""
    raw = os.getenv(name)
    if raw is None:
        return False
    cleaned = raw.strip().lower()
    if not cleaned or cleaned in _FALSY_VALUES:
        return False
    return True


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def encode_hs256_jwt(payload: dict[str, Any], secret: str) -> str:
    """Pure-stdlib RFC 7519 HS256 JWT signer for Upbit Open API v1."""
    header = {"alg": "HS256", "typ": "JWT"}
    header_seg = _b64url(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    payload_seg = _b64url(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header_seg}.{payload_seg}".encode("ascii")
    signature = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header_seg}.{payload_seg}.{_b64url(signature)}"


@dataclass(frozen=True)
class RiskGuardConfig:
    live_trading: bool = False
    kill_switch: bool = False
    max_order_krw: float = 200_000.0
    max_order_usd: float = 200.0
    daily_max_orders: int = 5
    scalp_unlimited_daily: bool = False
    daily_max_notional_krw: float = 2_000_000.0
    daily_max_notional_usd: float = 1_000.0
    max_orders_per_10min: int = 12
    max_consecutive_order_errors: int = 3
    require_dashboard_lock_for_live: bool = True

    @classmethod
    def from_environment(cls) -> RiskGuardConfig:
        return cls(
            live_trading=_env_bool("LIVE_TRADING", False),
            kill_switch=_env_kill_switch("TRADING_KILL_SWITCH"),
            max_order_krw=float(os.getenv("MAX_ORDER_KRW", "200000")),
            max_order_usd=float(os.getenv("MAX_ORDER_USD", "200")),
            daily_max_orders=int(os.getenv("DAILY_MAX_ORDER_COUNT", "5")),
            scalp_unlimited_daily=_env_bool("SCALP_UNLIMITED_DAILY_ORDERS", False),
            daily_max_notional_krw=float(os.getenv("DAILY_MAX_NOTIONAL_KRW", "2000000")),
            daily_max_notional_usd=float(os.getenv("DAILY_MAX_NOTIONAL_USD", "1000")),
            max_orders_per_10min=int(os.getenv("MAX_ORDERS_PER_10MIN", "12")),
            max_consecutive_order_errors=int(os.getenv("MAX_CONSECUTIVE_ORDER_ERRORS", "3")),
            require_dashboard_lock_for_live=_env_bool("LIVE_TRADING_REQUIRE_DASHBOARD_LOCK", True),
        )


@dataclass(frozen=True)
class BrokerOrderResponse:
    broker: str
    market: str
    symbol: str
    side: str
    accepted: bool
    dry_run: bool
    paper_account: bool
    order_id: str | None
    message: str
    raw: dict[str, Any] | None = None


class OrderGuard:
    """Enforces kill-switch, per-order notional cap, and daily order count limit."""

    def __init__(self, config: RiskGuardConfig | None = None) -> None:
        self.config = config or RiskGuardConfig.from_environment()
        self.daily_count = 0

    def validate(self, *, notional: float, currency: str) -> tuple[bool, str]:
        if self.config.kill_switch:
            return False, "킬스위치(TRADING_KILL_SWITCH=true)가 활성화되어 모든 주문이 차단되었습니다."
        if notional <= 0:
            return False, "주문 금액은 0보다 커야 합니다."
        if self.config.daily_max_orders > 0 and self.daily_count >= self.config.daily_max_orders:
            return False, f"일일 최대 주문 한도({self.config.daily_max_orders}회)를 초과했습니다."
        cap = self.config.max_order_usd if currency == "USD" else self.config.max_order_krw
        if notional > cap:
            unit = "USD" if currency == "USD" else "원"
            return False, f"1회 최대 주문 한도({cap:,.0f} {unit})를 초과했습니다: 요청 {notional:,.2f} {unit}"
        return True, "OK"


class UpbitBrokerAdapter:
    """Official Upbit Open API v1 client (requires AWS static IP whitelist for live orders)."""

    def __init__(
        self,
        access_key: str | None = None,
        secret_key: str | None = None,
        *,
        guard: OrderGuard | None = None,
        session: Any = requests,
    ) -> None:
        self.access_key = (access_key if access_key is not None else os.getenv("UPBIT_ACCESS_KEY", "")).strip()
        self.secret_key = (secret_key if secret_key is not None else os.getenv("UPBIT_SECRET_KEY", "")).strip()
        self.guard = guard or OrderGuard()
        self.session = session

    @property
    def is_configured(self) -> bool:
        return bool(self.access_key and self.secret_key)

    def _auth_header(self, params: dict[str, Any] | None = None) -> dict[str, str]:
        if not self.is_configured:
            raise RuntimeError("UPBIT_ACCESS_KEY와 UPBIT_SECRET_KEY를 .env에 설정하세요.")
        payload: dict[str, Any] = {
            "access_key": self.access_key,
            "nonce": str(uuid.uuid4()),
        }
        if params:
            query_string = urlencode(params).encode("utf-8")
            payload["query_hash"] = hashlib.sha512(query_string).hexdigest()
            payload["query_hash_alg"] = "SHA512"
        token = encode_hs256_jwt(payload, self.secret_key)
        return {"Authorization": f"Bearer {token}", "Accept": "application/json"}

    def get_accounts(self) -> list[dict[str, Any]]:
        response = self.session.get(
            f"{UPBIT_API_BASE}/accounts",
            headers=self._auth_header(),
            timeout=10,
        )
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, list):
            raise RuntimeError("업비트 잔고 응답 형식이 올바르지 않습니다.")
        return data

    def submit_market_order(
        self,
        *,
        market: str,
        side: str,
        krw_amount: float | None = None,
        volume: float | None = None,
        estimated_price: float | None = None,
    ) -> BrokerOrderResponse:
        side_up = side.strip().upper()
        if side_up not in {"BUY", "SELL"}:
            return BrokerOrderResponse("UPBIT", "CRYPTO", market, side_up, False, True, False, None, "side는 BUY 또는 SELL이어야 합니다.")

        notional = float(krw_amount or 0.0) if side_up == "BUY" else float(volume or 0.0) * float(estimated_price or 1.0)
        ok, reason = self.guard.validate(notional=notional, currency="KRW")
        if not ok:
            return BrokerOrderResponse("UPBIT", "CRYPTO", market, side_up, False, not self.guard.config.live_trading, False, None, reason)

        if side_up == "BUY":
            if not krw_amount or krw_amount < 5_000:
                return BrokerOrderResponse("UPBIT", "CRYPTO", market, side_up, False, True, False, None, "업비트 시장가 매수 최소 금액은 5,000원입니다.")
            body = {"market": market, "side": "bid", "ord_type": "price", "price": f"{krw_amount:.0f}"}
        else:
            if not volume or volume <= 0:
                return BrokerOrderResponse("UPBIT", "CRYPTO", market, side_up, False, True, False, None, "매도 수량(volume)이 필요합니다.")
            body = {"market": market, "side": "ask", "ord_type": "market", "volume": f"{volume:.8f}"}

        if not self.guard.config.live_trading:
            self.guard.daily_count += 1
            return BrokerOrderResponse(
                broker="UPBIT",
                market="CRYPTO",
                symbol=market,
                side=side_up,
                accepted=True,
                dry_run=True,
                paper_account=False,
                order_id=f"DRY-UPBIT-{uuid.uuid4().hex[:8]}",
                message=f"DRY RUN 검증 통과 (LIVE_TRADING=false): {side_up} {market}",
                raw=body,
            )

        if not self.is_configured:
            return BrokerOrderResponse("UPBIT", "CRYPTO", market, side_up, False, False, False, None, "UPBIT_ACCESS_KEY / UPBIT_SECRET_KEY 미설정")

        response = self.session.post(
            f"{UPBIT_API_BASE}/orders",
            headers=self._auth_header(body),
            json=body,
            timeout=10,
        )
        response.raise_for_status()
        payload = response.json()
        self.guard.daily_count += 1
        return BrokerOrderResponse(
            broker="UPBIT",
            market="CRYPTO",
            symbol=market,
            side=side_up,
            accepted=True,
            dry_run=False,
            paper_account=False,
            order_id=str(payload.get("uuid") or ""),
            message=f"업비트 실주문 접수 완료: {side_up} {market}",
            raw=payload,
        )


class KISBrokerAdapter:
    """Official Korea Investment & Securities (KIS) REST API client for Korea & US equities.

    Defaults to VTS paper-trading server (KIS_IS_PAPER=true) and dry-run mode (LIVE_TRADING=false).
    """

    def __init__(
        self,
        app_key: str | None = None,
        app_secret: str | None = None,
        account_no: str | None = None,
        account_prdt_cd: str | None = None,
        *,
        is_paper: bool | None = None,
        guard: OrderGuard | None = None,
        session: Any = requests,
    ) -> None:
        self.app_key = (app_key if app_key is not None else os.getenv("KIS_APP_KEY", "")).strip()
        self.app_secret = (app_secret if app_secret is not None else os.getenv("KIS_APP_SECRET", "")).strip()
        raw_cano = (account_no if account_no is not None else os.getenv("KIS_ACCOUNT_NO", "")).strip().replace("-", "")
        if len(raw_cano) == 10:
            self.cano = raw_cano[:8]
            self.prdt_cd = raw_cano[8:]
        else:
            self.cano = raw_cano[:8]
            self.prdt_cd = (account_prdt_cd if account_prdt_cd is not None else os.getenv("KIS_ACCOUNT_PRDT_CD", "01")).strip() or "01"
        self.is_paper = _env_bool("KIS_IS_PAPER", True) if is_paper is None else is_paper
        self.base_url = KIS_PAPER_BASE if self.is_paper else KIS_LIVE_BASE
        self.guard = guard or OrderGuard()
        self.session = session
        self._access_token: str | None = None
        self._token_expires_at: float = 0.0

    @property
    def is_configured(self) -> bool:
        return bool(self.app_key and self.app_secret and len(self.cano) == 8)

    def get_access_token(self) -> str:
        if self._access_token and time.time() < self._token_expires_at - 60:
            return self._access_token
        if not self.is_configured:
            raise RuntimeError("KIS_APP_KEY, KIS_APP_SECRET, KIS_ACCOUNT_NO(8자리+2자리)를 .env에 설정하세요.")
        response = self.session.post(
            f"{self.base_url}/oauth2/tokenP",
            json={
                "grant_type": "client_credentials",
                "appkey": self.app_key,
                "appsecret": self.app_secret,
            },
            timeout=10,
        )
        response.raise_for_status()
        payload = response.json()
        token = str(payload.get("access_token") or "")
        if not token:
            raise RuntimeError("KIS OAuth 토큰을 발급받지 못했습니다.")
        expires_in = float(payload.get("expires_in", 3600))
        self._access_token = token
        self._token_expires_at = time.time() + expires_in
        return token

    def _headers(self, tr_id: str) -> dict[str, str]:
        return {
            "content-type": "application/json; charset=utf-8",
            "authorization": f"Bearer {self.get_access_token()}",
            "appkey": self.app_key,
            "appsecret": self.app_secret,
            "tr_id": tr_id,
        }

    def get_kr_balance(self) -> dict[str, Any]:
        tr_id = "VTTC8434R" if self.is_paper else "TTTC8434R"
        response = self.session.get(
            f"{self.base_url}/uapi/domestic-stock/v1/trading/inquire-balance",
            headers=self._headers(tr_id),
            params={
                "CANO": self.cano,
                "ACNT_PRDT_CD": self.prdt_cd,
                "AFHR_FLPR_YN": "N",
                "OFL_YN": "",
                "INQR_DVSN": "02",
                "UNPR_DVSN": "01",
                "FUND_STTL_ICLD_YN": "N",
                "FNCG_AMT_AUTO_RDPT_YN": "N",
                "PRCS_DVSN": "00",
                "CTX_AREA_FK100": "",
                "CTX_AREA_NK100": "",
            },
            timeout=10,
        )
        response.raise_for_status()
        return response.json()

    def submit_kr_order(
        self,
        *,
        ticker: str,
        side: str,
        quantity: int,
        price: float = 0.0,
        reference_price: float | None = None,
    ) -> BrokerOrderResponse:
        side_up = side.strip().upper()
        if side_up not in {"BUY", "SELL"}:
            return BrokerOrderResponse("KIS", "KRX", ticker, side_up, False, True, self.is_paper, None, "side는 BUY 또는 SELL이어야 합니다.")
        if quantity < 1:
            return BrokerOrderResponse("KIS", "KRX", ticker, side_up, False, True, self.is_paper, None, "주문 수량은 1주 이상이어야 합니다.")

        est_price = price if price > 0 else float(reference_price or 0.0)
        notional = est_price * quantity if est_price > 0 else float(quantity)
        ok, reason = self.guard.validate(notional=notional, currency="KRW")
        if not ok:
            return BrokerOrderResponse("KIS", "KRX", ticker, side_up, False, not self.guard.config.live_trading, self.is_paper, None, reason)

        tr_id = (
            ("VTTC0802U" if side_up == "BUY" else "VTTC0801U")
            if self.is_paper
            else ("TTTC0802U" if side_up == "BUY" else "TTTC0801U")
        )
        ord_dvsn = "00" if price > 0 else "01"  # 00: 지정가, 01: 시장가
        body = {
            "CANO": self.cano,
            "ACNT_PRDT_CD": self.prdt_cd,
            "PDNO": str(ticker).zfill(6),
            "ORD_DVSN": ord_dvsn,
            "ORD_QTY": str(int(quantity)),
            "ORD_UNPR": str(int(round(price))) if price > 0 else "0",
        }
        if not self.guard.config.live_trading:
            self.guard.daily_count += 1
            env_label = "모의투자(VTS)" if self.is_paper else "실전계좌"
            return BrokerOrderResponse(
                broker="KIS",
                market="KRX",
                symbol=str(ticker).zfill(6),
                side=side_up,
                accepted=True,
                dry_run=True,
                paper_account=self.is_paper,
                order_id=f"DRY-KIS-KR-{uuid.uuid4().hex[:8]}",
                message=f"DRY RUN 검증 통과 ({env_label} · {tr_id}): {side_up} {ticker} {quantity}주",
                raw=body,
            )

        if not self.is_configured:
            return BrokerOrderResponse("KIS", "KRX", ticker, side_up, False, False, self.is_paper, None, "KIS API 키/계좌번호 미설정")

        response = self.session.post(
            f"{self.base_url}/uapi/domestic-stock/v1/trading/order-cash",
            headers=self._headers(tr_id),
            json=body,
            timeout=10,
        )
        response.raise_for_status()
        payload = response.json()
        accepted = str(payload.get("rt_cd", "")) == "0"
        if accepted:
            self.guard.daily_count += 1
        return BrokerOrderResponse(
            broker="KIS",
            market="KRX",
            symbol=str(ticker).zfill(6),
            side=side_up,
            accepted=accepted,
            dry_run=False,
            paper_account=self.is_paper,
            order_id=str((payload.get("output") or {}).get("ODNO") or ""),
            message=str(payload.get("msg1") or "KIS 국내주문 응답 수신"),
            raw=payload,
        )

    def submit_us_order(
        self,
        *,
        ticker: str,
        side: str,
        quantity: int,
        price: float,
        exchange: str = "NASD",
    ) -> BrokerOrderResponse:
        side_up = side.strip().upper()
        symbol = ticker.strip().upper()
        if side_up not in {"BUY", "SELL"}:
            return BrokerOrderResponse("KIS", "US", symbol, side_up, False, True, self.is_paper, None, "side는 BUY 또는 SELL이어야 합니다.")
        if quantity < 1 or price <= 0:
            return BrokerOrderResponse("KIS", "US", symbol, side_up, False, True, self.is_paper, None, "미국주식 주문은 수량(>=1)과 지정가(>0)가 필요합니다.")

        notional = float(quantity) * float(price)
        ok, reason = self.guard.validate(notional=notional, currency="USD")
        if not ok:
            return BrokerOrderResponse("KIS", "US", symbol, side_up, False, not self.guard.config.live_trading, self.is_paper, None, reason)

        tr_id = (
            ("VTTT1002U" if side_up == "BUY" else "VTTT1006U")
            if self.is_paper
            else ("TTTT1002U" if side_up == "BUY" else "TTTT1006U")
        )
        body = {
            "CANO": self.cano,
            "ACNT_PRDT_CD": self.prdt_cd,
            "OVRS_EXCG_CD": exchange.upper(),
            "PDNO": symbol,
            "ORD_QTY": str(int(quantity)),
            "OVRS_ORD_UNPR": f"{price:.2f}",
            "ORD_SVR_DVSN_CD": "0",
            "ORD_DVSN": "00",
        }
        if not self.guard.config.live_trading:
            self.guard.daily_count += 1
            env_label = "모의투자(VTS)" if self.is_paper else "실전계좌"
            return BrokerOrderResponse(
                broker="KIS",
                market="US",
                symbol=symbol,
                side=side_up,
                accepted=True,
                dry_run=True,
                paper_account=self.is_paper,
                order_id=f"DRY-KIS-US-{uuid.uuid4().hex[:8]}",
                message=f"DRY RUN 검증 통과 ({env_label} · {tr_id}): {side_up} {symbol} {quantity}주 @ ${price:.2f}",
                raw=body,
            )

        if not self.is_configured:
            return BrokerOrderResponse("KIS", "US", symbol, side_up, False, False, self.is_paper, None, "KIS API 키/계좌번호 미설정")

        response = self.session.post(
            f"{self.base_url}/uapi/overseas-stock/v1/trading/order",
            headers=self._headers(tr_id),
            json=body,
            timeout=10,
        )
        response.raise_for_status()
        payload = response.json()
        accepted = str(payload.get("rt_cd", "")) == "0"
        if accepted:
            self.guard.daily_count += 1
        return BrokerOrderResponse(
            broker="KIS",
            market="US",
            symbol=symbol,
            side=side_up,
            accepted=accepted,
            dry_run=False,
            paper_account=self.is_paper,
            order_id=str((payload.get("output") or {}).get("ODNO") or ""),
            message=str(payload.get("msg1") or "KIS 미국주문 응답 수신"),
            raw=payload,
        )


class KiwoomBrokerAdapter:
    """Official Kiwoom Securities REST API client (openapi.kiwoom.com) for KR & US equities.

    Runs natively on Linux/AWS (no Windows ActiveX/OCX required).
    Defaults to mock trading server (KIWOOM_IS_PAPER=true, mockapi.kiwoom.com) and
    safe DRY RUN mode (LIVE_TRADING=false).
    """

    _US_EXCHANGE_MAP = {
        "NASD": "ND",
        "NASDAQ": "ND",
        "ND": "ND",
        "NYSE": "NY",
        "NY": "NY",
        "AMEX": "AM",
        "AM": "AM",
    }

    def __init__(
        self,
        app_key: str | None = None,
        app_secret: str | None = None,
        account_no: str | None = None,
        *,
        is_paper: bool | None = None,
        guard: OrderGuard | None = None,
        session: Any = requests,
    ) -> None:
        self.app_key = (app_key if app_key is not None else os.getenv("KIWOOM_APP_KEY", "")).strip()
        env_secret = os.getenv("KIWOOM_APP_SECRET", "") or os.getenv("KIWOOM_SECRET_KEY", "")
        self.app_secret = (app_secret if app_secret is not None else env_secret).strip()
        self.account_no = (
            account_no if account_no is not None else os.getenv("KIWOOM_ACCOUNT_NO", "")
        ).strip().replace("-", "")
        self.is_paper = _env_bool("KIWOOM_IS_PAPER", True) if is_paper is None else is_paper
        self.base_url = KIWOOM_PAPER_BASE if self.is_paper else KIWOOM_LIVE_BASE
        self.guard = guard or OrderGuard()
        self.session = session
        self._access_token: str | None = None
        self._token_expires_at: float = 0.0

    @property
    def is_configured(self) -> bool:
        return bool(self.app_key and self.app_secret)

    def _parse_expires_dt(self, expires_dt: Any) -> float:
        raw = str(expires_dt or "").strip()
        if len(raw) == 14 and raw.isdigit():
            try:
                dt = datetime.strptime(raw, "%Y%m%d%H%M%S").replace(tzinfo=_KST)
                return dt.timestamp()
            except ValueError:
                pass
        return time.time() + 12 * 3600

    def get_access_token(self) -> str:
        """Issue or return cached Kiwoom REST OAuth2 token (api-id: au10001)."""
        if self._access_token and time.time() < self._token_expires_at - 60:
            return self._access_token
        if not self.is_configured:
            raise RuntimeError("KIWOOM_APP_KEY, KIWOOM_APP_SECRET를 .env에 설정하세요.")
        response = self.session.post(
            f"{self.base_url}/oauth2/token",
            headers={
                "content-type": "application/json;charset=UTF-8",
                "api-id": "au10001",
            },
            json={
                "grant_type": "client_credentials",
                "appkey": self.app_key,
                "secretkey": self.app_secret,
            },
            timeout=10,
        )
        response.raise_for_status()
        payload = response.json()
        token = str(payload.get("token") or payload.get("access_token") or "").strip()
        if not token:
            msg = str(payload.get("return_msg") or payload.get("message") or "토큰 응답 비어 있음")
            raise RuntimeError(f"키움 REST OAuth 토큰 발급 실패: {msg}")
        self._access_token = token
        self._token_expires_at = self._parse_expires_dt(payload.get("expires_dt"))
        return token

    def _headers(self, api_id: str) -> dict[str, str]:
        return {
            "content-type": "application/json;charset=UTF-8",
            "authorization": f"Bearer {self.get_access_token()}",
            "api-id": api_id,
        }

    def get_kr_balance(self, *, dmst_stex_tp: str = "KRX") -> dict[str, Any]:
        """Fetch Kiwoom domestic equity account balance (api-id: kt00018)."""
        response = self.session.post(
            f"{self.base_url}/api/dostk/acnt",
            headers=self._headers("kt00018"),
            json={"qry_tp": "1", "dmst_stex_tp": dmst_stex_tp},
            timeout=10,
        )
        response.raise_for_status()
        return response.json()

    def get_us_balance(self) -> dict[str, Any]:
        """Fetch Kiwoom US equity account balance (api-id: ust21070)."""
        body: dict[str, Any] = {"qry_tp": "1"}
        if self.account_no:
            body["acnt_no"] = self.account_no
        response = self.session.post(
            f"{self.base_url}/api/us/acnt",
            headers=self._headers("ust21070"),
            json=body,
            timeout=10,
        )
        response.raise_for_status()
        return response.json()

    def submit_kr_order(
        self,
        *,
        ticker: str,
        side: str,
        quantity: int,
        price: float = 0.0,
        reference_price: float | None = None,
        dmst_stex_tp: str = "KRX",
    ) -> BrokerOrderResponse:
        """Submit domestic equity BUY (kt10000) or SELL (kt10001) order via Kiwoom REST API."""
        side_up = side.strip().upper()
        code = str(ticker).strip().zfill(6)
        if side_up not in {"BUY", "SELL"}:
            return BrokerOrderResponse("KIWOOM", "KRX", code, side_up, False, True, self.is_paper, None, "side는 BUY 또는 SELL이어야 합니다.")
        if quantity < 1:
            return BrokerOrderResponse("KIWOOM", "KRX", code, side_up, False, True, self.is_paper, None, "주문 수량은 1주 이상이어야 합니다.")

        est_price = price if price > 0 else float(reference_price or 0.0)
        notional = est_price * quantity if est_price > 0 else float(quantity)
        ok, reason = self.guard.validate(notional=notional, currency="KRW")
        if not ok:
            return BrokerOrderResponse("KIWOOM", "KRX", code, side_up, False, not self.guard.config.live_trading, self.is_paper, None, reason)

        api_id = "kt10000" if side_up == "BUY" else "kt10001"
        is_limit = price > 0
        body = {
            "dmst_stex_tp": dmst_stex_tp,
            "stk_cd": code,
            "ord_qty": str(int(quantity)),
            "ord_uv": str(int(round(price))) if is_limit else "",
            "trde_tp": "0" if is_limit else "3",  # 0: 지정가, 3: 시장가
            "cond_uv": "",
        }
        if not self.guard.config.live_trading:
            self.guard.daily_count += 1
            env_label = "모의투자(MOCK)" if self.is_paper else "실전계좌"
            return BrokerOrderResponse(
                broker="KIWOOM",
                market="KRX",
                symbol=code,
                side=side_up,
                accepted=True,
                dry_run=True,
                paper_account=self.is_paper,
                order_id=f"DRY-KW-KR-{uuid.uuid4().hex[:8]}",
                message=f"DRY RUN 검증 통과 (키움 {env_label} · {api_id}): {side_up} {code} {quantity}주",
                raw=body,
            )

        if not self.is_configured:
            return BrokerOrderResponse("KIWOOM", "KRX", code, side_up, False, False, self.is_paper, None, "KIWOOM_APP_KEY / KIWOOM_APP_SECRET 미설정")

        response = self.session.post(
            f"{self.base_url}/api/dostk/ordr",
            headers=self._headers(api_id),
            json=body,
            timeout=10,
        )
        response.raise_for_status()
        payload = response.json()
        accepted = str(payload.get("return_code", "")) == "0"
        if accepted:
            self.guard.daily_count += 1
        return BrokerOrderResponse(
            broker="KIWOOM",
            market="KRX",
            symbol=code,
            side=side_up,
            accepted=accepted,
            dry_run=False,
            paper_account=self.is_paper,
            order_id=str(payload.get("ord_no") or ""),
            message=str(payload.get("return_msg") or "키움 국내주문 응답 수신"),
            raw=payload,
        )

    def submit_us_order(
        self,
        *,
        ticker: str,
        side: str,
        quantity: int,
        price: float,
        exchange: str = "NASD",
    ) -> BrokerOrderResponse:
        """Submit US equity BUY (ust20000) or SELL (ust20001) order via Kiwoom REST API."""
        side_up = side.strip().upper()
        symbol = ticker.strip().upper()
        if side_up not in {"BUY", "SELL"}:
            return BrokerOrderResponse("KIWOOM", "US", symbol, side_up, False, True, self.is_paper, None, "side는 BUY 또는 SELL이어야 합니다.")
        if quantity < 1 or price <= 0:
            return BrokerOrderResponse("KIWOOM", "US", symbol, side_up, False, True, self.is_paper, None, "미국주식 주문은 수량(>=1)과 지정가(>0)가 필요합니다.")

        notional = float(quantity) * float(price)
        ok, reason = self.guard.validate(notional=notional, currency="USD")
        if not ok:
            return BrokerOrderResponse("KIWOOM", "US", symbol, side_up, False, not self.guard.config.live_trading, self.is_paper, None, reason)

        api_id = "ust20000" if side_up == "BUY" else "ust20001"
        stex_tp = self._US_EXCHANGE_MAP.get(exchange.strip().upper(), "ND")
        body = {
            "stex_tp": stex_tp,
            "stk_cd": symbol,
            "ord_qty": str(int(quantity)),
            "ord_uv": f"{price:.2f}",
            "trde_tp": "00",  # 00: 지정가
        }
        if not self.guard.config.live_trading:
            self.guard.daily_count += 1
            env_label = "모의투자(MOCK)" if self.is_paper else "실전계좌"
            return BrokerOrderResponse(
                broker="KIWOOM",
                market="US",
                symbol=symbol,
                side=side_up,
                accepted=True,
                dry_run=True,
                paper_account=self.is_paper,
                order_id=f"DRY-KW-US-{uuid.uuid4().hex[:8]}",
                message=f"DRY RUN 검증 통과 (키움 {env_label} · {api_id}): {side_up} {symbol} {quantity}주 @ ${price:.2f}",
                raw=body,
            )

        if not self.is_configured:
            return BrokerOrderResponse("KIWOOM", "US", symbol, side_up, False, False, self.is_paper, None, "KIWOOM_APP_KEY / KIWOOM_APP_SECRET 미설정")

        response = self.session.post(
            f"{self.base_url}/api/us/ordr",
            headers=self._headers(api_id),
            json=body,
            timeout=10,
        )
        response.raise_for_status()
        payload = response.json()
        accepted = str(payload.get("return_code", "")) == "0"
        if accepted:
            self.guard.daily_count += 1
        return BrokerOrderResponse(
            broker="KIWOOM",
            market="US",
            symbol=symbol,
            side=side_up,
            accepted=accepted,
            dry_run=False,
            paper_account=self.is_paper,
            order_id=str(payload.get("ord_no") or ""),
            message=str(payload.get("return_msg") or "키움 미국주문 응답 수신"),
            raw=payload,
        )
