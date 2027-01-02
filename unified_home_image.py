"""Shared read-only unified home card image generator for MinhoView Telegram replies & 09:00 KST auto-push.

Renders ONLY the 3 paper-trading market cards (KRX, US, UPBIT) with:
  - Cumulative return (%) & history sparkline
  - Current holdings (symbol/name, portfolio weight %, unrealized PnL %)
  - Quote/ledger refresh timestamp (KST)

Strictly excludes all admin/operational data: no Astra quotas, API keys, server URLs,
login/PIN state, cash balances, real brokerage accounts, or debug scan logs.
"""

from __future__ import annotations

from datetime import datetime
from io import BytesIO
import math
import os
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from PIL import Image, ImageDraw, ImageFont

KST = ZoneInfo("Asia/Seoul")

MARKET_ORDER: tuple[str, ...] = ("KRX", "US", "UPBIT")
MARKET_TITLES: dict[str, str] = {
    "KRX": "한국주식",
    "US": "미국주식",
    "UPBIT": "코인",
}
MARKET_SUBTITLES: dict[str, str] = {
    "KRX": "KRX",
    "US": "US",
    "UPBIT": "UPBIT",
}
MARKET_ACCENTS: dict[str, tuple[int, int, int]] = {
    "KRX": (106, 225, 255),    # #6ae1ff
    "US": (174, 155, 255),     # #ae9bff
    "UPBIT": (68, 233, 188),   # #44e9bc
}

# Colors matching MinhoView dark theme + Korean market red-up / blue-down convention
BG_TOP = (8, 13, 24)
BG_BOTTOM = (12, 20, 34)
CARD_BG = (17, 27, 44)
CARD_BORDER = (48, 65, 89)
PILL_BG = (22, 34, 54)
PILL_BORDER = (53, 69, 90)
TEXT_PRIMARY = (237, 246, 255)
TEXT_SECONDARY = (181, 197, 219)
TEXT_MUTED = (132, 150, 176)
COLOR_UP = (255, 107, 122)     # Red-up
COLOR_DOWN = (86, 180, 255)    # Blue-down
COLOR_FLAT = (220, 234, 254)   # Neutral

MAX_HOLDING_ROWS = 6

_KOREAN_BOLD_FONT_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
    "/usr/share/fonts/truetype/nanum/NanumBarunGothicBold.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
    "C:/Windows/Fonts/malgunbd.ttf",
    "C:/Windows/Fonts/NanumGothicBold.ttf",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
)
_KOREAN_REG_FONT_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/usr/share/fonts/truetype/nanum/NanumBarunGothic.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "C:/Windows/Fonts/malgun.ttf",
    "C:/Windows/Fonts/NanumGothic.ttf",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
)


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _format_kst_stamp(raw_ts: Any) -> str:
    if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool) and math.isfinite(raw_ts) and raw_ts > 0:
        return datetime.fromtimestamp(float(raw_ts), tz=KST).strftime("%y.%m.%d %H:%M KST")
    if not raw_ts or not isinstance(raw_ts, str):
        return "미확인"
    cleaned = raw_ts.strip()
    if not cleaned:
        return "미확인"
    try:
        dt = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
    except ValueError:
        if len(cleaned) == 8 and cleaned.isdigit():
            try:
                return datetime.strptime(cleaned, "%Y%m%d").strftime("%y.%m.%d")
            except ValueError:
                return "미확인"
        return "미확인"
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=KST)
    else:
        dt = dt.astimezone(KST)
    return dt.strftime("%y.%m.%d %H:%M KST")


def _extract_updated_at(ledger: dict[str, Any] | None) -> str:
    if not isinstance(ledger, dict):
        return "미확인"
    session = ledger.get("session") if isinstance(ledger.get("session"), dict) else {}
    for candidate in (
        session.get("quotes_at"),
        session.get("checked"),
        session.get("last_scan"),
        ledger.get("last_updated_date"),
    ):
        txt = _format_kst_stamp(candidate)
        if txt != "미확인":
            return txt
    return "미확인"


def _holding_display_name(market: str, ticker: str, pos: dict[str, Any]) -> str:
    tk = str(pos.get("ticker") or ticker or "").strip()
    name = str(pos.get("name") or pos.get("stock_name") or "").strip()
    if market == "KRX":
        return name or tk or "미확인"
    if market == "US":
        if tk and name and name != tk:
            return f"{tk} {name}"
        return tk or name or "미확인"
    # UPBIT
    short_tk = tk.replace("KRW-", "") if tk.startswith("KRW-") else tk
    if name and short_tk and name != short_tk and name != tk:
        return f"{name}({short_tk})"
    return short_tk or name or "미확인"


def build_unified_home_card_data(
    ledgers: dict[str, dict[str, Any] | None],
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Extract ONLY public mock-portfolio card fields (return %, sparkline, holdings, refresh time).

    Admin details (quotas, budgets, cash totals, paths, logs, credentials) are deliberately omitted.
    """
    rendered_dt = (now or datetime.now(KST)).astimezone(KST)
    cards: list[dict[str, Any]] = []

    for market in MARKET_ORDER:
        ledger = ledgers.get(market)
        if not isinstance(ledger, dict):
            cards.append(
                {
                    "market": market,
                    "title": MARKET_TITLES[market],
                    "subtitle": MARKET_SUBTITLES[market],
                    "available": False,
                    "return_pct": None,
                    "history_returns": [],
                    "holdings": [],
                    "updated_at": "미확인",
                }
            )
            continue

        cash = _finite_float(ledger.get("cash"))
        initial_cap = _finite_float(ledger.get("initial_capital"))
        holdings_raw = ledger.get("holdings") if isinstance(ledger.get("holdings"), dict) else {}

        raw_rows: list[dict[str, Any]] = []
        holdings_val = 0.0
        all_priced = True
        for raw_tk, pos in holdings_raw.items():
            if not isinstance(pos, dict):
                continue
            shares = _finite_float(pos.get("shares"))
            if shares is None or shares <= 0:
                continue
            buy_p = _finite_float(pos.get("buy_price"))
            cur_p = _finite_float(pos.get("current_price"))
            if cur_p is not None and cur_p > 0:
                val: float | None = shares * cur_p
                holdings_val += val
                pnl_pct = ((cur_p / buy_p) - 1.0) * 100.0 if (buy_p is not None and buy_p > 0) else None
            else:
                val = None
                pnl_pct = None
                all_priced = False
            raw_rows.append(
                {
                    "ticker": str(pos.get("ticker") or raw_tk),
                    "label": _holding_display_name(market, str(raw_tk), pos),
                    "valuation": val,
                    "pnl_pct": pnl_pct,
                }
            )

        equity = (cash + holdings_val) if (cash is not None and all_priced) else None
        ret_pct = (
            ((equity / initial_cap) - 1.0) * 100.0
            if (equity is not None and initial_cap is not None and initial_cap > 0)
            else None
        )

        raw_rows.sort(key=lambda r: (r["valuation"] is None, -(r["valuation"] or 0.0), r["ticker"]))
        holdings_out: list[dict[str, Any]] = []
        for row in raw_rows:
            weight_pct = (
                (row["valuation"] / equity * 100.0)
                if (row["valuation"] is not None and equity is not None and equity > 0)
                else None
            )
            holdings_out.append(
                {
                    "ticker": row["ticker"],
                    "label": row["label"],
                    "weight_pct": round(weight_pct, 1) if weight_pct is not None else None,
                    "pnl_pct": round(row["pnl_pct"], 2) if row["pnl_pct"] is not None else None,
                }
            )

        hist_raw = ledger.get("history") if isinstance(ledger.get("history"), list) else []
        hist_returns = [
            float(val)
            for item in hist_raw[-45:]
            if isinstance(item, dict)
            for val in (_finite_float(item.get("return_pct")),)
            if val is not None
        ]

        cards.append(
            {
                "market": market,
                "title": MARKET_TITLES[market],
                "subtitle": MARKET_SUBTITLES[market],
                "available": True,
                "return_pct": round(ret_pct, 2) if ret_pct is not None else None,
                "history_returns": hist_returns,
                "holdings": holdings_out,
                "updated_at": _extract_updated_at(ledger),
            }
        )

    return {
        "rendered_at": rendered_dt.strftime("%Y.%m.%d %H:%M KST"),
        "cards": cards,
    }


def find_korean_font_paths() -> tuple[str | None, str | None]:
    """Locate a valid Korean-capable (regular, bold) font pair on Linux/Windows/macOS."""
    env_font = os.getenv("MINHOVIEW_FONT_PATH", "").strip()
    if env_font and Path(env_font).is_file():
        return env_font, env_font

    reg = next((p for p in _KOREAN_REG_FONT_CANDIDATES if Path(p).is_file()), None)
    bold = next((p for p in _KOREAN_BOLD_FONT_CANDIDATES if Path(p).is_file()), None)
    return reg or bold, bold or reg


def _load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size=size)


def _truncate_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_width: int) -> str:
    if draw.textlength(text, font=font) <= max_width:
        return text
    ellipsis = "…"
    out = text
    while out and draw.textlength(out + ellipsis, font=font) > max_width:
        out = out[:-1]
    return (out + ellipsis) if out else ellipsis


def _pnl_color(value: float | None) -> tuple[int, int, int]:
    if value is None:
        return TEXT_MUTED
    if value > 0:
        return COLOR_UP
    if value < 0:
        return COLOR_DOWN
    return COLOR_FLAT


def _draw_arrow(
    draw: ImageDraw.ImageDraw,
    x: float,
    cy: float,
    *,
    up: bool,
    size: int,
    fill: tuple[int, int, int],
) -> None:
    half_w = size * 0.58
    half_h = size * 0.45
    if up:
        pts = [(x + half_w, cy - half_h), (x, cy + half_h), (x + half_w * 2, cy + half_h)]
    else:
        pts = [(x, cy - half_h), (x + half_w * 2, cy - half_h), (x + half_w, cy + half_h)]
    draw.polygon(pts, fill=fill)


def _format_return(value: float | None, *, with_arrow: bool = False) -> str:
    if value is None:
        return "미확인"
    sign = "+" if value > 0 else ""
    if not with_arrow:
        return f"{sign}{value:.2f}%"
    arrow = "▲ " if value > 0 else ("▼ " if value < 0 else "")
    return f"{arrow}{sign}{value:.2f}%"


def _draw_vertical_gradient(img: Image.Image, top: tuple[int, int, int], bottom: tuple[int, int, int]) -> None:
    w, h = img.size
    draw = ImageDraw.Draw(img)
    for y in range(h):
        t = y / max(1, h - 1)
        color = tuple(int(top[i] + (bottom[i] - top[i]) * t) for i in range(3))
        draw.line([(0, y), (w, y)], fill=color)


def _draw_sparkline(
    img: Image.Image,
    box: tuple[int, int, int, int],
    values: list[float],
    accent: tuple[int, int, int],
    font_small: ImageFont.FreeTypeFont,
) -> None:
    x0, y0, x1, y1 = box
    draw = ImageDraw.Draw(img, "RGBA")
    if len(values) < 2:
        draw.text((x0, y0 + 16), "수익률 추이 수집 중", fill=TEXT_MUTED, font=font_small)
        return
    lo, hi = min(values), max(values)
    span = hi - lo
    w = x1 - x0
    h = y1 - y0 - 8
    pts: list[tuple[float, float]] = []
    for idx, val in enumerate(values):
        px = x0 + (w * idx / (len(values) - 1))
        py = (y1 - 4) - (h * (val - lo) / span) if span > 1e-9 else (y0 + y1) / 2.0
        pts.append((px, py))

    # Subtle translucent area fill under sparkline
    poly = [(x0, y1)] + pts + [(x1, y1)]
    draw.polygon(poly, fill=(accent[0], accent[1], accent[2], 30))
    # Crisp 3px trend line
    draw.line(pts, fill=(accent[0], accent[1], accent[2], 235), width=3)
    # Highlight latest point
    lx, ly = pts[-1]
    draw.ellipse((lx - 4, ly - 4, lx + 4, ly + 4), fill=(accent[0], accent[1], accent[2], 255))


def render_unified_home_image(
    ledgers: dict[str, dict[str, Any] | None],
    *,
    now: datetime | None = None,
    output_path: str | Path | None = None,
) -> bytes:
    """Render the shared 3-market unified home card snapshot as crisp PNG bytes.

    Raises RuntimeError if no Korean-capable TrueType font is available so callers can
    safely fall back to text responses rather than sending garbled characters.
    """
    reg_font_path, bold_font_path = find_korean_font_paths()
    if not reg_font_path or not bold_font_path:
        raise RuntimeError("통합홈 이미지 생성용 한글 폰트를 찾지 못했습니다.")

    snapshot = build_unified_home_card_data(ledgers, now=now)
    cards = snapshot["cards"]

    img = Image.new("RGB", (1024, 1536), "#060d19")
    _draw_vertical_gradient(img, (9, 18, 35), (3, 9, 19))
    draw = ImageDraw.Draw(img, "RGBA")
    gold, white, muted = "#ffd889", "#f7f9ff", "#b4bed0"
    fonts = {}

    def label(x, y, value, size, color=white, *, bold=False, width=None, align="lm"):
        path = bold_font_path if bold else reg_font_path
        while True:
            if (path, size) not in fonts:
                fonts[path, size] = _load_font(path, size)
            font = fonts[path, size]
            length = draw.textlength(value, font=font)
            if width is None or length <= width:
                break
            if size <= 18:
                value = _truncate_text(draw, value, font, width)
                break
            size -= 1
        draw.text((x, y), value, font=font, fill=color, anchor=align)
        return draw.textlength(value, font=font)

    draw.line((603, 154, 816, 0), fill=(255, 199, 95, 96), width=2)
    draw.polygon([(46,65),(62,41),(73,38),(56,63)], fill=gold)
    label(87, 49, "MinhoView", 38, gold, bold=True)
    label(50, 115, "민호봇 통합현황", 57, bold=True)
    label(52, 176, snapshot["rendered_at"], 27, muted)

    for card, top, bottom, accent in zip(cards, (232,655,1047), (624,1015,1410),
                                         ("#2ce2fb","#ba90ff","#23efca")):
        draw.rounded_rectangle((21,top,1002,bottom), 24, fill="#0a1425", outline="#819fc5")
        draw.rounded_rectangle((55,top-4,181,top+5), 5, fill=accent)
        draw.line((479,top+47,479,bottom-39), fill="#63748d")
        end = 60 + label(60, top+53, card["title"], 46, bold=True) + 37
        draw.line((end,top+33,end,top+77), fill="#889eba")
        label(end+26, top+54, card["subtitle"], 26, accent, bold=True)
        if not card["available"]:
            label(60, top+145, "계좌 데이터 미확인", 29, muted)
            label(510, top+74, "보유종목 미확인", 29, muted)
            continue

        label(60, top+119, "누적 수익률", 27, muted)
        ret = card["return_pct"]
        color = _pnl_color(ret)
        x = 60
        if ret:
            _draw_arrow(draw, 64, top+181, up=ret>0, size=34, fill=color)
            x = 120
        label(x, top+175, _format_return(ret), 69, color, bold=True, width=450-x)
        _draw_sparkline(img, (56, bottom-153, 446, bottom-68), card["history_returns"],
                        tuple(bytes.fromhex(accent[1:])), _load_font(reg_font_path, 21))
        draw.line((56,bottom-67,446,bottom-67), fill="#526179")
        label(56, bottom-42, "시세 " + card["updated_at"], 23, muted, width=400)

        rows = card["holdings"]
        if not rows:
            label(512, top+76, "보유종목 없음", 30, bold=True)
            continue
        label(512, top+65, "보유종목", 28, bold=True)
        label(640, top+65, str(len(rows)), 35, gold, bold=True)
        label(848, top+65, "수익률", 24, align="rm")
        label(968, top+65, "비중", 24, align="rm")
        step = min(76, (bottom-top-110-24*(len(rows)>MAX_HOLDING_ROWS))//min(len(rows),MAX_HOLDING_ROWS))
        for idx, row in enumerate(rows[:MAX_HOLDING_ROWS]):
            y = top+100+step*idx
            draw.rounded_rectangle((503,y,983,y+step-9), 13, fill="#0e1a2b", outline="#455c78")
            mid = y+(step-9)//2
            pnl, weight = row["pnl_pct"], row["weight_pct"]
            size = min(26,step-14)
            label(521, mid, str(row["label"]), size, width=211, bold=True)
            label(866, mid, _format_return(pnl), size, _pnl_color(pnl), bold=True, width=128, align="rm")
            label(968, mid, f"{weight:.1f}%" if weight is not None else "미확인",
                  size, width=95, align="rm")
        if len(rows)>MAX_HOLDING_ROWS:
            label(968,bottom-22,f"외 {len(rows)-MAX_HOLDING_ROWS}종목",19,muted,align="rm")

    buf = BytesIO()
    img.save(buf, format="PNG", optimize=True)
    png_bytes = buf.getvalue()
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(png_bytes)
    return png_bytes
