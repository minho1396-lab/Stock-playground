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
    "KRX": "KRX / PAPER",
    "US": "US / PAPER",
    "UPBIT": "UPBIT / PAPER",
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

    # Dynamic card height based on maximum holding rows across the 3 markets
    max_rows = max(1, min(MAX_HOLDING_ROWS, max((len(c["holdings"]) for c in cards), default=1)))
    has_overflow = any(len(c["holdings"]) > MAX_HOLDING_ROWS for c in cards)
    row_h = 44
    row_gap = 8
    holdings_block_h = max_rows * row_h + max(0, max_rows - 1) * row_gap + (28 if has_overflow else 0)

    width = 1320
    outer_pad = 32
    header_h = 84
    card_gap = 20
    card_w = (width - outer_pad * 2 - card_gap * 2) // 3
    card_top = outer_pad + header_h
    card_h = 305 + holdings_block_h + 52
    footer_h = 34
    height = card_top + card_h + footer_h + outer_pad

    img = Image.new("RGB", (width, height), BG_TOP)
    _draw_vertical_gradient(img, BG_TOP, BG_BOTTOM)
    draw = ImageDraw.Draw(img, "RGBA")

    # Fonts
    f_title = _load_font(bold_font_path, 30)
    f_badge = _load_font(bold_font_path, 16)
    f_card_title = _load_font(bold_font_path, 24)
    f_card_sub = _load_font(bold_font_path, 14)
    f_label = _load_font(reg_font_path, 16)
    f_return = _load_font(bold_font_path, 46)
    f_sec_title = _load_font(bold_font_path, 17)
    f_hold_name = _load_font(bold_font_path, 16)
    f_hold_meta = _load_font(bold_font_path, 15)
    f_small = _load_font(reg_font_path, 15)
    f_footer = _load_font(reg_font_path, 14)

    # Header (title + mock badge + refresh timestamp only — ZERO admin data)
    draw.text((outer_pad, outer_pad), "MinhoView · 모의투자 통합 현황", fill=TEXT_PRIMARY, font=f_title)
    badge_text = "모의투자 전용"
    bw = int(draw.textlength(badge_text, font=f_badge)) + 24
    bx1 = width - outer_pad
    bx0 = bx1 - bw
    draw.rounded_rectangle((bx0, outer_pad + 3, bx1, outer_pad + 35), radius=14, fill=(20, 41, 67, 255), outline=(67, 120, 169, 255), width=1)
    draw.text((bx0 + 12, outer_pad + 8), badge_text, fill=(186, 218, 255), font=f_badge)

    ts_line = f"갱신 시각 · {snapshot['rendered_at']}"
    draw.text((outer_pad, outer_pad + 44), ts_line, fill=TEXT_SECONDARY, font=f_label)

    # 3 Market Cards (KRX, US, UPBIT)
    for idx, card in enumerate(cards):
        cx0 = outer_pad + idx * (card_w + card_gap)
        cy0 = card_top
        cx1 = cx0 + card_w
        cy1 = cy0 + card_h
        accent = MARKET_ACCENTS[card["market"]]

        # Card surface + border + top accent glow bar
        draw.rounded_rectangle((cx0, cy0, cx1, cy1), radius=22, fill=CARD_BG, outline=CARD_BORDER, width=2)
        draw.rounded_rectangle((cx0 + 24, cy0, cx0 + 104, cy0 + 4), radius=2, fill=accent)

        pad_x = cx0 + 24
        inner_w = card_w - 48

        # Top row: Market title + code subtitle
        draw.text((pad_x, cy0 + 22), card["title"], fill=TEXT_PRIMARY, font=f_card_title)
        sub_w = draw.textlength(card["subtitle"], font=f_card_sub)
        draw.text((cx1 - 24 - sub_w, cy0 + 28), card["subtitle"], fill=accent, font=f_card_sub)

        if not card["available"]:
            draw.text((pad_x, cy0 + 120), "계좌 데이터 미확인", fill=TEXT_MUTED, font=f_sec_title)
            draw.text((pad_x, cy1 - 38), "시세 갱신 · 미확인", fill=TEXT_MUTED, font=f_small)
            continue

        # Cumulative Return % (crisp vector arrow + bold numeral, consistent across Linux/Windows fonts)
        draw.text((pad_x, cy0 + 68), "누적 수익률", fill=TEXT_SECONDARY, font=f_label)
        ret_val = card["return_pct"]
        ret_color = _pnl_color(ret_val)
        ret_num_txt = _format_return(ret_val, with_arrow=False)
        text_x = pad_x
        if ret_val is not None and ret_val != 0:
            _draw_arrow(draw, pad_x + 2, cy0 + 123, up=(ret_val > 0), size=20, fill=ret_color)
            text_x = pad_x + 32
        draw.text((text_x, cy0 + 94), ret_num_txt, fill=ret_color, font=f_return)

        # Sparkline
        _draw_sparkline(img, (pad_x, cy0 + 160, cx1 - 24, cy0 + 218), card["history_returns"], accent, f_small)

        # Divider line
        draw.line([(pad_x, cy0 + 232), (cx1 - 24, cy0 + 232)], fill=(40, 55, 76, 200), width=1)

        # Holdings section
        holdings = card["holdings"]
        draw.text((pad_x, cy0 + 248), "보유 종목", fill=TEXT_PRIMARY, font=f_sec_title)
        cnt_txt = f"{len(holdings)}종목"
        cnt_w = draw.textlength(cnt_txt, font=f_label)
        draw.text((cx1 - 24 - cnt_w, cy0 + 250), cnt_txt, fill=accent, font=f_label)

        list_y = cy0 + 282
        if not holdings:
            draw.rounded_rectangle(
                (pad_x, list_y, cx1 - 24, list_y + row_h),
                radius=10,
                fill=PILL_BG,
                outline=PILL_BORDER,
                width=1,
            )
            draw.text((pad_x + 14, list_y + 12), "보유 종목 없음", fill=TEXT_MUTED, font=f_label)
        else:
            shown = holdings[:MAX_HOLDING_ROWS]
            for h_idx, h_row in enumerate(shown):
                ry0 = list_y + h_idx * (row_h + row_gap)
                ry1 = ry0 + row_h
                draw.rounded_rectangle((pad_x, ry0, cx1 - 24, ry1), radius=10, fill=PILL_BG, outline=PILL_BORDER, width=1)

                # Right-aligned PnL % and weight %
                pnl_val = h_row["pnl_pct"]
                pnl_str = _format_return(pnl_val, with_arrow=True)
                wt_val = h_row["weight_pct"]
                wt_str = f"{wt_val:.1f}%" if wt_val is not None else "미확인"

                pnl_w = draw.textlength(pnl_str, font=f_hold_meta)
                wt_w = draw.textlength(wt_str, font=f_small)
                right_block_w = int(pnl_w + wt_w + 26)

                # Left-aligned truncated symbol/name
                name_max_w = max(80, inner_w - right_block_w - 22)
                name_txt = _truncate_text(draw, str(h_row["label"]), f_hold_name, name_max_w)
                draw.text((pad_x + 12, ry0 + 12), name_txt, fill=TEXT_PRIMARY, font=f_hold_name)

                # Weight & PnL on right
                wt_x = cx1 - 24 - 12 - wt_w
                draw.text((wt_x, ry0 + 13), wt_str, fill=TEXT_SECONDARY, font=f_small)
                pnl_x = wt_x - 14 - pnl_w
                draw.text((pnl_x, ry0 + 13), pnl_str, fill=_pnl_color(pnl_val), font=f_hold_meta)

            if len(holdings) > MAX_HOLDING_ROWS:
                extra = len(holdings) - MAX_HOLDING_ROWS
                oy = list_y + MAX_HOLDING_ROWS * (row_h + row_gap) + 2
                draw.text((pad_x + 6, oy), f"외 +{extra}종목 보유 중", fill=TEXT_MUTED, font=f_small)

        # Card footer: refresh timestamp ONLY
        draw.line([(pad_x, cy1 - 48), (cx1 - 24, cy1 - 48)], fill=(40, 55, 76, 170), width=1)
        upd_txt = f"시세 갱신 · {card['updated_at']}"
        draw.text((pad_x, cy1 - 35), _truncate_text(draw, upd_txt, f_small, inner_w), fill=TEXT_MUTED, font=f_small)

    # Bottom footer (paper-only notice, no admin URLs or quotas)
    footer_txt = "한국 · 미국 · 코인 모의계좌 요약 (실제 계좌 및 주문과 무관 · 비중은 시장별 평가자산 기준)"
    draw.text((outer_pad, height - outer_pad - 20), footer_txt, fill=TEXT_MUTED, font=f_footer)

    buf = BytesIO()
    img.save(buf, format="PNG", optimize=True)
    png_bytes = buf.getvalue()
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(png_bytes)
    return png_bytes
