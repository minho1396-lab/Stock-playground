"""Kiwoom OpenAPI+ real-time condition-search and 5-minute alert scanner.

The program only reads market data and prints/sends alerts. It never submits orders.
Run it with the project's dedicated 32-bit Python environment.
"""

from __future__ import annotations

import argparse
import importlib
import logging
import os
import sys
from collections import defaultdict, deque
from datetime import date, datetime
from typing import Any

import requests
from dotenv import load_dotenv

from intraday_signals import Bar, FiveMinuteBarBuilder, is_intraday_bounce

LOGGER = logging.getLogger("kiwoom_realtime_scanner")
CONTROL_PROGID = "KHOPENAPI.KHOpenAPICtrl.1"
REALTIME_FIDS = "20;10;15;13;16;17;18"
MAX_REALTIME_SCREENS = 200
MAX_CODES_PER_SCREEN = 100


def _send_telegram(message: str) -> None:
    token = os.getenv("TELEGRAM_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token and not chat_id:
        return
    if not token or not chat_id:
        LOGGER.error("텔레그램 알림은 TELEGRAM_TOKEN과 TELEGRAM_CHAT_ID가 모두 있어야 합니다.")
        return

    response = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        json={"chat_id": chat_id, "text": message},
        timeout=15,
    )
    response.raise_for_status()
    payload = response.json()
    if not payload.get("ok"):
        raise RuntimeError(f"텔레그램 API가 알림을 거부했습니다: {payload}")


def _make_controller(
    app: Any, condition_name: str | None, rsi_pullback_max: float, volume_multiple: float
) -> Any:
    try:
        qt_widgets = importlib.import_module("PyQt5.QtWidgets")
        qt_ax = importlib.import_module("PyQt5.QAxContainer")
        qt_core = importlib.import_module("PyQt5.QtCore")
    except ImportError as exc:
        raise RuntimeError(
            "키움 OpenAPI+ 실행에는 32비트 Python과 PyQt5/QAxContainer가 필요합니다. "
            "requirements-openapi32.txt를 설치했는지 확인하세요."
        ) from exc

    qax_widget = qt_ax.QAxWidget
    qtimer = qt_core.QTimer

    class Controller(qax_widget):
        def __init__(self) -> None:
            super().__init__()
            self._app = app
            self._condition_name = condition_name
            self._rsi_pullback_max = rsi_pullback_max
            self._volume_multiple = volume_multiple
            self._condition_index_by_name: dict[str, int] = {}
            self._bar_builders: dict[str, FiveMinuteBarBuilder] = defaultdict(
                FiveMinuteBarBuilder
            )
            self._bars: dict[str, deque[Bar]] = defaultdict(lambda: deque(maxlen=200))
            self._screen_codes: dict[str, set[str]] = {}
            self._screen_by_code: dict[str, str] = {}
            self._alerted_bar: dict[str, datetime] = {}
            self._login_timer = qtimer(self)
            self._login_timer.setSingleShot(True)
            self._login_timer.timeout.connect(self._on_login_timeout)

            if not self.setControl(CONTROL_PROGID):
                raise RuntimeError(
                    "키움 OpenAPI+ 컨트롤을 찾지 못했습니다. "
                    "키움 OpenAPI+ 모듈 설치와 OCX 등록을 확인하세요."
                )

            self.OnEventConnect.connect(self._on_event_connect)
            self.OnReceiveConditionVer.connect(self._on_receive_condition_ver)
            self.OnReceiveTrCondition.connect(self._on_receive_tr_condition)
            self.OnReceiveRealCondition.connect(self._on_receive_real_condition)
            self.OnReceiveRealData.connect(self._on_receive_real_data)

        def start(self) -> None:
            LOGGER.info("키움 OpenAPI+ 로그인 창을 엽니다.")
            self._login_timer.start(120_000)
            self.dynamicCall("CommConnect()")

        def _on_login_timeout(self) -> None:
            LOGGER.error("키움 로그인 완료 이벤트를 120초 안에 받지 못했습니다.")
            self._app.exit(1)

        def _on_event_connect(self, error_code: int) -> None:
            self._login_timer.stop()
            if error_code != 0:
                LOGGER.error("키움 로그인 실패 (오류 코드 %s).", error_code)
                self._app.exit(1)
                return

            LOGGER.info("키움 OpenAPI+ 로그인 완료. HTS 조건식을 불러옵니다.")
            result = self.dynamicCall("GetConditionLoad()")
            if int(result) != 1:
                LOGGER.error("조건검색식 목록 요청에 실패했습니다.")
                self._app.exit(1)

        def _on_receive_condition_ver(self, result: int, message: str) -> None:
            if int(result) != 1:
                LOGGER.error("조건검색식 로드 실패: %s", message)
                self._app.exit(1)
                return

            conditions: dict[str, int] = {}
            raw = str(self.dynamicCall("GetConditionNameList()"))
            for entry in raw.split(";"):
                if not entry:
                    continue
                index_text, separator, name = entry.partition("^")
                if separator:
                    conditions[name] = int(index_text)
            self._condition_index_by_name = conditions

            if not self._condition_name:
                LOGGER.info("HTS에 저장된 조건검색식:")
                for name, index in conditions.items():
                    print(f"  {index}: {name}")
                print("실행하려면 --condition 다음에 조건식 이름을 지정하세요.")
                self._app.exit(0)
                return

            if self._condition_name not in conditions:
                LOGGER.error(
                    "조건식 '%s'를 찾지 못했습니다. HTS에서 저장하고 다시 시도하세요.",
                    self._condition_name,
                )
                LOGGER.info("사용 가능한 조건식: %s", ", ".join(conditions) or "(없음)")
                self._app.exit(2)
                return

            index = conditions[self._condition_name]
            result = self.dynamicCall(
                "SendCondition(QString, QString, int, int)",
                "9000",
                self._condition_name,
                index,
                1,
            )
            if int(result) != 1:
                LOGGER.error("실시간 조건검색 요청이 거부됐습니다.")
                self._app.exit(1)
                return
            LOGGER.info("조건식 '%s' 실시간 감시를 시작했습니다.", self._condition_name)

        def _on_receive_tr_condition(
            self,
            screen: str,
            codes: str,
            condition_name: str,
            condition_index: int,
            next_page: int,
        ) -> None:
            del screen, condition_index, next_page
            for code in filter(None, str(codes).split(";")):
                self._add_code(code)
            LOGGER.info(
                "초기 조건검색 결과 %s개 종목을 받았습니다.",
                len(self._screen_by_code),
            )

        def _on_receive_real_condition(
            self, code: str, event_type: str, condition_name: str, condition_index: str
        ) -> None:
            del condition_name, condition_index
            if event_type == "I":
                self._add_code(code)
            elif event_type == "D":
                self._remove_code(code)

        def _next_screen(self) -> str | None:
            for number in range(1000, 1000 + MAX_REALTIME_SCREENS):
                screen = str(number)
                if screen not in self._screen_codes:
                    return screen
            return None

        def _add_code(self, code: str) -> None:
            code = str(code).strip()
            if not code or code in self._screen_by_code:
                return

            screen = next(
                (
                    candidate
                    for candidate, codes in self._screen_codes.items()
                    if len(codes) < MAX_CODES_PER_SCREEN
                ),
                None,
            )
            is_new_screen = screen is None
            if is_new_screen:
                screen = self._next_screen()
                if screen is None:
                    LOGGER.warning(
                        "%s: 실시간 화면 한도에 도달해 감시하지 않습니다.", code
                    )
                    return
                self._screen_codes[screen] = set()

            result = self.dynamicCall(
                "SetRealReg(QString, QString, QString, QString)",
                screen,
                code,
                REALTIME_FIDS,
                "0" if is_new_screen else "1",
            )
            if int(result) != 0:
                LOGGER.warning("%s: 실시간 시세 등록 실패 (코드 %s).", code, result)
                if is_new_screen:
                    self._screen_codes.pop(screen, None)
                return

            self._screen_codes[screen].add(code)
            self._screen_by_code[code] = screen
            name = str(self.dynamicCall("GetMasterCodeName(QString)", code)).strip()
            LOGGER.info("실시간 감시 추가: %s %s", code, name)

        def _remove_code(self, code: str) -> None:
            screen = self._screen_by_code.pop(code, None)
            if screen is None:
                return
            self.dynamicCall("SetRealRemove(QString, QString)", screen, code)
            self._screen_codes.get(screen, set()).discard(code)
            self._bar_builders.pop(code, None)
            self._bars.pop(code, None)
            self._alerted_bar.pop(code, None)
            LOGGER.info("조건식 이탈, 감시 해제: %s", code)

        def _real_value(self, code: str, fid: int) -> str:
            return str(
                self.dynamicCall(
                    "GetCommRealData(QString, int)",
                    code,
                    fid,
                )
            ).strip()

        def _on_receive_real_data(
            self, code: str, real_type: str, real_data: str
        ) -> None:
            del real_data
            if real_type != "주식체결" or code not in self._screen_by_code:
                return
            try:
                tick_time = self._real_value(code, 20)
                price = abs(int(self._real_value(code, 10)))
                volume = abs(int(self._real_value(code, 15)))
                tick_datetime = datetime.strptime(
                    f"{date.today():%Y%m%d}{tick_time}",
                    "%Y%m%d%H%M%S",
                )
                completed = self._bar_builders[code].add_tick(
                    tick_datetime, float(price), float(volume)
                )
            except (TypeError, ValueError) as exc:
                LOGGER.warning("%s: 실시간 체결값을 해석하지 못했습니다: %s", code, exc)
                return

            if completed is None:
                return
            bars = self._bars[code]
            bars.append(completed)
            if not is_intraday_bounce(
                list(bars),
                rsi_pullback_max=self._rsi_pullback_max,
                volume_multiple=self._volume_multiple,
            ):
                return
            if self._alerted_bar.get(code) == completed.start:
                return

            self._alerted_bar[code] = completed.start
            name = str(self.dynamicCall("GetMasterCodeName(QString)", code)).strip()
            message = (
                f"[5분봉 반등 후보] {name} ({code})\n"
                f"시각: {completed.start:%Y-%m-%d %H:%M}\n"
                f"종가: {completed.close:,.0f} | 거래량: {completed.volume:,.0f}\n"
                "조건: 최근 RSI 눌림 후 RSI 상승 전환 + 양봉 + 거래량 증가\n"
                "참고용 신호이며 자동 주문은 실행하지 않습니다."
            )
            print(f"\n{message}\n")
            try:
                _send_telegram(message)
            except (requests.RequestException, RuntimeError, ValueError):
                LOGGER.exception("텔레그램 알림 전송 실패")

    controller_type = Controller
    return controller_type()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Kiwoom HTS 조건검색 결과를 5분봉으로 실시간 감시합니다. 주문은 실행하지 않습니다."
    )
    parser.add_argument(
        "--condition",
        help="Kiwoom HTS에 저장한 조건검색식 이름 (생략하면 사용 가능한 이름만 출력)",
    )
    parser.add_argument("--rsi-pullback-max", type=float, default=45.0)
    parser.add_argument("--volume-multiple", type=float, default=1.2)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    if not 0.0 <= args.rsi_pullback_max <= 100.0:
        parser.error("--rsi-pullback-max는 0~100 사이여야 합니다.")
    if args.volume_multiple <= 0.0:
        parser.error("--volume-multiple은 0보다 커야 합니다.")

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    load_dotenv()

    try:
        qt_widgets = importlib.import_module("PyQt5.QtWidgets")
        app = qt_widgets.QApplication(sys.argv[:1])
        controller = _make_controller(
            app,
            condition_name=args.condition,
            rsi_pullback_max=args.rsi_pullback_max,
            volume_multiple=args.volume_multiple,
        )
        controller.start()
        return int(app.exec_())
    except RuntimeError as exc:
        LOGGER.error("%s", exc)
        return 1
    except Exception:
        LOGGER.exception("실시간 스캐너가 예상하지 못한 오류로 종료됐습니다.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
