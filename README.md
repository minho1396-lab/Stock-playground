# TradingView 스윙 전략 모의 테스트

이 프로젝트에서 모의 매매에 필요한 파일은 `Pine Script 이동평균 전략.pine`입니다.
TradingView의 Pine Editor에서 열어 차트에 추가하면 Strategy Tester가 가상 체결과 성과를 계산합니다.
외부 서버, 웹훅, Gemini API 키, 키움 계좌 연결은 이 테스트에 필요하지 않습니다.

## 전략 규칙

- 빠른 EMA가 느린 EMA를 상향 돌파하고 RSI(기본 14)가 30 미만일 때만 매수
- 기본 ADX 필터: ADX(14)가 20 이상이고 `+DI > -DI`일 때만 진입
- 기본적으로 SPY의 확정된 전일 종가가 200일 SMA 위에 있고 50일 SMA도 200일 SMA 위일 때만 롱 진입
- 하향 돌파 시 매도
- ATR 기준 손절과 손익비 목표가 적용
- 거래당 계좌 위험 비율과 최대 투자 비중을 설정에서 조정
- 기본값은 20/60 EMA, RSI 14 및 진입 기준 30 미만, ADX 14/기준 20, SPY 50/200일 추세 필터, ATR 14, 손절 2.5 ATR, 목표 손익비 2:1
- 기본 수수료 0.1%, 슬리피지 1틱으로 백테스트 비용을 반영

스윙 테스트는 표준 캔들의 일봉 차트에서 시작하세요. 약 2회/주 거래는 목표일 뿐 보장되거나 강제되는 횟수가 아닙니다. RSI<30와 추세 조건을 모두 유지하면 신호가 주 2회보다 적을 수 있습니다. 거래 빈도를 맞추려고 필터를 임의로 완화하기보다, 여러 종목과 긴 기간에서 거래 수·수익률·최대 낙폭을 함께 비교하세요.
시장 필터는 기본값으로 SPY의 완료된 전일 데이터만 사용하므로, 미완성 일봉을 참조하는 신호를 피합니다. 다른 벤치마크를 쓰려면 전략 설정에서 심볼을 바꾸세요.
기본 벤치마크 `AMEX:SPY`는 미국 주식용입니다. 한국 종목이면 설정의 Market benchmark를 해당 시장 지수로 바꾸고, Strategy Tester 속성에서 초기 자본과 계좌 통화를 차트에 맞게 설정하세요.
수수료, 슬리피지, 기간, 종목을 바꿔가며 Strategy Tester 결과를 검토하고 표준 캔들 차트를 사용하세요.
Pine 전략은 TradingView Strategy Tester에서 동작합니다. Pine 안에서는 `scikit-learn` LogisticRegression이나 Python식 롤링 70/30 재학습을 실행할 수 없으므로, 그 ML 검증은 아래의 별도 Python 백테스터에서만 수행됩니다. 이 Pine 코드는 ML `p_bad` 필터를 포함하지 않습니다.

## Python Walk-Forward 백테스트

`walk_forward_backtest.py`는 Pine 전략 규칙을 별도 Python 프로그램으로 검증합니다. TradingView나 키움 계좌에 연결하지 않으며 주문을 보내지 않습니다. 입력은 날짜와 `Open,High,Low,Close` 열을 포함한 일봉 CSV입니다(열 이름은 대소문자를 구분하지 않으며 `Date` 대신 `Datetime`도 허용). 예:

```csv
Date,Open,High,Low,Close,Volume
2020-01-02,75.1,75.3,74.8,75.2,1000000
```

실행 예:

```powershell
python -m pip install -r requirements.txt
python walk_forward_backtest.py .\data\symbol.csv --benchmark-csv .\data\spy.csv
```

기본 매수 신호는 Pine의 EMA 20/60 상향 교차와 RSI 30 미만 조건에 ADX 20 이상 및 `+DI > -DI` 필터를 추가합니다. `--benchmark-csv`를 주면 완료된 전일 벤치마크 종가가 200일 SMA 위이고 50일 SMA가 200일 SMA 위인지도 확인합니다. 벤치마크를 생략하면 이 시장 필터는 적용되지 않고 ADX 방향 필터만 적용됩니다.

ML은 각 매수 후보의 순손실 여부를 로지스틱 회귀로 분류하며, 피처는 모두 1봉 지연하고 `p_bad >= 0.6`인 신호를 거릅니다. 70% 학습 구간을 시작으로 30% 검증 구간을 3개 연속 구간으로 나눠, 매번 최근 70% 구간으로 재학습합니다. 검증 시작 시점까지 청산이 끝난 학습 거래만 라벨로 사용합니다. 학습 거래가 기본 10개보다 적거나 승·패 라벨 중 하나만 존재하면, 잘못된 결과 대신 오류를 표시합니다.

수수료 기본값은 매수·매도 각각 0.1%, 슬리피지는 체결마다 1틱입니다. `--commission-percent`, `--slippage-ticks`, `--tick-size`, `--adx-min`, `--p-bad-threshold`로 조정할 수 있습니다. 출력되는 Sharpe는 일봉 기준 연 252기간으로 환산하며, 다른 주기라면 `--periods-per-year`를 지정하세요. 실제 CSV를 실행하기 전에는 Sharpe, MDD, 승률 결과를 만들거나 성과 개선을 주장할 수 없습니다.
일봉 하나에서 손절가와 목표가가 모두 닿으면 보수적으로 손절 체결을 우선합니다. 시가가 손절/목표가를 넘어 갭이 발생한 경우에는 시가를 기준으로 불리한 슬리피지를 적용합니다.

## 국내 주식 후보 스캐너

`stock_screener.py`는 PyKRX 일봉 데이터를 사용해 시가총액·거래대금, 최근 외국인·기관 동시 순매수, 상승 추세·눌림·반등 조건에 맞는 국내 주식 후보를 출력합니다. **분석/알림 전용이며 주문을 넣지 않고, 손절·목표 가격은 참고용 계산값이지 투자 권유나 보장된 가격이 아닙니다.** 데이터 제공처 제한이나 응답 형식 변경에 따라 조회가 실패할 수 있습니다.

VS Code 터미널(PowerShell)에서 프로젝트 폴더로 이동한 뒤:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python kr_swing_scanner.py
```

VS Code 설정은 프로젝트의 `.venv`를 기본 인터프리터로 지정합니다. 이미 다른 인터프리터가 선택된 창에서는 `Python: Select Interpreter` 명령으로 프로젝트 `.venv`를 한 번 선택하세요.

특정 기준일을 지정하거나 텔레그램 없이 실행할 수도 있습니다:

```powershell
python kr_swing_scanner.py --date 20261211 --no-telegram
```

기존 프로젝트에 `.env`가 있으면 덮어쓰지 말고 필요한 항목을 추가하세요. `.env.example`을 참고해 KRX 로그인 정보(`KRX_ID`, `KRX_PW`)를 넣어야 최신 PyKRX의 KRX 데이터 조회가 가능합니다. 텔레그램 알림은 선택 사항이며, 쓰려면 `TELEGRAM_TOKEN`, `TELEGRAM_CHAT_ID`도 입력합니다. `.env`는 Git에서 제외됩니다. 비밀번호와 토큰을 코드에 직접 넣거나 저장소·채팅에 올리지 마세요. 설정 기준은 `MIN_MARKET_CAP`, `MIN_TRADE_VALUE`, `SUPPLY_DAYS`, `RSI_PULLBACK_MAX`, `REQUEST_DELAY_SECONDS` 환경변수로 바꿀 수 있습니다. KRX 데이터 제공이 거부되거나 응답 형식이 바뀌면 프로그램이 원인을 표시하고 종료합니다.

스캐너 테스트는 네트워크나 텔레그램에 연결하지 않고 실행합니다:

```powershell
python -m pytest -q test_stock_screener.py
```

### 민호 놀이터 웹 UI

Streamlit 화면에서 기준일, 시가총액·거래대금, 수급 집계일, RSI 기준을 조정하고 검색 결과를 CSV로 내려받거나 텔레그램으로 보낼 수 있습니다. 기존 FastAPI TradingView 웹훅은 그대로 유지됩니다.

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

메인 배너에는 [CNN Fear & Greed Index](https://www.cnn.com/markets/fear-and-greed)를 표시합니다. 미국 증시 심리지표이며 15분 동안 캐시됩니다. CNN 응답이 없거나 형식이 바뀌면 조회 불가로 안내합니다. 처음에는 가장 최근 평일을 표시합니다. 정확한 KRX 영업일이 필요하면 사이드바의 `KRX 최근 영업일 확인`을 눌러 조회하세요. 실제 검색에는 `.env`의 `KRX_ID`, `KRX_PW`가 필요하며 텔레그램 전송에는 `TELEGRAM_TOKEN`, `TELEGRAM_CHAT_ID`가 필요합니다. `.env`는 화면을 다시 실행할 때 다시 읽습니다. 이 웹 UI도 실제 주문을 전송하지 않습니다.

스캔 기준일 위쪽의 `오늘의 시장 브리핑`은 PyKRX의 코스피·코스닥 종가와 20일 이동평균, 투자자별 순매수, 종목 등락 현황 및 업종별 종목 등락률을 바탕으로 한 시가총액 가중 업종 성과를 표시합니다. 원/달러(`KRW=X`)와 나스닥(`^IXIC`)은 yfinance에서 조회합니다. 브리핑은 10분 캐시되며, 데이터 제공처별 조회 실패는 해당 카드나 섹션에만 표시됩니다.

스캔 결과에는 수급·RSI·목표/손절 손익비 요약과 TradingView 차트 링크가 포함됩니다. 상단 경제 일정은 Investing.com 공개 페이지의 HTML을 파싱하며 30분 캐시됩니다. 사이트가 일정을 서버 응답에 포함하지 않거나 요청을 차단하면 안내 문구를 표시합니다. 한·미 단기금리 그래프는 FRED의 `FEDFUNDS`와 한국 `IRSTCI01KRM156N` 월간 공개 CSV 시계열을 비교하며 1시간 캐시됩니다. 스프레드는 한국 단기금리에서 미국 연방기금 실효금리를 뺀 값입니다.

### AWS Lightsail 배포

Ubuntu Lightsail용 systemd·Nginx 구성은 [`deploy/lightsail/README.md`](./deploy/lightsail/README.md)에 있습니다. Streamlit은 Nginx Basic Auth와 HTTPS 뒤에 두고, TradingView 웹훅만 별도 경로로 공개합니다. HTTPS에는 도메인이 필요하며, `.env`는 서버에서 직접 만들고 업로드 아카이브나 저장소에 넣지 마세요. 공개 배포 전 `.env.example`의 빈 KRX 항목을 실제 값으로 채우고, 이미 외부에 공유된 자격 증명은 변경하세요.

기존 Lightsail 서버의 직접 HTTP 방식으로 배포할 때는 프로젝트 루트에서 `.\deploy.ps1`을 실행합니다. 이 스크립트는 `lightsail-seoul.pem` 키 파일이 로컬 `.ssh` 폴더에 준비되어 있는지 확인하고 GitHub에 푸시한 뒤 `http://52.79.147.36:8501`의 Streamlit 앱을 갱신합니다. 이 방식은 인증·HTTPS 없이 앱을 인터넷에 공개하므로 민감한 정보를 입력하지 마세요. 키 파일은 저장소에 포함되지 않습니다.

### 장중 실시간 후보 알림 (Kiwoom OpenAPI+)

`kiwoom_realtime_scanner.py`는 HTS에 저장한 조건검색식 결과를 구독하고, 수신된 실시간 체결로 5분봉을 만들어 RSI 회복·양봉·거래량 증가 조건을 감시합니다. **분석/알림 전용이며 주문은 전송하지 않습니다.** 기존 PyKRX 일봉 스캐너와는 별도 프로그램입니다.

실행 전에 Windows에 Kiwoom OpenAPI+ 모듈과 OCX 컨트롤을 설치·등록하고, Kiwoom 서비스 이용 등록을 완료해야 합니다. HTS에서 사용할 조건검색식을 저장하고, 로그인 가능한 환경이어야 합니다. 이 프로그램은 32비트 Python 전용 가상환경을 사용합니다.

프로젝트 폴더의 PowerShell 터미널에서 의존성을 설치하고 HTS 조건식 이름 목록을 확인합니다:

```powershell
.\.venv-openapi32\Scripts\python.exe -m pip install -r requirements-openapi32.txt
.\.venv-openapi32\Scripts\python.exe .\kiwoom_realtime_scanner.py
```

로그인 창에서 직접 로그인한 뒤, 출력된 이름과 정확히 일치하는 조건식을 지정해 실행합니다:

```powershell
.\.venv-openapi32\Scripts\python.exe .\kiwoom_realtime_scanner.py --condition "저장한 조건식 이름"
```

프로그램 시작 후 5분봉이 쌓여야 하므로 신호 계산까지 최대 약 100분의 준비 시간이 필요합니다. `--rsi-pullback-max`와 `--volume-multiple`로 기본 반등 기준을 조정할 수 있습니다. 텔레그램 알림은 선택 사항이며 `.env`에 `TELEGRAM_TOKEN`, `TELEGRAM_CHAT_ID`를 설정합니다. OCX가 없거나 등록되지 않은 경우 프로그램은 오류를 표시하고 종료합니다. 실제 로그인, 조건식 수신, 실시간 시세 연결은 해당 Kiwoom 설치 및 사용자 로그인 이후에만 확인할 수 있습니다.

## Strategy Tester와 Paper Trading의 차이

Pine `strategy()`는 차트의 Strategy Tester에서 가상 체결을 시뮬레이션합니다.
TradingView의 별도 Paper Trading 계좌에 Pine 전략이 직접 자동 주문을 넣는 기능과는 다릅니다.
이 스크립트는 Strategy Tester용이며, 실제 주문이나 웹훅을 전송하지 않습니다.

## 참고 자료 검토

- [Pine Screener](https://www.tradingview.com/support/solutions/43000742436-tradingview-pine-screener-key-features-and-requirements/)는 watchlist와 최대 4,000개 지수 구성 종목을 스캔할 수 있지만 `strategy()` 스크립트는 지원하지 않습니다. 후보 종목 탐색에는 별도의 호환 `indicator()`가 필요합니다.
- [Strategy Tester 문서](https://www.tradingview.com/pine-script-docs/concepts/strategies/)에서 Deep Backtesting, 거래 상세, 최대 낙폭, Profit Factor, Buy & Hold 비교 등을 확인할 수 있습니다. 제공되는 기능 범위에서 여러 기간과 종목으로 비교하세요.
- [2026 Pine 릴리스 노트](https://www.tradingview.com/pine-script-docs/release-notes/)의 1-tick 공격자 방향 데이터는 일봉 스윙 전략에 맞지 않아 적용하지 않았습니다.
- [GitHub의 RSI 30 예제](https://github.com/vriken/market-flows/blob/main/rsi_turbo/rsi30_turbo_levels.pine)는 확정된 전일 SPY와 200일 SMA를 비교하는 시장 국면 필터를 사용합니다. 이 아이디어만 참고해 단순 필터로 구현했으며 레버리지·터보 상품 로직은 가져오지 않았습니다.
- [GitHub의 공개 Pine 예제](https://github.com/TradersPost/pinescript-agents/blob/main/projects/daily-bias-fvg-strategy.pine)는 일봉 OHLC를 `lookahead_on`으로 오프셋 없이 요청하는 부분이 있어 과거 봉에 미래 데이터가 반영될 수 있습니다. 해당 FVG 코드는 채택하지 않았습니다. 본 전략은 [TradingView 권장 방식](https://www.tradingview.com/pine-script-docs/concepts/other-timeframes-and-data/)대로 완료된 일봉 값만 요청합니다.
- [Reddit의 사용자 전략 논의](https://www.reddit.com/r/pinescript/comments/1wqqqpk/how_i_built_an_aidriven_swingtrading_pipeline_llm/)에는 시장 국면·추세 필터를 쓰는 개인 프로젝트가 소개되어 있지만, 작성자가 보고한 성과는 39건 중 승률 38.5%였습니다. 표본이 작고 독립 검증이 아니므로, 커뮤니티 아이디어를 성과 근거로 간주하지 않았습니다.
