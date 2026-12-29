# 한국장 연구용 시점별 데이터 수집

현재 구현은 허가받은 파일이나 합성 자료를 한 줄씩 읽어 로컬 SQLite에 보관하고, 특정 시점의 모의 재생 입력을 생성한다. 네트워크 요청과 API 지출은 0이다. 공개 main 7632787의 기존 모듈은 소스만 검토했다.

- kr_realtime_flow.py 171–221은 네이버 basic의 localTradedAt과 integration의 dealTrendInfos를 별도로 읽는다. 거래일 bizdate만으로 수급 발표 시각이나 잠정 여부를 알 수 없다. 일부 누락 수량이 0으로 변환된다. 지수 수급을 종목 수급으로 대체하지 않는다.
- live_market_tracker.py 282–308의 fetched_at은 조회한 로컬 시각이다. 반환 시세만으로 거래소 시각이나 누적 거래량을 복원할 수 없다. 공개 URL이 있다는 이유로 대량 저장 권한을 가정하지 않는다.

## 합성 자료로 실행

Python 3.11 이상, 표준 라이브러리만 사용한다. 패치 적용 디렉터리에서 다음 순서로 실행한다.

```sh
python -I -S kr_snapshot_collector.py ingest demo.research.sqlite < kr_sample_points.jsonl
python -I -S kr_snapshot_collector.py export demo.research.sqlite < kr_sample_plan.json > snapshot.json
python -I -S kr_intraday_replay.py < snapshot.json > replay.json
python -m unittest test_kr_snapshot_collector test_kr_intraday_replay test_offline_feedback
```

예제는 가상 종목의 합성 관측 5개다. 첫 수집은 added 5, 재수집은 duplicates 5이며 재생 결과는 virtual_buy 한 건이다. 수익률이나 전략 성능의 근거로 사용하지 않는다. 파일 변환 실패 시 부분 출력 파일을 재사용하지 않는다.

## 공급 어댑터 계약

허가된 공급기에서 조회 전용으로 내보낸 UTF-8 JSONL을 표준 입력으로 제공한다. 한 줄은 한 종목의 한 필드 한 관측이다. 계획 파일의 sources로 필드마다 공급기를 미리 고정한다.

|필드|의미|
|---|---|
|kind, ticker|kr_point_v1, 앞자리 0을 보존한 6자리 종목코드|
|source|공급자·피드·버전을 구분하는 1–64자 영문 숫자 또는 _ . - 식별자|
|field, value|price는 원/주, volume은 당일 누적 거래량(주), foreign과 institution은 각각 당일 잠정 누적 순매수량(주, 매도 우위는 음수). 누락은 null|
|at|거래소 체결 시각 또는 해당 집계의 실제 기준 시각|
|known_at|연구 수집기가 메시지를 처음 이용할 수 있었던 수신 시각. 두 시각 모두 오프셋 포함 ISO 8601, 저장 시 한국 시각으로 통일|
|status|시세·거래량 observed, 명시적 잠정 수급 provisional, 불명 unknown, 확정 final. 장중 수급에 final을 소급 사용하지 않는다|
|lag_seconds, flags|자동 계산한 수신 지연 초와 복수 품질 표시. missing, invalid_value, invalid_time, stale, unconfirmed. 지연 한도는 가격·거래량 10초, 수급 300초라는 실험 가정|

시각이나 단위가 불명확하면 가짜 값을 생성하지 않는다. 필수 키·시간 형식 오류와 동일 키 충돌은 배치 전체를 거부한다. 누락 행은 재생 시 missing으로 남는다. 같은 ticker, field, source, known_at, at의 동일값은 한 번만 보관하고 별도 수신 시각의 정정치는 보존한다. flagged는 새로 저장된 품질 경고 행 수다.

## 재생 계획과 보존

계획의 kind는 kr_intraday_paper_v1, mode는 paper다. open, close, trading_day는 검증한 당일 세션, asof는 관측 종료, fee_bps와 slip_bps는 편도 비용이다. events의 kind는 intraday_candidate이며 signal_id는 당일 후보 식별자, signal_at은 평가 시각이다. baseline_at에 미리 고정한 price_floor와 min_volume을 사용한다. 각 필드에서 신호까지 관측·수신된 가장 최근 관측을 선택하고 같은 관측 시각이면 마지막 정정치를 사용한다. 품질이 나쁜 최신값을 과거 정상값으로 대체하지 않는다. next_tick은 신호 후 관측되고 종료 시점까지 수신한 첫 가격이다. 전체 틱 피드가 없으면 최초 실제 체결가라고 해석하지 않는다. 결과 해석은 KR_INTRADAY_REPLAY.md를 참고한다.

연구 전용 폴더에 거래일별 *.research.sqlite를 분리하고 같은 날 같은 파일을 재사용한다. 코드 저장소와 클라우드 동기화에서 제외한다. 원본·계획·내보낸 파일·백업은 계약 허용 기간과 내부 보존 한도(제안 30일) 중 짧은 기간까지 보존한다. 만료 목록 검토와 폐기는 별도 승인된 관리 절차로 처리한다. 자동 삭제 기능은 없다.

## 실시간 연결 전 필요한 설정

1. 종목별 실시간 가격·누적 거래량과 외인·기관 잠정 순매수를 각각 제공하는 공급 상품을 선정한다. 장중 잠정 집계 주기, 거래소 범위, 수정·취소 처리, 지연 여부 및 연구용 저장·파생 분석·보존·재배포 권한을 계약별로 확인한다. 미지원 필드는 누락 처리한다.
2. 별도 읽기 전용 공급 프로세스에 허가된 시세 구독 또는 조회 경로, 전용 권한, 종목 목록, 거래소 캘린더, 공급자 필드 매핑과 시간 동기화를 설정한다. 계좌·주문 권한을 부여하지 않는다. 이 패치에는 인증이나 실제 공급기 클라이언트가 없다.
3. 외부 호출 기본값은 차단이다. 허용 시 공급기별 초당 요청 수, 동시 구독 수, 일일 호출·비용 상한을 계약과 승인 예산 중 낮은 값으로 사전 설정한다. 미설정 시 중단한다. 재시도도 예산에 포함하고 한도 초과 시 중단한다. 429 응답은 Retry-After를 따르고 반복 오류 시 수집 공백을 기록한다. 이 제어는 향후 공급 프로세스의 구현 요건이다.
4. 승인·거절·판단 보류 종목을 모두 수집하고 종목·시간대별 예상 대비 수신율, 지연 분포, 품질 경고율, 중복률을 점검한다. 품질 누락 종목을 사후 선별해 성과를 과대평가하지 않는다.
