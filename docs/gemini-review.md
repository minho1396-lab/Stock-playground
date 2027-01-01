# Gemini 자문 별도 보관 실험

화면 기준은 cf414df다. 학습센터의 가상 판단 복기에서 결과를 조회한다. 조회는 SQLite mode=ro를 사용하며 빈 디렉터리와 DB를 만들지 않는다. 실시간 심사 함수, 과거 판정 원장, 모델 학습기와 주문 서비스는 이 모듈을 호출하지 않는다. 이전 기록을 모의 자료와 합쳐서 집계하지 않는다.

## 오프라인 확인

저장소 루트의 프로젝트 가상환경에서 실행한다.

    python gemini_review.py demo
    python gemini_review.py report
    python -m pytest -q test_gemini_review.py

demo는 시세와 응답을 모두 합성한다. 첫 표본은 보류를 먼저 확정한 후 자문을 기록한다. 두 번째는 같은 시세로 저장된 의견을 읽어 반영 기록을 남긴다. 양쪽 판정은 모의 입력값이다. API 또는 Astra를 실제로 호출하지 않는다. 모의 자료는 사용자 홈의 .mv-review/demo/advice.sqlite3에 유지된다. 여러 번 실행하면 같은 DB에서 집계한다.

## 요청과 워커 분리

새 시세를 캡처한 시각으로 quote_at을 바꾸고 매 심사에 고유한 decision을 준다. verdict는 모의 표본의 판정으로 approve, hold, reject 중 하나다. 입력은 심사 시점에 이미 관측된 수치만 허용한다.

    {"decision":"example-001","verdict":"hold","snapshot":{"market":"KRX","ticker":"005930","quote_at":"2027-01-01T10:00:00+09:00","evidence":{"price":100,"volume":120,"rsi":75}}}

    python gemini_review.py submit --snapshot sample.json
    python gemini_review.py worker
    python gemini_review.py report

submit은 근거와 당시 판정을 한 트랜잭션에 고정한다. 자문 대기나 네트워크 처리는 없다. worker는 호출 가능 작업을 최대 한 건 처리하고 종료한다. 별도 연구 스케줄러가 필요할 때만 다시 실행한다. report는 집계만 출력한다. 기본 worker는 합성 응답만 사용한다. 동일한 로컬 디스크와 동일 사용자 홈을 쓰는 별도 프로세스로 실행한다. 시세부터 300초가 지나면 신규 처리와 캐시 재사용을 중단한다.

시세가 바뀌면 새로운 의사결정 ID를 써야 한다. 시세 시각의 오프셋은 UTC로 정규화한다. 시장, 종목, 시각, 숫자 근거의 SHA-256, 모델, 위험 검토 프롬프트 버전이 하나라도 다르면 별도 작업이 된다. 시세 기준시각이 없거나 미래인 자료, 허용하지 않은 결과 필드와 잘못된 숫자는 받지 않는다. 캡처된 숫자의 진위와 파생 지표의 계산 시점은 공급 측에서 검증해야 한다.

## 독립 모의 심사에서의 연결

Queue.submit(id, snapshot)으로 요청한다. lookup(path, snapshot, cutoff=UTC초)는 해당 시각까지 끝난 유효 자문만 반환한다. 없으면 즉시 None이다. 당시 판단을 재현할 때는 반드시 원래 심사 입력 마감 시각을 cutoff로 전달한다. 자문이 실제로 모의 입력에 포함된 경우에만 Queue.seal(id, verdict, used_key=key)로 기록한다. 조회 자체는 사용 증빙이 아니다. 판정 후 도착분은 별도 복기 자료로만 활용한다. 배치 제출은 기본 미반영이다. 실제 Astra 입력 추적을 하려면 모의 심사 호출 직전의 입력 영수증과 독립 고유 심사 ID가 필요하다. 과거 승인 이유나 실거래 사용 여부를 재구성하지 않는다.

## 별도 프로젝트 사용 조건

실제 호출 검증은 별도 승인을 받고 금액과 Google AI Studio의 해당 모델 가용성, 프로젝트의 RPM·RPD·TPM을 확인한 후에만 진행한다. 격리하려면 제출·워커·보고에 모두 --isolated를 사용한다. 연구 프로젝트 전용 키 MV_RESEARCH_GEMINI_KEY와 양의 정수 MV_RESEARCH_RPM, MV_RESEARCH_DAILY를 워커에만 제공한다. 운영 키 대체 사용은 금지한다. 키가 다른 것만으로 프로젝트 격리가 입증되지 않는다. 연구 DB는 .mv-review/isolated/advice.sqlite3이다. 이 실험은 단독 프로젝트, 하나의 공유 DB가 전제다. 운영 한도 원장과 연동하지 않는다.

워커는 지정한 한도와 실험 상한(연속 60초 2회, 미국 태평양 자정 기준 하루 10회) 중 작은 값을 적용한다. 모든 시장과 재시도가 한도를 공유한다. 429는 공통 대기, 일시 서버 오류는 작업별 대기를 사용한다. 최대 세 번까지 지수 지연, Retry-After, 무작위 분산을 적용한다. 전송 여부가 불확실하면 자동 재전송을 중단하고 미확인 비용으로 남긴다. 대기 기한이 지나면 다음 워커가 정리한다. 상태 조회는 예약을 만들지 않는다.

## 비용 비교

합성 입력 500토큰과 출력 80토큰을 가정한다. Gemini 2.5 Flash-Lite 일반 유료 텍스트 기준 100만 토큰당 입력 $0.10, 출력 $0.40이면 1회 $0.000082다. 중복 2건의 개별 호출은 $0.000164, 완료 캐시 사용은 $0.000082다. 중복 없는 신규 근거 2건의 비용은 그대로다. 재시도는 호출 수에 포함한다. 토큰 미수신분은 미확인으로 집계한다. 무료 한도 내에서는 요금 절감보다 호출 여유가 이점이다. 표본의 지연이나 토큰은 실서비스 측정치로 사용할 수 없다.

- [공식 가격](https://ai.google.dev/gemini-api/docs/pricing)
- [프로젝트 한도](https://ai.google.dev/gemini-api/docs/rate-limits)
- [API 응답과 사용량](https://ai.google.dev/api/generate-content)
