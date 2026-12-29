# 연구실 설치와 교체

공개 main 76327874af433dccaa7c8be8703cf10105e659df에서 분리한 research_lab 전용이다. 배포 대상은 격리된 파일 디렉터리다. 웹 서버나 상시 프로세스가 없고 설치 후 아무 작업도 자동 실행하지 않는다. 기존 deploy.ps1과 서비스 파일을 사용하지 않는다. 운영 사용자의 홈, 거래 시스템 경로, 자격 증명 및 계좌 데이터를 공유하지 않는다.

## 새 릴리스 검증

Linux x86_64와 CPython 3.12에서 확인했다. LightGBM에는 OpenMP 런타임이 필요하다. 새 디렉터리에서 ZIP을 풀면 research_lab이 생긴다. 기존 소스와 병합하지 않는다. 의존성은 검토된 휠 저장소에서 별도 가상환경에 설치한다. 아래 예시에서 wheelhouse는 미리 준비한 의존성 폴더다. 네트워크 사용이 허용된 별도 준비 환경에서 `python3.12 -m pip download --only-binary=:all: -r research_lab/requirements.txt -d wheelhouse`로 만들 수 있다.

```sh
set -eu
root="$HOME/stock-lab"
mkdir -p "$root/releases"
release=$(mktemp -d "$root/releases/build.XXXXXX")
python3.12 -m zipfile -e stock-lab.zip "$release"
python3.12 -m venv "$release/venv"
"$release/venv/bin/python" -m pip install --no-index --find-links=wheelhouse -r "$release/research_lab/requirements.txt"
"$release/venv/bin/python" -m pip check
sh "$release/research_lab/smoke.sh" "$release/venv/bin/python"
```

## 로컬 연구 버전 선택 및 롤백

위 테스트가 모두 성공한 뒤 연구 전용 심볼릭 링크만 원자적으로 교체한다. 아래 명령은 GNU Linux용이며 같은 셸에서 실행한다. 실제 서비스와 공유하는 경로에는 적용하지 않는다.

```sh
previous=$(readlink "$root/current" || true)
ln -s "$release" "$root/new-$$"
mv -Tf "$root/new-$$" "$root/current"
printf '%s\n' "$previous" > "$release/previous"
```

장애 시 새 분석을 중단하고 다음처럼 직전 경로로 되돌린다. 최초 설치라면 이전 경로가 없으므로 링크 사용만 중단한다. 이전 릴리스와 실험 결과는 덮어쓰지 않는다.

```sh
previous=$(cat "$root/current/previous")
test -n "$previous" && test -d "$previous/research_lab"
ln -s "$previous" "$root/back-$$"
mv -Tf "$root/back-$$" "$root/current"
```

## 평가 명령

research_lab에서 설치한 가상환경의 Python을 사용한다. smoke.sh는 3시장 합성 자료로 CLI와 라벨 내보내기를 실행한다. 실제 연구에서는 원본·계획·결과를 저장소 밖의 접근 제한 디렉터리에 두고, 학습자에게 최종 결과나 --labels 파일을 미리 공개하지 않는다.

```sh
python test_walkforward.py /tmp/synthetic-lab.json KR
python walkforward.py /tmp/synthetic-lab.json /tmp/synthetic-result.json
python walkforward.py /tmp/synthetic-lab.json /tmp/synthetic-audit.json --labels
```

출력은 새 파일만 허용한다. 독립 테스트는 실행당 선택된 조합 하나에 한 번만 수행한다. 파일명을 바꾼 재실행까지 차단하지는 않는다. 사전 등록한 데이터 해시·비용·경계·코드 커밋과 결과를 별도 불변 기록으로 보존하고 이미 열어 본 홀드아웃은 다음 실험의 최종 검증에 재사용하지 않는다.

## 입력과 가정

- test_walkforward.sample이 전체 입력 예시다. research_v2는 시장·전략·기준 모델 버전 하나씩만 포함한다. KR 3·5거래일, US 10·20·40거래일, UPBIT 연속 1분봉 5·15·30분은 초기 비교 후보다. 최적 기간이 아니다. closes는 오프셋이 있는 오름차순 마감 시각 배열이다. 주식은 휴장·단축장을 반영한 완전한 거래소 일정이 필요하다. 합성 예시는 연속 날짜를 가짜 세션으로 쓴다.
- decisions는 기존 shadow_v1의 시장·전략·종목·고유 snapshot_id·판단 at·입력 확정 features_at·quality 및 당시 고정 quant 모델과 시각·승인 여부를 사용한다. 과거 모델이 당시까지의 정보만 사용했다는 원천 검증은 별도로 필요하다. prices는 종목 및 benchmark의 mark_v1이며 시점별 실제 수신 known_at이 필요하다. 미래 수정이 반영된 데이터와 장중 미완성 봉은 금지한다.
- 동일 후보 집합을 위해 모든 후보 기간이 성숙한 행만 쓴다. 판단 직후 첫 봉 종가를 가상 진입가로 두고 h봉 후 종가를 사용한다. 편도 rate=(fee_bps+slip_bps)/10000으로 net=종료가/진입가×(1−rate)/(1+rate)−1이다. 수익 양수가 분류 정답이다. labels에는 시장·기간 단위·비용·원천 해시·진입·종료·확정 시각·순수익이 기록된다.
- 기존 Astra 메모리와 원천 ID의 SHA-256 참조를 공유한다. 3·20거래일은 기존 종가 평가와 같은 가정이다. 기존 업비트 1초 후 진입과 새 분봉 진입은 별도 실험이다. 장중 수집기와 재생기의 signal_id를 snapshot_id에 연결할 수 있다. 가상 체결가를 종가로 치환하거나 서로 다른 시간축을 합치지 않는다. 신규 평가기는 기존 Astra 판정이나 결과를 학습 피처로 쓰지 않는다.
- 시간 경계 네 개를 미리 명시한다. 첫 경계 이전은 초기 학습, 이어지는 세 구간은 확장형 검증, 마지막 경계 이후는 최종 홀드아웃이다. 학습과 검증 각각 다음 구간 시작 전 최장 보유 기간만큼 봉을 비우고 그 이전에 실제 확정된 결과만 쓴다. 내부 확률 보정도 학습 후반 25%를 분리하고 같은 간격을 적용한다. 소표본·단일 클래스·순위 비교 상대 부족은 실패로 처리한다.
- 특징은 판단 전 확정된 종목과 벤치마크 21개 종가에서 계산한 5·20봉 변화율과 로그수익률 표준편차다. 고변동은 벤치마크 표준편차가 주식 2.5%, 분봉 0.3% 이상이면 우선 배정한다. 나머지는 20봉 변화율이 주식 ±3%, 분봉 ±0.5% 경계를 넘으면 상승·하락, 그 외 횡보다. 검증 전 고정한 가정이다.
- 기준 quant, 표준화 로지스틱, RF, HGB, LightGBM, Platt 보정 로지스틱, 동시점 후보군 상대 수익 순위를 학습하고 예측 중앙값 초과만 선택하는 LambdaRank, 기존 quant 승인군에서만 이익 여부를 학습하는 메타 필터를 비교한다. 스케일러와 모델은 폴드마다 다시 적합한다. 동일 시각에 최소 두 후보가 필요하다. 과거 전체 모집단을 보존하고 사후 수익으로 후보를 고르지 않는다.
- 확률 임계값 0.5·0.6 및 기간은 검증 세 구간의 후보당 평균 순수익을 동일 가중해 선택한다. 동률은 선언 순서다. 기준과 순위는 고정 이진 선택이다. 레짐별 n, 선택 수, 미선택 0 포함 평균, 단위 원금 누적 손익 하락폭과 해당하는 확률 모델의 Brier 점수를 기록한다. 동시 후보는 종목순이므로 하락폭은 계좌 MDD가 아니다. 서로 다른 기간의 수익을 연율화하지 않았으며 자금 점유율·거래 가능성·중첩 위험은 별도로 검토해야 한다. 실증 결론에는 OFFLINE_FEEDBACK.md의 표본·블록 검정과 ASTRA_MEMORY.md의 비용 검증이 필요하다.
