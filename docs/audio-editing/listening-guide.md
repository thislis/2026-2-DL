# 블라인드 A/B 청취 평가 실행

실험 진행자가 로컬 폴더를 지정하면 청취자는 원곡과 두 후보를 같은 위치에서 듣고 각각 평가할 수 있다. 곡 순서와 A·B 배정은 참여 코드에 따라 달라진다. 파일명·방법명·인기도 예측은 청취 화면에 표시하지 않는다. [비교 실험과 표본 계획](evaluation-protocol.md)

## 두 편집 방법을 같은 곡에서 비교하기

[개발 검증](run-guide.md)에 쓰는 같은 표본을 두 방법으로 실행했다면 [청취 파일 준비 도구](../../scripts/prepare_fma_listening.py)로 원곡과 두 편집본을 한 번에 음량 보정할 수 있다. 사용 가능한 음원만 대상으로 로컬에서 실행한다. 세 명령 모두 새 폴더 이름을 사용한다.

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_fma_edits.py --method fixed --run fma-fixed-01
.\.venv\Scripts\python.exe scripts/evaluate_fma_edits.py --method manual --run fma-manual-01
.\.venv\Scripts\python.exe scripts/prepare_fma_listening.py --left runs/fma-fixed-01 --right runs/fma-manual-01 --output runs/listening
```

여기서 A 파일은 고정 주파수, B 파일은 측정 기반 주파수로 만든 첫 적합 후보다. 두 방법의 구간이 다르면 두 구간을 포함해 듣는다. `auto`와 `xai`를 짝지을 때도 같은 명령을 쓴다. `summary.json`은 준비 단계에서 음원이 같은 자동 동률과 목표·방향 불일치 등 보류 사유를 집계한다. 이 곡들은 청취 폴더를 만들지 않으므로 응답 집계와 함께 보고한다.

## 실험 폴더 직접 준비

곡마다 하나의 폴더에 시작점·프레임 수·채널·샘플레이트가 같은 WAV 세 개를 넣는다. 각 파일은 0.4–30초, 모노 또는 스테레오, 8 kHz 이상, 최대 100 MiB다. 직접 저장한 편집본이나 다른 편집 방법으로 렌더한 후보를 비교할 수 있다.

```text
runs/listening/
  song-01/
    original.wav
    A.wav
    B.wav
    manifest.json
  song-02/
    original.wav
    A.wav
    B.wav
```

선택 파일 `manifest.json`에 안내할 목표·보호 요소, 두 편집 방법과 반복해서 들을 구간을 적는다. 아래는 30초 클립의 예시다. `start`와 `end`는 WAV 시작점 기준 초이고 생략하면 전체가 재생된다. `goal`과 `protect`는 참여자에게 보이므로 방법을 짐작할 수 있는 표현은 피한다.

```json
{
  "goal": "가사가 더 잘 들리도록 반주를 조정했습니다.",
  "protect": "원래 보컬의 음색과 기타의 존재감",
  "methods": {"A": "반주 게인", "B": "반주 중역 EQ"},
  "start": 5,
  "end": 14
}
```

`manifest.json`이 없으면 같은 폴더의 `comparison.json`에서 두 설정과 편집 범위를 읽는다. 이 경우 파일 A·B를 비교 기록의 첫째·둘째 후보 순으로 둔다. 두 JSON 파일이 모두 없으면 원래 파일명을 기준으로 결과를 구분한다. 평가가 시작되면 곡 폴더 구성과 내용을 고정하고 변경된 실험은 새 폴더에 준비한다.

## 실행과 응답

기본 FMA GUI 환경을 준비한 뒤 저장소 루트에서 실행한다. 실험 폴더는 실행 인자로만 지정한다.

```powershell
.\.venv\Scripts\python.exe -m streamlit run apps/fma_edit_listening.py --server.address 127.0.0.1 --server.port 8531 -- --experiment runs/listening
```

1. 브라우저에서 `http://127.0.0.1:8531`을 연다. 청취자마다 다른 참여 코드를 입력한다. 영문·숫자·밑줄·하이픈 2–32자를 쓸 수 있다. 같은 코드로 접속하면 저장한 다음 문항부터 이어 간다.
2. 원곡·A안·B안을 전환해 듣는다. 통합 음량과 트루피크를 검사하고 동일한 목표 음량을 적용한 세 파일을 함께 재생한다. 구간 반복을 끄면 클립 전체를 확인할 수 있다.
3. 두 안 각각의 목표 달성·원곡 보존·자연스러움에 1–5점을 준다. 들린 문제와 위치는 선택 사항이다. 선호는 A안·B안·차이 없음·둘 다 부적합 중에서 선택하고 응답을 저장한다.
4. 마지막 문항이 끝나면 **참여자 변경**으로 다음 청취자를 맞는다. 응답은 `실험 폴더/responses/참여 코드 SHA-256/001.json`처럼 문항별로 저장한다. 같은 코드의 중복 제출은 먼저 저장된 응답을 유지한다.

## 결과 해석

본 비교의 좌우 배정 수 차이는 한 건 이내다. 원곡 12곡을 넣으면 본 비교 12문항에 같은 후보를 양쪽에 놓는 확인 문항 1개와 이전 문항의 좌우를 바꾼 반복 1개를 더한다. 음량 보정 후 두 후보의 샘플이 완전히 같은 본 비교는 자동 동률로 남긴다.

- `kind`가 `main`인 응답에서 `mapping.A`와 `mapping.B`를 이용해 청취 화면의 각 안을 실제 파일·방법과 연결한다. `ratings`에 두 버전의 점수와 들린 문제가, `preference`와 `note`에 선택과 메모가 있다.
- `identity`는 차이 없음 선택 여부, `repeat`는 순서를 바꿔도 같은 방법을 선택했는지 점검한다. 두 유형은 본 비교의 선호 비율에서 제외한다. `automatic_tie`가 참인 경우 청취 점수가 비어 있다.
- 문항별 파일에는 원본 채널 PCM 해시와 음량 보정값도 기록된다. 청취 결과는 음악에 대한 선호와 편집 목표에 사용한다. [청취 앱](../../apps/fma_edit_listening.py) · [배정·음량 보정·저장 코드](../../src/music_popularity/fma/editing/listening.py)

## 응답 요약

모든 곡에서 `A.wav`와 `B.wav`가 각각 같은 비교 방법을 가리키도록 준비한다. 제작자 채택 여부와 제3자 청취 선호는 실험 폴더를 분리한다. 청취 후 저장소 루트에서 [집계 스크립트](../../scripts/summarize_fma_listening.py)를 실행한다.

```powershell
.\.venv\Scripts\python.exe scripts/summarize_fma_listening.py --experiment runs/listening --output runs/listening/ratings-summary.json
```

`--output`을 생략하면 화면에 출력하며 기존 파일은 덮어쓰지 않는다. 청취에 오르기 전에 렌더에 실패한 곡 수와 후보가 없었던 곡 수는 실행 기록에서 확인해 `--render-failed`와 `--no-candidate`에 각각 정수로 지정한다. 생략하면 미확인으로 남는다(`null`).

- `songs`에는 본 비교 응답이 있는 곡을 폴더명 정렬 순서대로 번호만 붙여 기록한다. `main`은 본 비교 수, `rated`는 실제 평가 수다. 자동 동률은 `automatic_ties`에 별도로 세며 점수·선호의 분모에서 뺀다. 중간에 그만둔 참여자의 저장된 본 비교도 포함한다.
- `song_weighted`는 곡별 점수 중앙값, 선호 비율, 문제 지적 비율을 각각 곡당 같은 가중치로 평균한 값이다. `A`와 `B`는 원래 파일 기준이다. `tie`와 `neither`는 청취자가 선택한 동률과 양쪽 거부를 가리킨다. `songs_intent_and_preservation_ge4`는 목표와 보존의 중앙값이 모두 4점 이상인 곡 수다.
- `B_minus_A`는 같은 청취자가 낸 두 점수의 차이를 곡별로 중앙값 낸다. 선호 차이는 B 선택 비율에서 A 선택 비율을 뺀다. `listener_sd_B_minus_A`는 각 청취자의 평균 차이 사이의 표본 표준편차다. `controls`에서 동일 음원에 동률을 고른 수와 반복 때 실제 선택이 일치한 수를 따로 확인한다.
- `bootstrap.song_ci95`는 곡을 복원 추출해 구한 평균 차이의 2.5·97.5백분위다. 기본값은 `--draws 5000 --seed 42`다. 모든 평가 곡의 `manifest.json`에 `"artist_group": "g01"`처럼 같은 아티스트에 같은 문자열을 지정하면 `artist_ci95`도 계산한다. 아티스트를 복원 추출할 때 해당 곡들을 함께 뽑는다. 독립적인 재표집 단위가 둘 미만이거나 그룹 정보가 부족하면 해당 구간은 `null`이다.

요약에는 참여 코드·해시·메모·곡명·아티스트명·방법명이 들어가지 않는다. 소수 응답만 있는 곡은 개인 점수가 드러날 수 있으므로 원자료와 곡별 표는 로컬에 보관하고 외부에는 충분히 모인 집계만 공유한다.
