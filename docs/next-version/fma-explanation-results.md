# FMA 설명 안정성과 대표 사례

전체 학습 모델의 test 설명 집계를 완료했다. 선정한 트리는 lightgbm이며 주 seed의 설명 표본은 240곡이다. 결합 모델은 동일한 대표 12곡에 세 seed의 설명을 계산했다.

각 seed에 동일한 training background를 적용했다. TreeSHAP은 200곡, 결합 그룹 Shapley는 그중 앞의 32곡과 32쌍의 정방향·역방향 순열을 사용했다. 결합 모델의 정형 기여는 오디오를 고정하고, Grad-CAM과 IG는 T148과 장르를 고정했다.

설명 계산 성공 410건, 계산 실패 0건, 수치 합 검사를 통과하지 못한 설명 6건, 0인 Grad-CAM 4건을 기록했다. 가림 대조가 정의된 행은 288개, 재초기화 지도 비교가 정의된 행은 48개다.

## 안정성

같은 곡과 유효 셀에서 부호를 보존한 Pearson 상관과 절대 기여 상위 10%의 겹침률을 계산했다. 허용 오차를 넘은 설명과 상수 지도는 유효 쌍 평균에서 제외했다. 분모와 원인별 상태는 stability-pairs.csv에 남겼다. 모델 seed 비교는 배경·순열·IG baseline·steps를 고정했다.

| 방법 | 변경 항목 | 고정 조건 | 유효/시도 | 평균 상관 | 평균 상위 겹침 |
|---|---|---|---:|---:|---:|
| gradcam | model_seed | same XAI settings | 29/36 | -0.005 | 0.129 |
| group-shap | model_seed | same XAI settings | 36/36 | 0.912 | 0.889 |
| ig | baseline | steps=128 | 11/12 | 0.111 | 0.172 |
| ig | baseline | steps=64 | 8/12 | 0.114 | 0.159 |
| ig | steps | baseline=silence | 9/12 | 0.999 | 0.987 |
| ig | steps | baseline=train_mean | 11/12 | 0.994 | 0.955 |
| ig-silence-64 | model_seed | same XAI settings | 28/36 | 0.030 | 0.152 |
| tree-shap | model_seed | fixed train background | 36/36 | 0.951 | 0.687 |

## 대표곡

학습 청취수 사분위와 장르별 층을 순환해 설명 표본을 구성했다. 그 안에서 seed 42 결합 모델의 절대 로그 오차가 가장 큰 4곡과 나머지 층화 순서의 8곡을 선정했다. 큰 오차와 드문 장르를 의도적으로 포함하므로 표의 평균은 전체 test 분포를 대표하지 않는다.

| track ID | 장르 | 청취수 사분위 | 선정 이유 | 절대 로그 오차 |
|---:|---|---:|---|---:|
| 757 | Soul-RnB | 1 | 층화 순서 | 1.407 |
| 1047 | Blues | 3 | 층화 순서 | 0.285 |
| 53228 | Pop | 2 | 층화 순서 | 0.048 |
| 46331 | Pop | 1 | 층화 순서 | 1.067 |
| 133493 | Rock | 3 | 층화 순서 | 0.342 |
| 145911 | Easy Listening | 2 | 층화 순서 | 0.058 |
| 134790 | Instrumental | 4 | 층화 순서 | 0.235 |
| 16994 | Rock | 4 | 층화 순서 | 0.808 |
| 11019 | Experimental | 4 | 큰 오차 | 2.714 |
| 114209 | Instrumental | 1 | 큰 오차 | 2.484 |
| 114204 | Instrumental | 1 | 큰 오차 | 2.285 |
| 7385 | Experimental | 4 | 큰 오차 | 2.712 |

곡별 지도와 수치 기여는 로컬 결과 디렉터리의 seed/track ID별 arrays.npz에 있다. 설명 버전·모델 hash·조건·기준값·수렴 오차는 같은 디렉터리의 explanations.json에 있다. 가림 효과와 재초기화 비교의 방법별 결과는 deletion-summary.csv와 randomization-summary.csv에서 확인한다.

실행 규칙과 명령은 [설명 실험 프로토콜](fma-explanation-protocol.md)에 기록했다.
