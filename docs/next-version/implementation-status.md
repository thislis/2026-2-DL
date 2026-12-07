# FMA 오디오·XAI 구현 현황

갱신일: 2026-12-07. [설계 명세](fma-audio-xai-implementation-plan.md) · [실행 가이드](fma-run-guide.md) · [전체 QA·pilot 실측 결과](fma-qa-pilot-results.md)

## 구현한 기능

| 영역 | 현재 동작 |
|---|---|
| 환경·CLI | Python 3.11, 선택 의존성·PyTorch 2.14.1 lock, Windows/Linux CUDA 13.0 빌드, 기존 PoC와 분리한 `fma` 하위 명령 |
| 원본 확보 | 공식 Metadata/Medium 다운로드, 이어받기, 공식 SHA-1·로컬 SHA-256, ZIP 검사·해제 |
| 데이터 | 2/3단 헤더 검사, small 포함 Medium, 공식 split, 파일/PCM·artist/album 누출 검사, 제외 내역 |
| 특성 | 같은 PCM의 T148·log-Mel, train 통계·UNK vocabulary, hash 기반 캐시와 완료 marker |
| 모델 | 평균·장르 평균·RF·LightGBM·FT-style·CNN·CNN–FT 결합, warm-start·early stopping |
| 비교 | validation 가중치 C2, 장르 제외 설정, 전체·장르 지표, seed 비교·아티스트 bootstrap |
| 설명 | TreeSHAP·조건부 그룹 Shapley·Grad-CAM·IG, 수치 합·수렴·가림·재초기화, 트리 설명 집계 |
| 추론 | hash 검증 모델 bundle, 학습 데이터 없이 온라인 전처리·예측·설명, CPU/CUDA 실행 |
| GUI | 평가곡/파일 업로드, 재생·구간·장르·모델 선택, 예측·설명 지도, 비동기 상태·취소, 결과 ZIP |

코드는 [패키지](../../src/music_popularity/fma/), [설정](../../configs/fma/), [테스트](../../tests/fma/), [GUI 진입점](../../apps/fma_gui.py)에 있다. 데이터·모델·개발용 browser 검증 파일은 Git에 포함하지 않는다.

## 검증한 범위

- 생성한 30초 음원 12개로 prepare → extract → RF 학습 → export → 새 파일 predict → TreeSHAP → 보고서 저장을 실행했다.
- 같은 입력으로 작은 FT·CNN을 학습하고 두 encoder를 이용한 결합 모델의 동결·미세조정을 실행했다. 저장·재로딩 후 그룹 Shapley·Grad-CAM·IG가 같은 예측값을 대상으로 계산되는 것을 확인했다.
- 실제 브라우저에서 업로드 → 예측 → TreeSHAP → ZIP 다운로드를 확인했다. 모델이 없는 화면과 bundle을 등록한 화면은 Streamlit AppTest로도 검사했다.
- 단위·통합 테스트로 분할/중복, 148열·프레임, train-only fit, 캐시/온라인 일치, 설명 수치, bundle 손상, 기존 PoC 회귀를 확인한다.
- 다운로드된 공식 `features.csv` 헤더에서 11개 특성군·7개 통계·518열을 실제 확인했다. T148은 별도로 재추출하는 프로젝트 입력이며 공식 518열과 혼동하지 않는다.
- 공식 Metadata와 Medium 원본의 다운로드·체크섬 검증·압축 해제가 완료됐다. `data/raw/fma/`에서 MP3 25,000개와 tracks/features/genres/echonest CSV를 확인했다. 원본 확보 완료와 전체 음원 QA·전처리 완료는 구분한다.
- RTX 4060 Ti 16 GB에서 `torch 2.14.1+cu130`으로 GPU 행렬 역전파, 기본 결합 모델 학습 1 step, 기존 합성 데이터 bundle의 CUDA 재로딩·예측·그룹 Shapley·Grad-CAM·IG를 확인했다. CLI에서는 `--device cuda`, GUI에서는 계산 장치 `cuda`를 선택한다.
- 실제 Medium 25,000곡의 전체 QA를 완료해 22,433곡(training 18,002 / validation 2,189 / test 2,242)을 확정했다. 장르·타깃·제외 사유를 기록하고 중복 및 알려진 artist/album의 split 간 겹침이 0임을 확인했다.
- 정제 manifest에서 seed 42로 선정한 1,000곡(training 800 / validation 100 / test 100)의 T148·Mel을 99.71초에 추출하고 모든 산출물 hash·train 통계·실음원 온라인 입력 일치를 검증했다. CPU/GPU 연산 15개 조합과 FT·CNN·결합 모델의 실제 pilot 학습 5개 실행으로 시간·RAM·VRAM을 측정했다. [데이터 분포·비용·후속 설정](fma-qa-pilot-results.md)을 참고한다.

**합성 데이터 검증과 실제 1,000곡 pilot은 동작·실행 비용을 확인한 것이다. 최종 FMA 성능·추론 품질·일반화를 입증하지 않는다.** 전체 정제 데이터 학습·튜닝·3 seeds·test 비교는 아직 수행하지 않았으며 특정 R²나 결합 모델의 우승을 주장하지 않는다.

## 설계와 달라진 초기 구현

| 항목 | 초기 구현과 이유 |
|---|---|
| FT | 외부 코드를 복사한 구현이 아닌 numerical tokenizer·PreNorm·ReGLU 기반의 독립 FT-style 모델이다. 저자 구현 체크포인트 호환·정확한 재현을 주장하지 않는다. |
| CNN pooling | 평균 pooling과 명시적 frame mask를 사용한다. 채널·표현 차원·결합 구조는 계획을 따르며 pooling 정책을 구현 문서로 고정한다. |
| 디코더 | soundfile/libsndfile를 사용한다. 현재 지원 형식은 FFmpeg 없이 처리한다. |
| UNK | 고정 seed의 train genre dropout 5%를 적용하며 양의 dropout을 요청한 작은 cohort도 최소 한 곡은 UNK로 학습한다. |
| 설명 표본 | 현재 CLI는 고정 seed 장르별 순환 선택을 사용한다. train 청취 구간까지 반영한 최종 240곡·12곡 선정과 오차 사례 규칙은 후속 실험 작업이다. |
| GUI 저장 | 업로드 bytes·결과는 세션 메모리, 설명 캐시는 TTL·개수 제한으로 관리한다. 디스크 원본 업로드 보존은 하지 않는다. |
| 취소·timeout | 단계 경계에서 협력적으로 처리한다. 단일 native 작업 강제 중단·자동 GPU→CPU 재시도는 미구현이다. |

FT 방식의 근거는 [저자 저장소](https://github.com/yandex-research/rtdl-revisiting-models), 오디오 특성 정의는 [FMA 공식 코드](https://github.com/mdeff/fma/blob/master/features.py)를 참고했다. 정확한 실행 환경은 lock과 각 bundle의 `environment.json`으로 남긴다.

## 음원 추론 GUI

평가곡을 선택하거나 음원을 업로드하면 저장된 모델이 예상 재생 수를 계산한다. CNN·결합 모델에서는 예측에 기여한 구간도 들을 수 있다. [GUI 사용법](fma-run-guide.md#6-로컬-gui-실행과-확인)

2026-12-07 로컬 Edge에서 FMA validation 곡 `001893.mp3`를 업로드하고 `fma-full-v1-fusion-s42`를 CPU로 실행했다. 장르 미상 입력에서 예상 재생 수 1,169회, 유효 음원 29.98초, 오디오 플레이어와 Grad-CAM 오버레이 표시까지 확인했다.

## 다음 실험과 남은 기능

1. 확정한 22,433곡 전체의 T148·Mel을 추출하고 전체 training 통계를 fit한다. 동일 cohort의 주요 모델·장르 ablation을 튜닝하고 설정을 고정한 뒤 3 seeds와 test 비교를 실행한다.
2. 공식 T518 LightGBM 보조 기준, seed/baseline/steps 설명 안정성의 일괄 집계, 최종 대표 사례 선택을 추가한다.

가상 EQ/gain 편집, 사전학습 AST/MERT, 자동 장르 분류, 외부 공개 배포는 선택 확장이며 이번 첫 구현에 포함되지 않았다.
