# FMA 오디오·XAI 구현 현황

작성일: 2026-12-06. [설계 명세](fma-audio-xai-implementation-plan.md) · [실행 가이드](fma-run-guide.md)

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
- RTX 4060 Ti 16 GB에서 `torch 2.14.1+cu130`으로 GPU 행렬 역전파, 기본 결합 모델 학습 1 step, 기존 합성 데이터 bundle의 CUDA 재로딩·예측·그룹 Shapley·Grad-CAM·IG를 확인했다. CLI에서는 `--device cuda`, GUI에서는 계산 장치 `cuda`를 선택한다.

**위 학습 결과는 합성 데이터에 대한 동작 검증이다. 실제 FMA 인기도 성능·추론 품질·일반화를 입증하지 않는다.** 학습의 성공 조건으로 특정 R²나 결합 모델의 우승을 주장하지 않는다.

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

## 다음 실험과 남은 기능

1. 원본 Medium 전체 다운로드·체크섬·QA를 완료하고 실제 정제 곡 수, 장르·타깃 분포를 확정한다.
2. 1,000곡 pilot으로 T148 추출·메모리·학습 시간과 CPU/GPU 비용을 측정한다. CUDA 설치와 소규모 연산 검증은 완료했으며 전체 실험의 batch size·VRAM·학습 시간 측정은 남아 있다.
3. 동일 cohort의 주요 모델·장르 ablation을 튜닝하고 설정을 고정한 뒤 3 seeds와 test 비교를 실행한다.
4. 공식 T518 LightGBM 보조 기준, seed/baseline/steps 설명 안정성의 일괄 집계, 최종 대표 사례 선택을 추가한다.
5. GUI에 사전 계산된 전체·장르 성능표와 설명 검증 결과를 체계적으로 연결하고 실제 음악으로 시연 리허설을 수행한다.

가상 EQ/gain 편집, 사전학습 AST/MERT, 자동 장르 분류, 외부 공개 배포는 선택 확장이며 이번 첫 구현에 포함되지 않았다.
