# 2026-2-DL · Spotify 트랙 인기 예측과 설명

곡의 오디오 속성과 장르로 Spotify 인기 지수(0~100점)를 예측하고, 장르별로 예측 근거를 설명한다. 최종 산출물은 아티스트가 유지하고 싶은 속성을 고정한 채 편곡 후보와 예상 점수 변화를 비교하는 **곡별 조언 카드**다. [프로젝트 개요](docs/project-overview.md) · [제안서 PDF](docs/prepare/proposal_music_popularity_xai-1.pdf)

## 저장소 구조

| 경로 | 용도 |
|---|---|
| `src/music_popularity/` | 음악 인기 예측 패키지 |
| `configs/` | 데이터와 모델의 실험 설정 |
| `tests/` | 패키지 동작을 확인하는 테스트 |
| `pyproject.toml`, `uv.lock` | 패키지 정의와 의존성 버전 |
| `data/raw/`, `data/processed/<dataset-id>/` | 원본 데이터와 데이터셋별 전처리 결과 |
| `runs/<run-id>/` | 실험별 모델과 평가 결과 |
| [models/](models/README.md) | GitHub 공유용 실험별 대표 가중치, 선정 시드와 입력 설정 |
| [models/fma/fusion-s42/](models/fma/fusion-s42/) | FMA 누적 재생 수 회귀 모델 |
| [models/fma/stanine-s42-audio/](models/fma/stanine-s42-audio/) | FMA 9등급 예측 GUI의 기본 모델과 추론·설명에 필요한 파일 |
| `docs/<버전>/` | 해당 버전의 구현 계획, 실행 가이드, 모델 설명 |

코드·설정·잠금 파일은 Git으로 관리한다. 원본 및 가공 데이터, 실험 결과, 가상 환경은 로컬에 보관한다. 저장소 작업 규칙과 변경 내역은 [기여 지침](AGENTS.md)과 [작업 기록](docs/history.md)에서 확인할 수 있다.

## 버전별 문서

| 버전 | 문서 |
|---|---|
| 음악 데이터 탐색기 | [데이터셋 분포·이상치 및 단일 음원 Mel 분석 실행 가이드](docs/data-explorer/run-guide.md) |
| PoC | [실행 가이드](docs/PoC/run-guide.md) · [구현 계획과 모델 구조](docs/PoC/implementation-plan.md) |
| Spotify 후속 설계 | [실행 및 산출물 계획](docs/next-version/execution-plan.md) |
| FMA 오디오·XAI 버전 (개발 중) | [실행 가이드](docs/next-version/fma-run-guide.md) · [구현 현황](docs/next-version/implementation-status.md) · [QA·pilot 실측 결과](docs/next-version/fma-qa-pilot-results.md) · [모델·설명·GUI 구현 계획](docs/next-version/fma-audio-xai-implementation-plan.md) · [연구 설계 원안](docs/next-version/FMA_Music_Popularity_Implementation_Plan_KO.md) · [Music Style Transfer 연구 목록](docs/next-version/music-style-transfer-list.md) |
| FMA 재생 수 예측 개선 버전 | [구현 계획](docs/improve-performance/implementation-plan.md) · [실행 가이드](docs/improve-performance/run-guide.md) · [실험 결과](docs/improve-performance/results.md) |
| FMA Rankit·스테나인 인기 등급 버전 | [최종 비교 보고서 (HTML)](docs/stanine-and-Rankit/final-model-comparison.html) · [음원 GUI·학습 실행 가이드](docs/stanine-and-Rankit/run-guide.md) · [실험 결과](docs/stanine-and-Rankit/results.md) · [구현·실험 계획](docs/stanine-and-Rankit/implementation-plan.md) · [Large 단일 장르 보강 계획](docs/stanine-and-Rankit/large-single-genre-plan.md) |
| FMA 재생 수·스테나인 예측의 장르별 이상치·불균형 처리 | [과제별 8조건 실험 실행 가이드](docs/add-preprocessing-and-solve-data-imbalance/run-guide.md) · [비교 실험 설계](docs/add-preprocessing-and-solve-data-imbalance/implementation-plan.md) |
| FMA 9등급 제외와 재생 수 분포 조정 | [학습·재개·평가 실행 가이드](docs/level9-get-out/run-guide.md) · [Experimental 학습곡 사용 여부를 포함한 비교 설계](docs/level9-get-out/implementation-plan.md) |
| FMA 정제 데이터셋 | [정제 계획](docs/fma-normalized/plan.md) · [생성과 사용](docs/fma-normalized/run-guide.md) · [곡 수·분포·검증 결과](docs/fma-normalized/results.md) |
| FMA normalized-v2.5 | [학습·검증·테스트에서 9등급을 제외한 데이터셋 생성과 사용](docs/normalized-v2.5/run-guide.md) |
| FMA 아티스트 이력·구간별 전문가 모델 (개발 중) | [7개 모델 검증 결과 보고서 (HTML)](docs/fma-artist-moe/results.html) · [실행·재개 가이드](docs/fma-artist-moe/run-guide.md) · [예비 실험 결과](docs/fma-artist-moe/pilot-results.md) · [실험 및 구현 계획](docs/fma-artist-moe/experiment-plan.md) · [분포와 기존 실측 결과](docs/fma-artist-moe/research-summary.md) · [아티스트 100명 예비 조사](docs/fma-artist-moe/artist-history.md) · [모델 구조와 편집 설명](docs/fma-artist-moe/model-design.md) |
| FMA 음원 편집 피드백 | [GUI 실행·편집·검증 결과](docs/audio-editing/run-guide.md) · [악기 분리·StemFX 준비](docs/audio-editing/model-setup.md) · [블라인드 청취 평가](docs/audio-editing/listening-guide.md) · [재편곡·선호 탐색 실험](docs/audio-editing/research-guide.md) · [구현 설계](docs/audio-editing/implementation-plan.md) · [방법 조사](docs/audio-editing/method-review.md) · [평가 계획](docs/audio-editing/evaluation-protocol.md) |
| FMA 장르 변환 | [GUI 실행·원곡과 변환곡 비교](docs/genre-transfer/run-guide.md) · [음원과 장르 설정의 영향·검증 결과](docs/genre-transfer/validation.md) · [ACE-Step Cover 설치](docs/genre-transfer/cover-setup.md) |
