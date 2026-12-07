# FMA 전체 QA와 1,000곡 pilot 결과

완료일: **2026-12-07**. 전체 원본 QA와 1,000곡 pilot의 특성 추출·CPU/GPU 학습 비용 측정을 완료했다. 전체 정제 데이터의 특성 추출·본 학습은 다음 실험이다.

## 실험 범위와 측정 기준

- 원본은 공식 FMA Medium 25,000개 MP3와 메타데이터다. 다운로드 SHA-1 검증과 SHA-256 기록을 완료한 파일을 사용한다.
- 전체 QA 데이터셋은 `fma-medium-v1`, pilot은 `fma-medium-pilot1000-v1`이다. 타깃은 `log1p(track.listens)`이며 Spotify popularity 점수가 아니다.
- 전체 원본에서 길이·디코딩·타깃·정확한 PCM 중복·아티스트/앨범의 분할 간 겹침을 검사한다. 기존 제외 규칙을 유지하며 제외 ID와 사유를 보관한다. 음향 RMS·clipping·silence 통계는 진단용으로 기록하고 추가 제외 기준으로 사용하지 않는다.
- pilot은 전체 QA를 통과한 manifest에서 공식 training/validation/test별 800/100/100곡을 고정 seed 42로 비복원 추출한다. 각 split에서 모든 장르를 최소 한 곡 포함하고 남은 수를 장르별 잔여 곡 수에 비례해 배분한다. 타깃값은 표본 선정에 사용하지 않는다. 공식 분할을 다시 섞지 않는다.
- 같은 시작 30초 PCM으로 T148 148열과 128×1292 log-Mel을 생성한다. 수치·Mel 통계와 장르 사전은 pilot training 800곡에서만 계산한다. pilot의 통계를 전체 데이터 학습에 재사용하지 않는다.
- CPU/GPU 비용은 실행 시간, 프로세스 CPU 시간, RAM working set, PyTorch CUDA 할당·예약 메모리로 기록한다. 전기요금이나 클라우드 과금 측정값이 아니다. CUDA 할당량에는 다른 프로그램이나 디스플레이 메모리가 포함되지 않는다.
- 학습은 실행 비용을 측정하는 짧은 pilot이다. 최종 튜닝·3 seeds·test 평가·모델 우승 판정은 수행하지 않는다. test에 대해서는 데이터·전처리 무결성만 검사한다.

## 장비와 실행 설정

| 항목 | 설정 |
|---|---|
| CPU | AMD Ryzen 5 7500F, 6 cores / 12 threads |
| RAM | 설치 용량 64 GB |
| GPU | NVIDIA GeForce RTX 4060 Ti, 16 GB |
| OS / Python | Windows / Python 3.11.18 |
| PyTorch / CUDA 빌드 | 2.14.1+cu130 / 13.0 |
| QA / 특성 추출 | thread workers 4, native BLAS/OpenMP/Numba threads 1 |
| 정밀도 | float32 학습, autocast 미사용; Mel 캐시 float16 |

RAM은 Windows `GetProcessMemoryInfo`를 주기적으로 샘플링한 working set이다. 측정 간격과 측정 범위는 각 JSON에 기록한다. 병렬 QA·추출은 결과를 원본 순서로 집계하며, 순차 실행과의 동일성을 테스트한다.

PyTorch backend 기본값은 matmul precision `highest`, CUDA matmul TF32 비허용, cuDNN TF32 허용이다. cuDNN benchmark는 끄고 deterministic을 켰다. 측정마다 OS 파일 캐시를 비우지는 않았으므로 디스크의 cold-start 측정값으로 해석하지 않는다.

## 재현과 산출물

재현 명령은 [실행 가이드](fma-run-guide.md)에 기록한다. 로컬 데이터와 `runs/` 산출물은 Git에서 제외하고, 이 문서에는 주요 확정 결과를 보관한다.

- 전체 QA: `data/processed/fma-medium-v1/{manifest.parquet,exclusions.csv,qa.json,provenance.json,qa-summary/}`
- pilot 선정: `data/processed/fma-medium-pilot1000-v1/selection-allocation.csv`, `provenance.json`
- pilot 특성: 같은 폴더의 `acoustic.parquet`, `mel-cache/`, `stats.npz`, `features-complete.json`
- 실행 계측: `runs/fma-pilot-measurements/`
- 배치별 CPU/GPU 비교: `runs/fma-pilot-profile-{cpu,gpu}/`

## 전체 원본 QA 결과

25,000곡 중 **22,433곡**을 확정했다. 전체 QA·요약 저장은 **350.41초**, 프로세스 CPU 시간은 **1,172.41초**, 샘플링 최대 working set은 **471.71 MiB**였다. 여러 worker의 CPU 시간이 합산되므로 wall time보다 클 수 있다. QA 초반에는 짧은 코드 테스트도 병행했으므로 독점 장비에서의 최대 처리량으로 해석하지 않는다.

| 분할 | 정제 후 곡 수 | pilot 곡 수 |
|---|---:|---:|
| training | 18,002 | 800 |
| validation | 2,189 | 100 |
| test | 2,242 | 100 |
| 합계 | 22,433 | 1,000 |

| 최종 기록된 제외 사유 | 곡 수 |
|---|---:|
| 알려진 album ID가 공식 split 간 겹침 | 2,470 |
| 표준 PCM 중복 | 76 |
| 디코딩 실패 | 15 |
| 29초 미만 | 6 |
| 합계 | 2,567 |

중복 검사를 먼저 수행하고 이어서 알려진 artist/album ID가 분할을 넘나드는 그룹의 곡을 모두 제외했다. 사유 표는 곡마다 저장된 최종 사유를 센 것이며 독립적인 모든 원인 발생 횟수는 아니다. 공식 split 자체는 유지했다. 최종 manifest의 track ID·PCM 중복, 알려진 artist/album의 cross-split 그룹은 모두 **0**이다. 실제 유효 PCM의 최단 길이는 **29.9646초**다.

정제 후 16개 장르가 모두 남았고 pilot의 각 split에도 16개 장르가 포함된다. 전체 장르 분포는 다음과 같다.

| 장르 | 곡 수 | 장르 | 곡 수 |
|---|---:|---|---:|
| Rock | 6,766 | Classical | 614 |
| Electronic | 5,381 | Jazz | 370 |
| Hip-Hop | 2,013 | Country | 176 |
| Experimental | 1,893 | Soul-RnB | 153 |
| Folk | 1,475 | Old-Time / Historic | 141 |
| Instrumental | 1,265 | Spoken | 103 |
| Pop | 1,059 | Blues | 72 |
| International | 931 | Easy Listening | 21 |

| 분할 | listens 최솟값 | 중앙값 | 최댓값 | log1p(listens) 중앙값 |
|---|---:|---:|---:|---:|
| 전체 | 102 | 1,053 | 543,252 | 6.96035 |
| training | 112 | 1,056 | 433,992 | 6.96319 |
| validation | 102 | 967 | 107,451 | 6.87523 |
| test | 224 | 1,101.5 | 543,252 | 7.00534 |

정제 후 타깃 0과 미상 장르는 없다. 타깃·장르 분포를 보고 모델을 선택한 것은 아니며 test 성능은 계산하지 않았다. 작은 장르의 pilot 표본은 비용 측정에 사용하며 장르별 예측 성능을 결론짓기에 부족하다.

음향 진단에서 RMS `<1e-5`인 곡은 1개, `abs(sample)>=0.999` 비율이 1%를 넘는 곡은 231개였다. silence ratio가 95%를 넘는 곡은 없었다. 이 값은 추가 제외에 쓰지 않았다. 일부 파일은 mpg123 진단 메시지를 출력해도 디코더가 PCM을 반환했으며, 반환값·길이·finite 검사를 통과하면 유지했다. 따라서 QA 통과가 원본의 무손상이나 청감 품질을 보장하지는 않는다.

디코딩·길이 문제로 제외한 21곡은 별도 순차 실행에서도 모두 같은 종류의 검사에서 제외됐다. 병렬 처리 때문에 정상 파일을 제외한 사례는 이 재검사에서 발견되지 않았다.

## 1,000곡 특성 추출과 무결성

| 측정 항목 | 실측값 |
|---|---:|
| T148·Mel 추출 전체 wall time | 99.71초 |
| 프로세스 CPU 시간 | 295.95초 |
| 최대 샘플링 working set | 368.82 MiB |
| 신규 추출 / 캐시 재사용 | 1,000 / 0곡 |
| Mel 캐시 | 283,479,700 bytes |
| 재개용 feature-work | 284,269,964 bytes |
| pilot 디렉터리 전체 | 568,983,834 bytes |

1,005개 산출물 hash와 1,000개 Mel/mask를 모두 검증했다. T148은 `[1000,148]`, Mel은 곡마다 `[128,1292]`이며 finite 검사를 통과했다. training 800곡의 수치 median/mean/std와 유효 Mel frame 1,033,160개의 평균·표준편차를 재계산한 오차는 모두 0이었다. T148 통계는 저장된 float32 dtype을, Mel 누적은 float64를 유지해 기존 추출 규약과 대조했다.

실제 training 곡 `680`, validation 곡 `1893`을 시작 0초에서 온라인 전처리한 결과, source/PCM hash·mask가 일치했고 raw/정규화 T148·정규화 Mel의 최대 절대 오차는 모두 **0**이었다. 이는 두 실음원에 대한 온라인 대조와 전체 캐시 무결성 검사이며 모든 업로드 형식의 검증을 의미하지는 않는다.

## CPU/GPU 학습 연산 비교

같은 seed·training 입력·batch 1을 대상으로 워밍업 1회 후 학습 step 3회의 평균을 측정했다. 입력은 RAM에 미리 읽었고 host→device 복사, forward, MSE, backward, gradient clipping, AdamW, CUDA synchronize를 포함했다. import·파일 읽기·모델 생성·validation·checkpoint 저장은 제외한다. CPU는 PyTorch threads 6 / interop 1이며, 결합 모델은 encoder 전체를 학습하는 조건이다.

| 모델 | CPU step | GPU step | 이번 측정에서 CPU/GPU 시간비 |
|---|---:|---:|---:|
| FT-style | 7.600 ms | 5.425 ms | 1.40× |
| CNN | 148.993 ms | 10.801 ms | 13.79× |
| CNN–FT 결합 | 155.647 ms | 13.242 ms | 11.75× |

| 모델 | GPU batch | 평균 step | 처리량 | CUDA 최대 할당 / 예약 |
|---|---:|---:|---:|---:|
| FT-style | 16 | 7.063 ms | 2,265.29곡/초 | 0.037 / 0.055 GiB |
| CNN | 16 | 184.118 ms | 86.90곡/초 | 3.075 / 4.557 GiB |
| CNN–FT 결합 | 16 | 188.672 ms | 84.80곡/초 | 3.077 / 4.568 GiB |

GPU에서는 세 모델 모두 batch 1/4/8/16을 통과했다. 이 표는 짧은 반복 batch 실험이므로 전체 epoch 처리량이나 최대 수용 가능한 batch 크기로 해석하지 않는다. FT의 실제 학습 batch 128은 아래 epoch 실험에서 별도로 확인한다.

## 실제 pilot epoch 실행

training 800곡·validation 100곡, seed 42, 원래 모델 크기를 사용했다. FT는 batch 128, CNN·결합은 batch 16이다. 시간은 데이터 로딩·학습·validation·모델 및 smoke/background 저장을 포함하는 `train()` 호출 전체이며 Python/package import는 제외한다. 각 실행은 순차로 수행했다.

| 모델 / 장치 | 학습량 | 전체 wall time | CPU 시간 | 최대 RAM working set | CUDA 최대 할당 / 예약 |
|---|---|---:|---:|---:|---:|
| FT-style / CPU | 1 epoch | 5.27초 | 21.23초 | 1.208 GiB | 해당 없음 |
| FT-style / GPU | 1 epoch | 2.50초 | 2.06초 | 1.455 GiB | 0.173 / 0.223 GiB |
| CNN / CPU | 1 epoch | 153.46초 | 894.56초 | 3.861 GiB | 해당 없음 |
| CNN / GPU | 1 epoch | 15.02초 | 70.56초 | 1.677 GiB | 3.066 / 4.545 GiB |
| CNN–FT 결합 / GPU | 동결 1 + 미세조정 1 epoch | 21.35초 | 107.80초 | 1.688 GiB | 3.067 / 4.570 GiB |

동일 학습량의 전체 호출 시간비는 FT에서 CPU/GPU **2.11×**, CNN에서 **10.22×**였다. 결합 모델 CPU 전체 epoch는 실행하지 않았으며 앞 절의 동일 batch 학습 연산 비교만 있다.

결합 모델은 이번 pilot에서 저장한 FT·CNN encoder를 불러왔다. `history.csv`에서 첫 epoch의 동결과 두 번째 epoch의 미세조정을 확인했다. GPU epoch 내부 시간(학습+해당 epoch validation)은 FT **0.340초**, CNN **12.234초**, 결합 동결 **6.399초**·미세조정 **11.963초**다. 전체 호출 시간과 구분해야 한다.

모델·학습 이력·validation 예측과 지표는 `runs/fma-pilot-{ft,cnn}-{cpu,cuda}-s42/`, `runs/fma-pilot-fusion-cuda-s42/`에 있다. 이 모델은 비용 확인을 위한 1–2 epoch 결과이며 최종 추천 모델이나 시연용 학습 완료 모델이 아니다. CPU/GPU에서 dropout과 수치 연산 경로가 달라 결과가 동일하지 않을 수 있으며, 이 실험으로 모델별 성능 우열을 주장하지 않는다. **test 평가를 수행하지 않았다.**

## 다음 전체 실험에 적용할 설정

1. QA를 다시 하지 않고 `fma-medium-v1`의 확정 manifest를 사용해 전체 T148·Mel을 추출한다. pilot의 `stats.npz`·장르 사전·encoder checkpoint를 본 실험의 warm-start로 사용하지 않는다. 본 실험은 전체 training에서 통계를 다시 fit하고 같은 전체 cohort의 FT·CNN을 학습한 뒤 결합한다.
2. 추출 workers 4 / native threads 1, 학습 CPU threads 6, FT batch 128, CNN·결합 batch 16, float32를 시작 설정으로 유지한다. 이 장비에서 해당 배치가 동작함을 확인했으며, batch 최대치 탐색이나 AMP 튜닝은 수행하지 않았다.
3. **조건부 추정:** pilot 평균을 22,433곡에 단순 비례하면 전체 추출 약 **37.3분**, 현재처럼 Mel과 재개용 중간 캐시를 함께 유지할 때 약 **11.9 GiB**다. 전체 분포·파일 캐시·병렬 효율에 따라 실제 값은 달라진다. 완료 전 중간 캐시는 지우지 않는다.
4. **조건부 추정:** training 규모비 약 22.5배를 epoch 내부 시간에 적용하면 전체 GPU epoch는 FT 약 **8초**, CNN 약 **4.6분**, 결합 동결 약 **2.4분**·미세조정 약 **4.5분**이다. validation 비율이 완전히 같지는 않고 고정 비용·학습 종료 시점·튜닝 횟수가 달라 전체 실험 시간은 별도 관리한다. 이는 전체 데이터의 실측값이 아니다.
5. 업로드 추론·SHAP/Grad-CAM/IG의 cold/warm 지연시간, 설명 안정성 및 GUI 시연은 이번 비용 측정에 포함하지 않았다. 후속 설명·GUI 단계에서 실제 학습 모델을 사용해 측정한다.

## 검증 기록

- QA·병렬 추출·기존 전처리·CLI: 19개 테스트 통과. SHAP/Matplotlib의 기존 pending deprecation 경고 3건.
- pilot 선정: 3개 테스트 통과. 정확한 수·공식 split·장르 포함·seed 재현성·타깃 독립성을 확인했다.
- 실제 원본: 디코딩/길이 제외 21곡의 순차 재검사, 정제 manifest의 중복·누출 0 확인.
- 실제 pilot: 1,005개 hash, 1,000개 Mel/mask, train 통계·vocab, 두 실음원의 온라인 대조 통과.
- 기본 구조의 CPU/GPU 학습 연산 15개 조합과 실제 epoch 학습 5개 실행 완료. CUDA OOM·비정상 loss 없이 완료했다.
