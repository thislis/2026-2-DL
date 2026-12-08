# Music Style Transfer 연구 목록

음악 스타일 전환(music style transfer) 연구를 조사한 문헌 목록이다. FMA 버전에서 확인된 예측 성능의 한계와 아직 구현되지 않은 스타일 전환·음원 편집 기능을 연결할 방법을 찾기 위해 정리했다. 아래 내용은 문헌 조사 결과이며 본 저장소에서 실행한 실험이 아니다. 표의 "가져올 점"은 이 프로젝트에 적용할 수 있는 아이디어 후보이고, 검증된 실측이나 구현 약속이 아니다.

## 조사 배경

두 실험 결과가 오디오 특성 기반 인기 예측의 한계를 문서로 남겼다.

- [FMA 전체 모델 실험 결과](fma-full-model-results.md)에서 모든 모델이 학습 평균 기준선을 겨우 이기는 수준(test RMSE-log 최소 0.8894, R²-log 최대 0.091)이었고 딥러닝 모델은 LightGBM을 이기지 못했다.
- [스테나인 인기 등급 실험 결과](../stanine-and-Rankit/results.md)와 [최종 비교 보고서](../stanine-and-Rankit/final-model-comparison.html)에서 9등급 재현율은 0.00%였고, 보고서는 홍보 예산 배분이나 히트곡 선별에 쓸 수 있는 성능이 아니라고 결론지었다.

한편 [프로젝트 개요](../project-overview.md)의 조언 카드는 장르 유지 수정과 스타일 전환을 별개 시나리오로 제안했다([제안서, 5쪽](../prepare/proposal_music_popularity_xai-1.pdf)). 현재 `fma/advice.py`의 조언 카드는 속성 수준의 what-if이고 카드 자체가 일반 매핑임을 명시하며, 가상 EQ/gain 편집은 [구현 현황](implementation-status.md)에서 미구현 선택 확장으로 남아 있다.

따라서 예측기가 아니라 **조언을 실제 음원으로 들을 수 있게 만드는 고리**가 남은 과제이고, 이 문서는 그 고리를 채울 수 있는 연구를 모은 것이다.

## 스타일 전환의 정의

기준이 되는 정의는 Cífka의 박사논문이다. [Deep learning methods for music style transfer](https://hal.ip-paris.fr/tel-03499991) (Institut Polytechnique de Paris, 2021)은 원샷 스타일 전환을 한 곡의 스타일을 다른 곡에 이식하면서 내용은 보존하는 일로 정의하고, 기보(MIDI) 반주 스타일 전환과 오디오 음색 전환 두 도메인에서 구현한다. 스타일을 어떤 차원으로 정의하느냐(음색, 장르, 그루브, 이펙트·마스터링, 보컬 음색)에 따라 방법과 평가가 달라지므로 아래 목록을 도메인별로 나눴다.

## 연구 목록

### A. 오디오 도메인 전환 (파형 입력 → 파형 출력)

FMA MP3에 직접 적용할 수 있는 방법이다.

| 연구 | 하는 일 | 가져올 점 |
|---|---|---|
| [DDSP](https://github.com/magenta/ddsp) (Engel 외, ICLR 2020) · [음색 전환 Colab](https://github.com/magenta/ddsp/blob/main/ddsp/colab/demos/timbre_transfer.ipynb) | 미분 가능 신디사이저로 음색을 전환한다. 피치·음량·배음 제어가 해석 가능하다. | 사전학습 모델로 즉시 청취 데모를 만들 수 있다. 제어 손잡이가 조언 카드의 특성군(음색·음압)과 대응된다. |
| [RAVE](https://arxiv.org/abs/2111.05011) (Caillon·Esling, ISMIR 2021) · [코드](https://github.com/acids-ircam/RAVE) | 빠른 실시간 오디오 VAE. 잠재 재디코딩으로 스타일을 전환한다. | 로컬 GPU로 학습·추론할 수 있는 규모다. 장르별 디코더를 만들면 인코딩 1회로 장르별 렌더링을 비교할 수 있다. |
| [A Universal Music Translation Network](https://arxiv.org/abs/1805.07848) (Mor·Wolf·Polyak·Taigman, ICLR 2019) | 공유 인코더와 스타일별 디코더로 악기·스타일 간 번역을 수행한다. | 스타일 전환 시나리오와 같은 구조다. 같은 곡의 인코딩으로 여러 장르 판본을 낸다. |
| [Vector-Quantized Timbre Representation](https://arxiv.org/abs/2007.06349) (Bitton·Esling·Harada, 2020) | VQ-VAE로 음색과 음량을 분리하고 원샷 음색 전환을 수행한다. | 음량을 고정한 채 음색만 옮길 수 있다는 근거다. 조언 카드의 음색·음압 특성군 분리와 일치한다. |
| [TimbreTron](https://www.cs.toronto.edu/~huang/TimbreTron/index.html) (Cífka·Şimşekli·Richard, ICLR 2019) | CQT 표현 위의 CycleGAN이다. 쌍 데이터가 필요 없다. | FMA에는 장르 라벨만 있고 정렬된 쌍이 없어 unpaired 학습이 적합하다. CQT 축이 주파수 계열 설명과 정렬된다. |

### B. 생성 조건부 전환 (대상 스타일로 재생성)

| 연구 | 하는 일 | 가져올 점 |
|---|---|---|
| [MusicGen](https://arxiv.org/abs/2306.05284) (Copet 외, NeurIPS 2023) | 오디오 토큰 언어 모델. 텍스트 스타일과 멜로디 조건화를 함께 쓴다. | 멜로디를 유지한 채 스타일 프롬프트로 장르를 바꾼 판본을 만들 수 있다. 로컬 실행을 전제로 검토한다. |
| [Music ControlNet](https://arxiv.org/abs/2311.07069) (Wu·Bryan 외, 2023) | 확산 모델에 시간 변화형 멜로디·다이내믹·리듬 제어를 적용한다. 제어를 부분적으로만 지정할 수 있다. | 일부 제어만 지정하는 방식이 조언 카드의 고정 속성·변경 속성 구조와 같다. |

### C. 오디오 이펙트·마스터링 전환

계획 중인 가상 EQ/gain 편집 확장에 대응하는 연구다.

| 연구 | 하는 일 | 가져올 점 |
|---|---|---|
| [DeepAFx-ST](https://arxiv.org/abs/2207.08759) (Steinmetz·Bryan·Reiss, ICASSP 2023) · [코드](https://github.com/csteinmetz1/DeepAFx-ST) | 미분 가능 DSP로 레퍼런스 음원의 이펙트 체인(EQ·컴프레션·리버브) 스타일을 옮긴다. | 가상 EQ/gain 편집의 연구 버전이다. 해석 가능한 이펙트 파라미터로 밝기·음압 조언을 실제 편집으로 바꾼다. |
| [st-ito](https://csteinmetz1.github.io/st-ito/) (Steinmetz, ISMIR 2024) | 사전학습 인코더의 유사도를 최적화해 레퍼런스 제작 스타일에 맞춘다. | 임베딩 유사도 기반 매칭의 후속 형태다. |
| [Matchering 2.0](https://github.com/sergree/matchering) (오픈소스, GPL-3.0) | 레퍼런스 트랙의 EQ·음량·캐릭터를 매칭하는 파이썬 도구다. 학습이 필요 없다. | 학습 없이 장르 대표곡처럼 들리게 만드는 가장 빠른 수단이다. pedalboard와 함께 EQ/gain 카드의 렌더링에 쓸 수 있다. |

### D. 기보(MIDI) 스타일 전환

반주·연주 수준의 조언으로 확장할 때 참고한다.

| 연구 | 하는 일 | 가져올 점 |
|---|---|---|
| [Groove2Groove](https://groove2groove.telecom-paris.fr/) (Cífka·Şimşekli·Richard, ISMIR 2020) | 인공적으로 정렬한 쌍 데이터로 학습한 원샷 반주 스타일 전환이다. | 실제 정렬 쌍 없이 지도학습 데이터를 만드는 방식을 참고할 수 있다. |
| [Symbolic Music Genre Transfer with Cycle-Consistent GANs](https://arxiv.org/abs/1809.07575) (Brunner 외, ICTAI 2018) | CycleGAN으로 MIDI 장르를 전환하고 장르 분류기로 검증한다. | 분류기로 전환 성공 여부를 검증하는 구조가 등급 모델에 그대로 적용된다. |
| [MuseMorphose](https://arxiv.org/abs/2105.04090) (Wu·Yang, IEEE/ACM TASLP 2023) | Transformer VAE로 마디 단위 속성(리듬 밀도, 폴리포니)을 슬라이더로 조절한다. | 속성 손잡이로 전곡을 편집하는 UX가 조언 카드와 같고, 마디 단위가 Grad-CAM 구간과 유사하다. |
| [Music FaderNets](https://arxiv.org/abs/2007.15474) (Tan·Herremans, ISMIR 2020) | 잠재 공간의 저수준 속성 페이더와 라벨 약 1%만 쓰는 고수준 목표 학습을 제안한다. | 특성 손잡이에서 오디오로 이어지는 선례다. 준지도 고수준 목표는 9등급 라벨 구조와 비슷하다. |

### E. 가창 음성 변환 (참고)

[so-vits-svc](https://github.com/svc-develop-team/so-vits-svc/)(AGPL-3.0)와 [RVC](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) 등 성숙한 오픈소스가 있지만 보컬 음색 전용이라 이 프로젝트의 주 대상에서는 벗어난다.

## 적용 아이디어: 재추출–재예측 루프 (계획)

현재 조언 카드는 속성 편집을 시뮬레이션할 뿐이다. 스타일 전환을 실제 음원에 적용하면 반사실(counterfactual)을 실측으로 바꿀 수 있다. 아래는 계획이며 실행한 결과가 아니다.

1. 전환·편집 모델로 곡의 파생 버전을 렌더링한다.
2. 기존 전처리 파이프라인으로 파생 음원에서 T148·Mel을 재추출한다.
3. 기존 등급·회귀 모델로 파생 음원을 다시 예측한다.
4. 원곡과 편집본의 예측 차이를 실측 Δ로 보고하고 두 음원의 A/B 청취를 제공한다.

새 모델 학습 없이 기존 추론·설명 자산을 재사용한다는 게 이 루프의 장점이다. Brunner 외(2018)가 장르 분류기로 전환을 검증한 것과 같은 구조다.

## 우선 추천과 확인 사항

1. **DDSP 음색 전환 Colab** — 사전학습 모델로 청취 가능한 데모를 가장 빨리 만든다.
2. **Matchering + pedalboard** — 학습 없이 EQ/gain 카드의 편집음을 렌더링한다.
3. **재추출–재예측 루프** — 기존 모델로 조언 카드의 예측 변화를 실측으로 검증한다.

실행 전에 확인할 사항은 다음과 같다.

- RAVE·MusicGen의 로컬 GPU(4060 Ti) 메모리 적합성과 처리 시간을 별도로 측정한다.
- 전환음의 품질 평가 방법(청취, 음질 저하 지표)을 정한다. 현재 예측 모델이 편집 전후를 구분할 만큼 민감한지도 확인해야 한다.
- Matchering(GPL-3.0), so-vits-svc(AGPL-3.0) 등 도구의 라이선스가 결과물 배포 조건과 맞는지 확인한다.

[전체 모델 실험 결과](fma-full-model-results.md) · [구현 현황](implementation-status.md) · [프로젝트 개요](../project-overview.md)
