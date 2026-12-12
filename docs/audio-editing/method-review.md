# 음악 편집 방법 조사와 선택 근거

2026-12-12 기준 조사 · [구현한 편집 기능과 실행 방법](run-guide.md) · [오프라인 실험](research-guide.md)

**완성된 믹스만 있을 때는 작은 EQ 변화부터 들려준다. 특정 악기를 지목하면 원본 스템을 쓰고, 없으면 분리한 스템에서 바뀐 소리만 원곡에 더한다.** 레퍼런스 곡이 있으면 스템별 효과 설정을 예측하는 StemFX를 먼저 시험한다. 멜로디나 연주 자체를 다시 만드는 기능은 별도의 편곡 실험으로 둔다.

선정 기준은 편집 대상을 좁힐 수 있는지, 다른 파트를 보존할 수 있는지, 같은 구간을 다시 채점할 수 있는지, 이번 과제의 장비에서 검증 가능한지다. 아래 모델 사양은 공개 자료에서 확인했다. 이 저장소에서 편집 모델의 음질·지연을 측정하는 절차는 [평가 계획](evaluation-protocol.md)에 있다. [구현 순서와 GUI](implementation-plan.md) · [기존 스타일 전환 문헌 목록](../next-version/music-style-transfer-list.md) · [오디오 편집 연구 총설](https://arxiv.org/abs/2606.23139)

## 어떤 작업을 어디까지 자동화할까

| 사용자가 원하는 결과 | 첫 시험 | 필요한 입력과 남는 한계 |
|---|---|---|
| “후렴이 조금 더 선명했으면 좋겠어” | 원본과 고역 셸프 ±1.5 dB를 비교 | 믹스 한 파일로 가능하다. 심벌·치찰음도 함께 변한다. |
| “보컬은 그대로 두고 반주만 덜 답답하게” | 반주 스템의 저중역 EQ 또는 게인 한 가지 | 별도 스템이 있으면 보컬 트랙을 우회한다. 추정 스템에는 보컬 잔향이 섞일 수 있다. |
| “이 곡의 드럼처럼 단단하게” | 직접 조정한 드럼 믹스와 레퍼런스 기반 효과 전환 비교 | 비슷한 역할의 두 구간과 드럼이 필요하다. 연주가 다르면 톤과 편곡의 차이가 섞인다. |
| “리드 선율을 다른 악기로” | 분리된 리드 또는 MIDI로 음색 교체 | 음정·노트 시작·아티큘레이션 보존을 검증한다. |
| “포크 후렴을 포크 팝 느낌으로” | 보컬과 코드를 고정하고 드럼 한두 마디를 교체 | 악기·리듬·구성 변화가 따른다. 믹싱 전환과 평가 질문이 다르다. |

한 곡을 설명하는 단위로 스템을 사용한 audioLIME은 **바꾼 입력을 귀로 확인하는 방법**의 선례다. 여기서는 개별 음원을 소폭 편집하고 해당 예측기를 직접 다시 실행한다. 인기 예측 변화와 음악가의 선호는 각각 측정한다. [audioLIME](https://arxiv.org/abs/2008.00582) · [분리 음원으로 설명하는 음악 모델](https://arxiv.org/abs/2009.02051)

## 1. 전체 믹스에 적용할 수 있는 편집

| 방식 | 채택 범위와 이유 | 근거 |
|---|---|---|
| 파라메트릭 EQ | 첫 버전. 현재 SciPy로 벨·셸프 필터를 구현할 수 있다. 중심 주파수·폭·게인이 남아 DAW에서 따라 하기 쉽다. | [Audio EQ Cookbook](https://www.w3.org/TR/audio-eq-cookbook/) · [SciPy sosfilt](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfilt.html) |
| 게인·컴프레서·리버브 | 전체 게인은 음량 효과를 확인하는 대조군으로 쓴다. 컴프레서는 드럼 어택과 펌핑, 리버브는 잔향 길이와 경계 처리를 검증하고 도입한다. Pedalboard는 Windows용 효과 후보로 코드가 GPL-3.0이다. | [Pedalboard](https://github.com/spotify/pedalboard) |
| HPSS | 기존 librosa로 타격성·배음 성분의 상대 레벨을 바꿔 보는 저비용 대조군이다. 피아노 어택이나 보컬 자음도 타격성 성분에 들어갈 수 있다. | [librosa HPSS](https://librosa.org/doc/0.11.0/generated/librosa.effects.hpss.html) |
| 마스킹 완화 EQ | 여러 트랙이 있을 때 두 파트의 주파수 겹침을 찾아 한쪽만 줄여 본다. MFCC 기여도 하나로 특정 악기나 주파수의 마스킹을 확정할 근거는 부족하다. | [멀티트랙 마스킹 연구](https://aes.org/publications/elibrary/elibrary-page/?id=17637) |
| 레퍼런스 마스터링 | Matchering 2.0은 주파수 응답·RMS·피크·스테레오 폭을 함께 맞춘다. 여러 요소가 변하므로 독립 비교군으로 둔다. 코드 GPL-3.0. | [Matchering](https://github.com/sergree/matchering) |

FMA 모델 입력은 모노 22.05 kHz다. 스테레오 폭과 11.025 kHz 위의 정보는 이 경로에서 소실되거나 간접적으로만 반영된다. 공간감·초고역을 바꾼 경우에는 원래 채널의 청취 평가를 우선한다. [기본 번들 사양](../../models/fma/fusion-s42/preprocess.json) · [다운믹스 코드](../../src/music_popularity/fma/preprocessing/audio.py)

## 2. 악기별 분리와 리믹스

**스템**은 드럼·베이스·보컬처럼 따로 조절할 수 있게 묶은 오디오 트랙이다. 제작자가 같은 시작점에서 뽑은 실제 스템이 있으면 그것을 사용한다. 믹스에서 추정한 스템은 원하는 악기 외의 소리도 포함할 수 있다. 특히 `other`는 보컬·드럼·베이스를 제외한 여러 소리의 묶음이다.

| 후보 | 실제로 쓸 수 있는 범위 | 결정과 근거 |
|---|---|---|
| HTDemucs | `htdemucs`는 보컬·드럼·베이스·나머지 4종, 44.1 kHz 스테레오. CPU·GPU 경로가 있다. Transformer 내부 조각은 최대 7.8초다. | 첫 기준선. `htdemucs_ft`는 비용이 더 크고 6종 모델은 피아노 누출을 저자도 지적한다. MIT 코드 원본 저장소가 보관 상태여서 커밋과 API를 고정한다. [공식 구현](https://github.com/facebookresearch/demucs) · [텐서 API](https://github.com/facebookresearch/demucs/blob/main/docs/api.md) |
| SCNet | 주파수 대역별로 다른 압축을 쓰는 분리기. 공식 MIT 코드와 MUSDB 학습 체크포인트 링크가 있다. | 같은 편집을 적용해 HTDemucs와 비교한다. StemFX가 내려받는 가중치와 공식 SCNet 가중치의 식별자를 각각 기록한다. [SCNet](https://github.com/starrytong/SCNet) · [StemFX 분리 경로](https://github.com/barry-mir/stemfx) |
| Open-Unmix | UMX-HQ는 공개 가중치에 MIT 표기가 있다. `umxl`은 개별 가중치 조건이 다르다. | 두 주 후보의 설치·호환 실패 시 재현 기준선으로 둔다. [UMX-HQ 가중치](https://zenodo.org/records/3370489) · [모델별 조건](https://github.com/sigsep/open-unmix-pytorch) |
| BS-RoFormer·Mel-Band RoFormer | 대역 분할 방식이 다른 분리기 계열이다. 공개 구현에는 보컬 전용과 다중 출력 등 다양한 체크포인트가 있다. | 보컬 누출이 주된 실패일 때 해당 목적의 가중치를 고른다. 출력 악기·학습 자료·조건을 체크포인트별로 검토한다. [BS](https://arxiv.org/abs/2309.02612) · [Mel-Band](https://arxiv.org/abs/2310.01809) · [공개 가중치 목록](https://github.com/ZFTurbo/Music-Source-Separation-Training/blob/main/docs/pretrained_models.md) |
| SubRoformer | 48 kHz 4종 출력, CPU·CUDA 지원 및 공개 가중치 링크가 있다. | 48 kHz 원본이 많아질 때 추가 비교한다. 현재 검증 2,189곡 중 2,060곡이 44.1 kHz다. [공식 구현](https://github.com/ArchiMickey/SubRoformer) |
| SAM-Audio | 텍스트·시간·시각 단서로 대상 소리를 격리한다. 가중치 접근 요청이 필요하다. | `other` 속 특정 악기나 짧은 소리를 요청한 경우에 한해 시험한다. 추출 결과를 먼저 들어 보고 대상 일치를 확인한다. [공식 구현과 접근 조건](https://github.com/facebookresearch/sam-audio) |
| 직접 신경망 리믹스 | 파트별 게인을 조건으로 분리와 재합성을 함께 최적화하는 접근이다. | 별도 학습 데이터와 모델이 필요하다. 단일 스템 편집에서 누출이 지속될 때 연구 대안으로 둔다. [Joint neural remixing](https://arxiv.org/abs/2107.13634) |

분리기 선택은 **편집한 결과**에 맞춘다. 원래 드럼을 1.5 dB 올린 정답 믹스와 추정 드럼을 같은 폭으로 올린 결과를 비교한다. 스템 복원 점수와 함께 다른 악기의 누출, 킥 어택의 손실, 최종 믹스의 밸런스를 본다. [리믹스 청취 연구](https://hagenw.github.io/pubs/wierstorf_et_al-2017-evaluation_of_source_separation_for_remixing.pdf) · [Beyond SDR](https://arxiv.org/abs/2609.04224)

## 3. 레퍼런스의 믹싱 스타일을 가져오는 방법

레퍼런스는 사용자가 원하는 소리의 예시다. 보컬이 있는 후렴과 악기만 있는 도입부는 효과가 같아도 스펙트럼이 다르다. 원본과 레퍼런스에서 같은 역할의 구간을 고르고, 서로 함께 들리는 파트에만 전환을 허용한다.

| 방법 | 모델이 주는 것 | 프로젝트 적용 판단 |
|---|---|---|
| 제한된 대역 맞춤 | 같은 음량에서 대역별 상대 에너지 차이를 줄이는 작은 EQ | 학습 없는 비교군. 레퍼런스에 맞춘 효과의 추가 가치를 확인하는 기준이다. [필터 설계](https://www.w3.org/TR/audio-eq-cookbook/) |
| **StemFX** | 4개 스템의 10초 오디오를 512차원으로 표현하고, 원본·참조 표현에서 스템별 효과의 종류·순서·파라미터를 예측한다. | **첫 딥러닝 스타일 전환 후보.** 고정한 악기를 제외하고 허용한 효과만 직접 적용할 수 있다. 공개 구현은 MIT, 체크포인트는 허브에서 받아 쓰는 구조다. [논문 4–6쪽](https://arxiv.org/pdf/2607.15634#page=4) · [공식 코드](https://github.com/barry-mir/stemfx) · [API 원문](https://raw.githubusercontent.com/barry-mir/stemfx/main/stemfx/api.py) |
| ST-ITO | 제작 스타일 임베딩을 기준으로 임의의 효과 체인 설정을 추론 시점에 탐색한다. | 파라미터를 직접 제한하기 좋다. 여러 번 렌더하므로 소수 후보를 사전 계산하는 실험으로 둔다. 코드 Apache-2.0. [연구](https://csteinmetz1.github.io/st-ito/) · [구현](https://github.com/csteinmetz1/st-ito) |
| FXencoder·MixFXcloner | 원본과 참조에서 악기별 제작 스타일을 추정해 오디오로 옮긴다. | 공식 44.1 kHz·16비트 스테레오 WAV 경로와 사전학습 모델 링크가 있다. 같은 포맷 왕복 대조를 넣고 StemFX와 비교한다. 코드 MIT. [연구](https://arxiv.org/abs/2211.02247) · [구현](https://github.com/jhtonyKoo/music_mixing_style_transfer) |
| Fx-Encoder++ | 혼합 음원에서 텍스트나 오디오 질의로 악기별 이펙트 표현을 추출한다. | 참조와 가까워졌는지 비교하는 보조 척도다. 같은 임베딩으로 후보 선정과 최종 심사를 모두 하면 평가가 순환한다. CC BY-NC 4.0. [공식 구현](https://github.com/SonyResearch/Fx-Encoder_PlusPlus) |
| DeepAFx-ST | 원본과 참조를 분석해 효과 파라미터를 예측한다. | 파라미터를 보여주는 비교군. Adobe Research License가 적용되는 범위를 확인해야 한다. [공식 코드·모델](https://github.com/adobe-research/DeepAFx-ST) |
| Diff-MST·Diff2Mix | 멀티트랙 믹서의 파라미터를 추정하거나 생성한다. Diff-MST는 트랙 수가 가변이고 Diff2Mix는 참조가 선택 사항이다. | 멀티트랙이 확보되면 전체 믹싱 실험에 적합하다. Diff-MST 코드는 CC BY-NC-SA 4.0이다. [Diff-MST 연구](https://sai-soum.github.io/projects/diffmst.html) · [구현](https://github.com/sai-soum/Diff-MST) · [Diff2Mix](https://arxiv.org/abs/2608.05442) |

**StemFX를 그대로 호출하면 비교 조건이 달라진다.** `transfer_audio`는 10초로 자르거나 패딩하고 기본적으로 각 스템과 합본의 음량을 각각 맞춘다. `embed`와 `transfer`가 돌려준 목록을 읽고, 지정 악기에 적용 가능한 효과만 원래 구간 길이로 렌더한다. 이를 ‘StemFX 제안의 제한 적용’으로 기록한다. 원 논문은 FMA 약 10.5만 곡을 SCNet으로 분리해 학습했다. FMA Medium의 시험곡과 중복될 수 있으므로 새로 확보한 자작곡에서도 확인한다. [API](https://raw.githubusercontent.com/barry-mir/stemfx/main/stemfx/api.py) · [학습 절차, 논문 4쪽](https://arxiv.org/pdf/2607.15634#page=4)

## 4. 연주·악기·장르가 바뀌는 편곡 실험

| 후보 | 활용할 작업 | 우선 적용 범위와 한계 |
|---|---|---|
| DDSP·Basic Pitch | 단선율 리드의 음색 전환 또는 MIDI를 뽑아 다른 가상악기로 재연주 | 실제 리드 스템과 노트 편집이 필요할 때 쓴다. DDSP 원 논문 실험은 단선율 대상이고 Basic Pitch도 악기 한 종류에서 가장 잘 작동한다고 설명한다. [DDSP 4쪽](https://arxiv.org/pdf/2001.04643#page=4) · [Basic Pitch](https://github.com/spotify/basic-pitch) |
| MuseTimbre | 오디오·MIDI의 음정과 레퍼런스 음색으로 새 악기 소리 생성 | 리드 교체 실험용. 제어 모듈과 Stable Audio 3 Medium 기반 모델이 모두 필요하다. [공식 구현](https://github.com/barry-mir/muse-timbre) |
| Stable Audio 3 Small-Music | 시간 마스크를 사용해 특정 파트 안에서 짧은 구간 재생성 | **첫 생성 편집 후보.** 433M, 최대 120초, CPU 지원, 44.1 kHz 스테레오. 드럼 한두 마디만 받아 원곡에 접합한다. 모델은 접근 동의와 Stable Audio Community·Gemma 조건이 있다. [사양](https://github.com/Stability-AI/stable-audio-3) · [모델 카드](https://huggingface.co/stabilityai/stable-audio-3-small-music) |
| MusicGen-Stem·JASCO | 베이스·드럼·나머지 중 일부를 다시 만들거나 코드·드럼 조건을 주어 반주를 생성 | 다른 파트와의 박자·화성 일치가 중요할 때 비교한다. JASCO의 공개 10초 모델은 짧은 프레이즈에 맞춘다. [MusicGen-Stem](https://arxiv.org/abs/2501.01757) · [JASCO](https://github.com/facebookresearch/audiocraft/blob/main/docs/JASCO.md) |
| MelodyFlow T24 30s·ACE-Step 1.5 | 반주 스타일 전환, 커버·부분 재생성 | 재편곡을 요청한 경우에만 쓴다. MelodyFlow는 보컬·영어 외 지시·도중 무음 한계를 공개하며 가중치는 CC BY-NC 4.0이다. ACE-Step은 원곡과 참조의 역할을 지정한다. [MelodyFlow](https://huggingface.co/facebook/melodyflow-t24-30secs) · [ACE-Step API](https://github.com/ACE-Music/ACE-Step-1.5/blob/main/docs/en/API.md) |
| Instruct-MusicGen·SteerMusic | 자연어로 소리 추가·제거·추출 또는 스타일 지시 | 입력 지시 이행과 원곡 보존을 따로 평가할 때 참고한다. 악기 추가나 코드 변경은 미리듣기에서 원곡과 함께 승인받는다. [Instruct-MusicGen](https://github.com/ldzhangyx/instruct-MusicGen) · [SteerMusic](https://arxiv.org/abs/2504.10826) |

‘장르를 바꿔 달라’는 요청이면 먼저 사용자가 가져오려는 요소를 고른다. 드럼 톤이면 효과 전환, 연주 패턴이면 부분 재생성, 코드 진행이면 MIDI·원본 프로젝트 편집으로 연결한다. 새 장르 이름만 입력한 예측은 별도 민감도 실험으로 둔다.

## 도입 전 확인할 항목

현재 PC에서 확인한 GPU는 RTX 4060 Ti 16,380 MiB이고 기본 GUI 설정은 CPU다. 이 조사에서는 외부 가중치를 설치하거나 음원을 전송하지 않았다. 공개된 코드·모델 카드의 명시 조건과 다운로드 가능 여부, 실제 설치 성공은 각각 기록한다. 특히 StemFX는 공식 코드에서 허브 로딩 경로를 확인했으며 실험 시 가중치 버전·접근·조건을 확정해야 한다. [현재 의존성](../../pyproject.toml) · [GUI 설정](../../configs/fma/gui.toml) · [StemFX 의존성](https://raw.githubusercontent.com/barry-mir/stemfx/main/pyproject.toml)

1. 로컬 시험에서 코드 커밋, 가중치 출처·해시, 라이선스, 입출력 규격과 작업자 환경을 고정한다. 외부 모델의 Python·Torch 의존성은 별도 프로세스에서 관리한다.
2. 동일한 30초 입력으로 준비 시간과 두 번째 실행 시간, RAM·VRAM 최고치, 실패율을 측정한다. 분리기는 스템 캐시를 쓸 때와 처음 만들 때를 구분한다.
3. 직접 조정한 편집보다 원곡 보존이나 청취 결과가 나빠지면 해당 자동화를 보류한다. 비교 설계와 판정 기준은 [평가 계획](evaluation-protocol.md)을 따른다.
