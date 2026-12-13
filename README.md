# 전류 파형으로 모터 고장 진단하기 — 처음 보는 모터에서도 통하는가?

EE370 소프트웨어랩 Term Project · 2024105680 변도현
GitHub: https://github.com/se2033-source/softwarelab_Termproject

> 본 프로젝트는 한국지능정보사회진흥원(NIA)의 AI 허브 사업결과인 「기계시설물 고장 예지 센서」 데이터를 활용하였습니다.

## 1. 주제와 연계 강의

모터 3상 전류(2kHz × 1초)로 5개 상태(정상, 베어링 불량, 회전체 불평형, 축정렬 불량, 벨트 느슨함)를 진단하는 진단기 3개를 만들고, 학습 때 보지 못한 모터에서도 통하는지 검증했습니다.

| 진단기 | 방법 | 연계 강의 |
|---|---|---|
| A | 3상 전류를 사인 성분 12개(기본파·고조파·회전 주파수·고장 측파대)로 LSM 적합 → 진폭 특징 42개 → MLP | 4강 LSM, 7강 ML |
| B | AI 허브 제공 특징 45개 + XGBoost (베이스라인) | — |
| C | FFT 스펙트럼을 25Hz 대역 토큰 40개로 나눠 Transformer 인코더로 분류 | 11강 Transformer |

보조: 1강 사인파 합성(LSM 검증 신호, `data/sample` 합성 샘플), 5강 랜덤(균형 샘플링, 교차검증)

## 2. 개발 환경

- Windows 11, Python 3.12, CPU만 사용
- NumPy 2.1, pandas, scikit-learn 1.9, XGBoost 3.4, PyTorch(CPU), Matplotlib 3.11, SciPy

```bash
pip install numpy pandas scikit-learn xgboost matplotlib scipy torch
```

## 3. 실행 방법

모든 명령은 저장소 최상위 폴더에서 실행합니다. (Git Bash에서 한글 출력이 깨지면 `export PYTHONUTF8=1`)

### 3-1. 제출물만으로 실행 (원본 데이터 불필요)

```bash
# 시연: CSV 하나 → LSM 복원 파형, 스펙트럼, 정상 기준 대비 이상 판정
python src/demo.py data/sample/3.7kW/SYN-02/회전체불평형/SYN-02_회전체불평형_000.csv
python src/demo.py data/sample/3.7kW/SYN-02/정상/SYN-02_정상_023.csv

# LSM 추정 정확도 자체검증 (진폭을 아는 합성 신호 200개)
python src/lsm_features.py --selftest

# 진단기 A vs B 비교 (data/ 의 특징 파일 사용, 약 5분)
python src/train_compare.py
```

- `data/sample`은 `src/make_sample.py`로 만든 **합성 데이터**입니다(실측 아님).
- `demo.py`는 같은 모터의 `정상/` 폴더에서 고르게 뽑은 파일 20개로 기준을 만들고, 기준 대비 가장 크게 변한 특징의 크기(max|z|)를 이상점수로 씁니다. 그림을 창 대신 파일로 저장하려면 `--save results/파일명.png`를 붙입니다.

### 3-2. 원본 데이터로 전체 재현

원본은 50MB를 넘고 AI 허브 이용약관상 재배포가 금지되어 저장소에 포함하지 않았습니다.

1. AI 허브 「기계시설물 고장 예지 센서」(https://aihub.or.kr/aihubdata/data/view.do?pageIndex=1&currMenu=115&topMenu=100&srchOptnCnd=OPTNCND001&searchKeyword=%EA%B8%B0%EA%B3%84%EC%8B%9C%EC%84%A4%EB%AC%BC&srchDetailCnd=DETAILCND001&srchOrder=ORDER001&srchPagePer=20&aihubDataSe=data&dataSetSn=238) 에서 **01.데이터 > 2.Validation > current.zip (2.59GB)** 를 받아 저장소 최상위에 풉니다.
2. 실행합니다.

```bash
R="125.기계시설물_고장_예지_센서/01.데이터/2._Validation/current"
python src/prepare_data.py "$R"                          # 상태별 1,000개 균형 샘플링 → data/dataset_5k.npz
python src/lsm_features.py data/dataset_5k.npz           # → data/features_lsm.npz
python src/train_compare.py                              # 진단기 A·B → results/compare_scores.csv
python src/train_transformer.py --input spectrum         # 진단기 C (약 30분)
python src/train_transformer.py --input spectrum --motornorm
python src/demo.py "$R/11kW/L-CAHU-01R/축정렬불량/STFCB-20201012-0105-0133_20201103_130607_002.csv"
```

`data/features_base.npz`를 다시 만들 때만 AI 허브 제공 코드 `03.AI모델/current/Current_Feature_Extractor.py`를 `src/`에 복사해야 합니다.

## 4. 결과 요약

macro-F1, 모터 40대·4,981개, 5-fold 평균. "처음 보는 모터" = 모터 단위로 나눠 평가 모터를 학습에서 제외.

| 과제 | A: LSM | B: 베이스라인 | C: Transformer |
|---|---|---|---|
| 5종 · 무작위 분할 | 0.90 | 0.98 | 0.84 |
| 5종 · 처음 보는 모터 | 0.21 | 0.12 | 0.24 |
| 5종 · 처음 보는 모터 + 정상 기준 정규화 | 0.28 | 0.35 | 0.20 |
| 정상/고장 · 정상 기준 정규화 | 0.51 | 0.79 | 0.55 |
| 정상/고장 · 학습 없는 이상점수 (AUROC) | 0.83 | 0.87 | — |

찍기 기준: 5종 0.20, AUROC 0.5

1. **무작위 분할의 고성능은 데이터 누수였다.** 같은 모터가 학습·평가에 섞여 모델이 고장이 아니라 모터를 외웠고, 처음 보는 모터에서는 세 방식 모두 찍기 수준으로 떨어졌다.
2. **모터별 정상 기준 대비 변화를 보면 학습 없이도 정상/고장을 AUROC 0.83~0.87로 구분**한다. 이 효과는 특징 기반(A·B)에서만 나타났다.
3. **학습 모터가 약 30대뿐이라 Transformer는 과적합**했다(학습 손실 0.1, 테스트 정확도 20~25% 정체). 데이터가 적을 때는 물리 기반 특징이 유리하다.

- LSM 자체검증: 합성 신호 기본파 진폭 오차 평균 0.09%, 기본파 주파수 오차 0.013Hz
- 실데이터 시연(11kW L-CAHU-01R): 축정렬 불량은 이상점수 약 21로 감지(임계값 9.7), 정상은 1.5\~1.9로 통과, 회전체 불평형은 3.8\~4.5로 놓침 → 오경보를 줄이면 약한 고장을 놓치는 트레이드오프
- 주요 그림: `results/transformer_curve_spectrum_raw_5class_random.png` vs `..._motor.png`, `results/confusion_*_motor.png`, `results/demo_real_*.png`

## 5. AI 활용 내역

| 도구 | 용도 | 검증 방법 |
|---|---|---|
| Claude (Anthropic) | 주제 논의, 데이터 구조 분석, 코드 초안 작성, 오류 수정, 실험 설계, Git 작업, README·발표자료 초안 | 모든 코드를 로컬에서 직접 실행해 결과 확인, LSM은 진폭을 아는 합성 신호로 오차 측정, 베이스라인과 같은 데이터·분할로 비교, 결과 csv·그림 직접 확인 |

실행 결과를 검토하며 바로잡은 것: 인버터 모터의 LSM 적합 실패(507개) → 기본파 탐색 범위 확장 / 정상 기준 샘플이 평가에 섞인 누수 → 기준 샘플을 평가에서 제외 / 시연 기준이 특정 측정 시기에 치우쳐 생긴 오경보 → 정상 폴더 전체에서 고르게 선택

## 6. 참고 출처

1. 한국지능정보사회진흥원, AI 허브 「기계시설물 고장 예지 센서」(2021) 데이터셋 및 테크니컬 리포트, 「인공지능 데이터 구축·활용 가이드라인」 v2.4 — https://aihub.or.kr/aihubdata/data/view.do?pageIndex=1&currMenu=115&topMenu=100&srchOptnCnd=OPTNCND001&searchKeyword=%EA%B8%B0%EA%B3%84%EC%8B%9C%EC%84%A4%EB%AC%BC&srchDetailCnd=DETAILCND001&srchOrder=ORDER001&srchPagePer=20&aihubDataSe=data&dataSetSn=238
2. AI 허브 제공 베이스라인 코드 (`Current_Feature_Extractor.py`)
3. EE370 강의자료 1·4·5·7·11강
4. AI허브 기계시설물 고장 예지 센서 전류 데이터의 CNN 백본 비교 연구 — https://koreascience.kr/article/CFKO202321357607890.pdf
