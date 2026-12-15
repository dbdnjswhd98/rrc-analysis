# RRC State Prediction

사설 LTE 테스트베드(`USRP B210`, `srsRAN`, 프로그래머블 SIM)에서 수집한 단말 패킷(PCAP)과 기지국 시그널링(S1AP) 로그를 1초 단위로 정합해 모바일 단말의 **RRC 상태**(Idle / Connected)를 예측하고 모델을 비교한 경희대학교 컴퓨터공학과 졸업 프로젝트 저장소입니다.

## 프로젝트 구조

```text
rrc-analysis/
├── src/
│   ├── 1_preprocess_all.py           # S1AP·UE PCAP 로그 → 1초 단위 시계열 병합
│   ├── 2_build_datasets.py           # RRC+Traffic 시퀀스 데이터셋 생성 및 Markov 기준선
│   ├── 2_build_datasets_traffic.py   # Traffic-only 시퀀스 데이터셋 생성
│   ├── 3_lstm.py                     # LSTM 학습 (RRC+Traffic)
│   ├── 3_lstm_traffic.py             # LSTM 학습 (Traffic-only)
│   ├── 3_cnn1d.py                    # 1D-CNN 학습 (RRC+Traffic)
│   ├── 3_cnn1d_traffic.py            # 1D-CNN 학습 (Traffic-only)
│   ├── 3_rf.py                       # Random Forest 학습 (RRC+Traffic)
│   ├── 3_rf_traffic.py               # Random Forest 학습 (Traffic-only)
│   └── 4_eval_all_models.py          # 전체 모델·전환 구간 비교 평가
├── notebooks/
│   └── 4_eval_all_models.ipynb       # 평가 시각화 노트북
├── artifacts/
│   └── results/                      # 커밋된 평가 요약 CSV (`models_comparison_summary.csv` 등)
├── 졸업논문.pdf
└── README.md
```

## 실행 방법

```bash
git clone https://github.com/dbdnjswhd98/rrc-analysis.git
cd rrc-analysis

python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate
pip install pandas numpy scikit-learn tensorflow matplotlib joblib
```

1. **1초 단위 전처리**
   ```bash
   python src/1_preprocess_all.py
   ```
2. **시퀀스 데이터셋 생성**
   ```bash
   python src/2_build_datasets.py
   python src/2_build_datasets_traffic.py
   ```
3. **모델 학습**
   ```bash
   python src/3_lstm.py
   python src/3_lstm_traffic.py
   python src/3_cnn1d.py
   python src/3_cnn1d_traffic.py
   python src/3_rf.py
   python src/3_rf_traffic.py
   ```
4. **전체 모델 및 상태 전환 구간 평가**
   ```bash
   python src/4_eval_all_models.py
   ```

## 실험 설정 참고 및 회고 (Known Limitations)

저장소 스크립트와 제출 논문(`졸업논문.pdf`) 간 설정 차이 및 사후 코드 점검에서 확인된 한계를 투명하게 기록해 둡니다.

1. **윈도우·스텝 설정 차이**
   - 제출 논문 본실험 및 `src/2_build_datasets_traffic.py`: `WINDOW_SIZE = 60` (60초), `STEP = 1` (1초 간격)
   - `src/2_build_datasets.py` (RRC+Traffic 스크립트): 업로드 시점에 `WINDOW_SIZE = 300` (5분), `STEP = 5` (5초 간격) 실험 설정으로 저장됨 (`src/4_eval_all_models.py`의 Random Forest 평가는 앞 60스텝 슬라이싱 `Xv_r[:, :60, :]` 기준).
2. **시계열 분할·스케일링에 따른 데이터 누수(Data Leakage) 한계**
   - 업로드된 `src/2_build_datasets.py`와 `src/2_build_datasets_traffic.py`에서는 전체 세션 DataFrame(`full_df`)에 먼저 `MinMaxScaler().fit_transform()`을 적용한 뒤, 연속 구간이 겹치는 슬라이딩 윈도우를 `train_test_split(..., test_size=0.2, random_state=42, stratify=y_seq)`로 무작위 분할했습니다.
   - 이 경우 인접 윈도우가 Train/Val에 동시에 섞여 높은 정확도(`models_comparison_summary.csv` 등)가 과대평가될 수 있으며, Markov Chain 기준선 역시 전체 데이터 기준으로 적합·평가되었습니다.
   - 후속 개선 및 실무 적용 시에는 **세션 단위 또는 시간 순서 기준으로 Train/Val을 먼저 분리한 뒤 Train-only 스케일러 fit 및 상태 전환 시점 분리 평가**를 적용해야 합니다.

## 저자

- 유원종 (경희대학교 컴퓨터공학과 졸업 프로젝트)
