# US Stock Prediction Pipeline

Chronos-T5-Large + Gemma4 기반 미국 주식 멀티 호라이즌 예측 파이프라인.

두 가지 시간 관점(월간 / 주간)에서 Chronos로 확률적 베이스라인 예측을 생성한 뒤,
4단계 심층 리서치 파이프라인이 LLM 판단을 **엄격히 제한된 범위** 내에서만 반영합니다.

---

## 스크린샷

**TSLA Mid-Term View (120 Days) — 2026-04-13**

![TSLA Mid-Term Chart](docs/tsla_mid_chart.png)

*캔들차트 + SMA20/60 + MACD + RSI(14) + Chronos 월간 예측 밴드 (Q10/Q50/Q90)*

---

## 아키텍처

```
main.py
└── pipeline/orchestrator.py  (14 Steps)
    │
    ├── [Data]
    │   ├── Step 1  data/collector.py           OHLCV (mid+micro) + 펀더멘털 + VIX  (yfinance)
    │   ├── Step 2  data/news_fetcher.py        뉴스 수집 (Google News RSS)
    │   │           models/gemma_client.py      동적 매크로 토픽 생성 (Gemma4)
    │   └── Step 3  data/preprocessor.py        기술 지표 계산
    │
    ├── [Prediction]
    │   └── Step 4  models/chronos_runner.py    Chronos 베이스라인 예측 (mid + micro)
    │
    ├── [4-Stage Deep Research]
    │   ├── Step 6  analysis/fundamental_analyzer.py   Stage 1: 펀더멘털 분석
    │   ├── Step 7  analysis/macro_regime_analyzer.py  Stage 2: 매크로 레짐 분석
    │   ├── Step 8  analysis/event_chain_analyzer.py   Stage 3: 이벤트 체인 (슬라이딩 윈도우)
    │   └── Step 9  analysis/tail_risk_analyzer.py     Stage 4: 테일 리스크 평가
    │
    ├── [Adjustment & Judgment]
    │   ├── Step 10 analysis/forecast_adjuster.py      예측 보정 (순수 수학, ±5~10% 캡)
    │   └── Step 11 models/gemma_client.py             최종 투자 판단 (BUY/SELL/HOLD)
    │
    └── [Output]
        ├── Step 12 visualization/charts.py            Plotly 인터랙티브 차트
        ├── Step 13 pipeline/report_writer.py          TXT 요약 리포트 (Gemma4 내러티브)
        └── Step 14                                    JSON 리포트 저장
```

---

## 설치

```bash
pip install -r requirements.txt
pip install chronos-forecasting
```

**주요 패키지**

| 패키지 | 용도 |
|--------|------|
| `yfinance` | 미국 주식 OHLCV, 펀더멘털, VIX 데이터 |
| `chronos-forecasting` | Amazon Chronos-T5-Large 확률적 시계열 예측 |
| `torch` | GPU 추론 |
| `plotly` | 인터랙티브 HTML 차트 |
| `requests` / `beautifulsoup4` | Google News RSS 스크래핑 |

**Ollama 설정** (Gemma4 필요)

```bash
ollama pull gemma4:e4b
```

**Chronos 모델 다운로드**

```bash
HF_XET_HIGH_PERFORMANCE=1 hf download amazon/chronos-t5-large
```

---

## 사용법

```bash
python main.py --ticker TSLA
python main.py --ticker AAPL --config config.toml
python main.py --ticker NVDA --output-dir ./reports/nvidia
```

| 옵션 | 기본값 | 설명 |
|------|--------|------|
| `--ticker` | (필수) | 미국 주식 티커 (e.g. AAPL, TSLA, NVDA) |
| `--config` | `config.toml` | 설정 파일 경로 |
| `--output-dir` | `reports/` | 리포트 저장 경로 |

---

## 설정 (config.toml)

```toml
[model]
chronos_repo    = "amazon/chronos-t5-large"
ollama_base_url = "http://localhost:11434"

[chronos]
mid_context_days    = 120    # 월간 예측 컨텍스트 (거래일)
micro_context_days  = 60     # 주간 예측 컨텍스트 (거래일)
mid_horizon_days    = 20     # 월간 예측 길이
micro_horizon_days  = 5      # 주간 예측 길이
num_samples         = 200    # 확률적 샘플 수 (많을수록 분위수 안정)

[data]
market    = "US"
cache_dir = ".cache/data"

[scraping]
request_delay_sec = 1.0
max_news_items    = 20
request_timeout   = 10

[output]
json_dir   = "reports/json"
txt_dir    = "reports/txt"
charts_dir = "reports/charts"
```

---

## 출력 파일

```
reports/              ← 전체 삭제 가능 (소스 코드 없음, 생성 결과만 저장)
├── json/
│   └── TSLA_2026-04-13.json      # 전체 분석 결과
├── txt/
│   └── TSLA_2026-04-13.txt       # Gemma4 내러티브 요약 리포트
└── charts/
    ├── TSLA_mid.html              # 월간 예측 차트 (MACD + RSI)
    ├── TSLA_micro.html            # 주간 예측 차트 (볼린저밴드)
    └── TSLA_dashboard.html        # 2-호라이즌 통합 대시보드
```

### 콘솔 출력 예시

```
============================================================
  US Stock Prediction Pipeline  (Deep Research Mode)
  Ticker : TSLA
  Date   : 2026-04-13
============================================================

[Chronos] Loading Chronos-T5-Large on cuda...
[Chronos] horizon=mid   context=120  forecast=20  samples=200
[Chronos] horizon=micro context=60   forecast=5   samples=200

[Step 6/14] Stage 1: Fundamental analysis (deep LLM)...
  Growth: DECLINING  Risk: HIGH  health_adj=-0.12 [formula]  conf=1.00

[Step 7/14] Stage 2: Macro regime analysis (deep LLM)...
  Regime: TRANSITIONAL  vix_base=+0.00  fine_tune=-0.02  macro_adj=-0.02  conf=0.90

[Step 10/14] Applying bounded forecast adjustment (micro ±5%, mid ±10%)...
  micro: -5.0% [capped] | mid: -3.3% (consensus=0.33)

  FINAL RESULT — Tesla, Inc. | 2026-04-13
  Recommendation : ▼ SELL  (Confidence: 85%)
```

---

## 파이프라인 상세

### 1. OHLCV + 펀더멘털 수집 (`data/collector.py`)

- `yfinance`로 2개 호라이즌 OHLCV 다운로드 (mid 120일 / micro 60일)
- 펀더멘털 수집: P/E, EPS, 매출성장률, 이익성장률, 부채비율, 베타, 애널리스트 목표가
- VIX 실시간 수집 (공포 지수)
- 일자별 파케이 캐시 (당일 재실행 시 즉시 로드)

### 2. 동적 매크로 토픽 생성 (`models/gemma_client.py`)

종목별로 Gemma4가 **가장 관련성 높은 6개 매크로 뉴스 토픽**을 자동 생성합니다.

```
예) TSLA:
  [auto_loan_rates]       → "auto loan rates trends, consumer credit report"
  [ev_subsidy_policy]     → "Inflation Reduction Act EV, electric vehicle tax credits"
  [china_ev_competition]  → "China EV market share, Tesla China sales, BYD"
  [battery_supply_chain]  → "lithium price forecast, battery metal supply chain"
  ...
```

### 3. 기술 지표 (`data/preprocessor.py`)

RSI(14), MACD(12,26,9), 볼린저밴드(20,2), ATR(14), SMA(20/60/200), OBV

### 4. Chronos 베이스라인 예측 (`models/chronos_runner.py`)

기존 TimesFM 대비 Chronos-T5-Large를 채택한 이유:

| | TimesFM 2.5-200M | Chronos-T5-Large |
|--|--|--|
| 파라미터 | 200M | 710M |
| 예측 방식 | Fixed quantile head (Q10/Q50/Q90 직접 출력) | **확률적 샘플링** (N개 샘플 → 분위수 추정) |
| 분포 표현 | 훈련 방향으로 보수적 → 평균 수렴 현상 | 사후 분포에서 실제 샘플 → 자연스러운 spread |
| Context 한계 | 2520일 지원 | 512일 (T5 인코더 한계) |

- `num_samples=200` 샘플에서 Q10/Q50/Q90 추정 → 실제 변동성 반영
- 예측 완료 후 즉시 메모리 해제

> **거시 호라이즌(분기) 제거 이유**: 장기 예측일수록 불확실성이 커지며, 단기 컨텍스트(120일 이내)에서 신뢰할 수 있는 예측 범위에 집중합니다.

### 5. 4단계 심층 리서치 파이프라인

#### Stage 1 — 펀더멘털 분석 (`analysis/fundamental_analyzer.py`)

> **LLM이 숫자를 출력하지 않습니다.** 공식으로만 계산합니다.

```
health_adj = Σ (지표 점수 × 가중치)

  EPS 성장률    35%  — 성장률에 따라 -1.0 ~ +1.0 구간 매핑
  매출 성장률   25%
  PE 배수 품질  25%  — Forward PE vs 섹터 기준
  부채비율      15%

  결과 클리핑: [-0.30, +0.30]
```

Gemma4 3회 앙상블 → 성장 궤적 분류만 출력 (ACCELERATING / STABLE / DECELERATING / DECLINING)

#### Stage 2 — 매크로 레짐 분석 (`analysis/macro_regime_analyzer.py`)

> **VIX가 베이스를 결정합니다.** LLM은 ±0.05만 조정합니다.

```
VIX < 12  → +0.15  (RISK_ON)
VIX < 20  →  0.00  (NORMAL)
VIX ≥ 30  → -0.20  (CRISIS)

Gemma4 앙상블 3회 → 5단계 분류 → 최대 ±0.05 fine-tune
```

#### Stage 3 — 이벤트 체인 분석 · 슬라이딩 윈도우 (`analysis/event_chain_analyzer.py`)

```
최대 12개 기사 수집 (종목 뉴스 우선, 매크로 뉴스 보완)
    ↓
윈도우 크기=3, 스트라이드=2 → 약 5~6개 윈도우
    ↓
각 윈도우: LLM 1회 호출 → 5단계 분류만 출력
  STRONG_BEARISH(-0.30) | BEARISH(-0.15) | NEUTRAL(0.00)
  BULLISH(+0.15) | STRONG_BULLISH(+0.30)
    ↓
윈도우별 클리핑: micro ±0.20, mid ±0.30
    ↓
포지션 가중 집계 → 상위 2개 윈도우가 리포트 인과 체인 포함
```

#### Stage 4 — 테일 리스크 평가 (`analysis/tail_risk_analyzer.py`)

Stage 1-3 결과 + VIX + 기술 지표를 종합하여 극단적 가격 변동 확률을 평가합니다.
- 테일 리스크 점수 (0.0~1.0): Q10 밴드를 비대칭으로 확장 (하방 > 상방)

### 6. 예측 보정 (`analysis/forecast_adjuster.py`)

**LLM 영향을 수학적으로 제한합니다.**

```
Stage 가중합:
  raw_adj = Fundamental(15%) + Macro(25%) + EventChain(35%) + TailRisk(25%)

합의도 감쇠 (Disagreement Dampening):
  consensus_ratio = |Σ sign(stage_i)| / N
  conf_adj = raw_adj × avg_confidence × consensus_ratio

호라이즌별 차등 캡:
  micro(1주)  → 최대 ±5%
  mid(1달)    → 최대 ±10%

비대칭 밴드:
  Q10_new = Q10 × (1 + final_adj − tail_score × 0.10)
  Q50_new = Q50 × (1 + final_adj)
  Q90_new = Q90 × (1 + final_adj + tail_score × 0.05)
```

---

## LLM 비결정성 억제 설계

| 문제 | 해결책 |
|------|--------|
| LLM이 자유롭게 숫자 출력 → 실행마다 결과 편차 | **5단계 분류만 허용**, 숫자 매핑은 코드 고정 |
| 펀더멘털 신호가 LLM 기분에 따라 결정 | **공식 기반 계산** (EPS/매출/PE/부채비율 가중합) |
| 매크로 레짐 신호가 불안정 | **VIX 룩업 테이블** 기반 + LLM은 ±0.05 fine-tune만 |
| 단일 뉴스가 결과를 좌우 | **슬라이딩 윈도우** + 윈도우별 임팩트 클리핑 |
| 단기 예측이 과도하게 흔들림 | **호라이즌별 차등 캡** (micro ±5% / mid ±10%) |
| 신호 방향이 엇갈려도 단순 합산 | **Disagreement Dampening** — 불일치 시 조정폭 자동 감쇠 |
| LLM 단일 호출 편차 | **앙상블 3회 호출** → 다수결 / 평균으로 안정화 |

---

## 캐시 초기화

```bash
rm -rf .cache/data/*
```

## 리포트 초기화

```bash
rm -rf reports/
```

---

## 요구 사항

- Python 3.11+
- CUDA GPU (Chronos-T5-Large 추론, ~3GB VRAM) 또는 CPU
- Ollama + gemma4:e4b 모델
