# US Stock Prediction Pipeline

TimesFM 2.5-200M + Gemma4 기반 미국 주식 멀티 호라이즌 예측 파이프라인.

세 가지 시간 관점(분기 / 월간 / 주간)에서 TimesFM으로 베이스라인 예측을 생성한 뒤,
4단계 심층 리서치 파이프라인이 LLM 판단을 **엄격히 제한된 범위** 내에서만 반영합니다.

---

## 스크린샷

**TSLA Mid-Term View (120 Days) — 2026-04-13**

![TSLA Mid-Term Chart](docs/tsla_mid_chart.png)

*캔들차트 + SMA20/60 + MACD + RSI(14) + TimesFM 월간 예측 밴드 (Q10/Q50/Q90)*

---

## 아키텍처

```
main.py
└── pipeline/orchestrator.py  (15 Steps)
    │
    ├── [Data]
    │   ├── Step 1  data/collector.py           OHLCV + 펀더멘털 + VIX  (yfinance)
    │   ├── Step 2  data/news_fetcher.py        뉴스 수집 (Google News RSS)
    │   │           models/gemma_client.py      동적 매크로 토픽 생성 (Gemma4)
    │   └── Step 3  data/preprocessor.py        기술 지표 계산
    │
    ├── [Prediction]
    │   ├── Step 4  models/timesfm_runner.py    TimesFM 베이스라인 예측 (GPU)
    │   └── Step 5                              GPU 메모리 해제
    │
    ├── [4-Stage Deep Research]
    │   ├── Step 7  analysis/fundamental_analyzer.py   Stage 1: 펀더멘털 분석
    │   ├── Step 8  analysis/macro_regime_analyzer.py  Stage 2: 매크로 레짐 분석
    │   ├── Step 9  analysis/event_chain_analyzer.py   Stage 3: 이벤트 체인 (슬라이딩 윈도우)
    │   └── Step 10 analysis/tail_risk_analyzer.py     Stage 4: 테일 리스크 평가
    │
    ├── [Adjustment & Judgment]
    │   ├── Step 11 analysis/forecast_adjuster.py      예측 보정 (순수 수학, ±5~15% 캡)
    │   └── Step 12 models/gemma_client.py             최종 투자 판단 (BUY/SELL/HOLD)
    │
    └── [Output]
        ├── Step 13 visualization/charts.py            Plotly 인터랙티브 차트
        ├── Step 14 pipeline/report_writer.py          TXT 요약 리포트 (Gemma4 내러티브)
        └── Step 15                                    JSON 리포트 저장
```

---

## 설치

```bash
pip install -r requirements.txt
```

**requirements.txt 주요 패키지**

| 패키지 | 용도 |
|--------|------|
| `yfinance` | 미국 주식 OHLCV, 펀더멘털, VIX 데이터 |
| `timesfm` | Google TimesFM 2.5-200M 시계열 예측 |
| `torch` | GPU 추론 |
| `plotly` | 인터랙티브 HTML 차트 |
| `requests` / `beautifulsoup4` | Google News RSS 스크래핑 |

**Ollama 설정** (Gemma4 필요)

```bash
ollama pull gemma4:e4b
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
timesfm_repo    = "google/timesfm-2.5-200m-pytorch"
ollama_base_url = "http://localhost:11434"

[timesfm]
macro_context_days  = 2520   # ~10년 (거래일 기준)
mid_context_days    = 120
micro_context_days  = 60
macro_horizon_days  = 60     # 분기 예측
mid_horizon_days    = 20     # 월간 예측
micro_horizon_days  = 5      # 주간 예측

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
    ├── TSLA_macro.html            # 분기 예측 차트 (10년 캔들 + SMA200)
    ├── TSLA_mid.html              # 월간 예측 차트 (MACD + RSI)
    ├── TSLA_micro.html            # 주간 예측 차트 (볼린저밴드)
    └── TSLA_dashboard.html        # 3-호라이즌 통합 대시보드
```

### 콘솔 출력 예시

```
============================================================
  US Stock Prediction Pipeline  (Deep Research Mode)
  Ticker : TSLA
  Date   : 2026-04-13
============================================================

[Step 7/15] Stage 1: Fundamental analysis (deep LLM)...
  Growth: DECLINING  Risk: HIGH  health_adj=-0.12 [formula]  llm_signal=-0.30  conf=1.00

[Step 8/15] Stage 2: Macro regime analysis (deep LLM)...
  Regime: TRANSITIONAL  vix_base=+0.00  fine_tune=-0.02  macro_adj=-0.02  conf=0.90

[Step 9/15] Stage 3: Event causal chain analysis (deep LLM)...
    [EventChain] Window 1/6: micro=-0.20 mid=-0.15 macro=-0.15 (conf=0.82)
    ...

[Step 11/15] Applying bounded forecast adjustment (micro ±5%, mid ±10%, macro ±15%)...
  micro: -5.0% [capped] | mid: -3.3% (consensus=0.33) | macro: -4.0%

  FINAL RESULT — Tesla, Inc. | 2026-04-13
  Recommendation : ▼ SELL  (Confidence: 85%)
```

---

## 파이프라인 상세

### 1. OHLCV + 펀더멘털 수집 (`data/collector.py`)

- `yfinance`로 3개 호라이즌 OHLCV 다운로드 (macro/mid/micro)
- 펀더멘털 수집: P/E, EPS, 매출성장률, 이익성장률, 부채비율, 베타, 애널리스트 목표가
- VIX 실시간 수집 (공포 지수)
- 일자별 파케이 캐시 (당일 재실행 시 즉시 로드)

### 2. 동적 매크로 토픽 생성 (`models/gemma_client.py`)

종목별로 Gemma4가 **가장 관련성 높은 6개 매크로 뉴스 토픽**을 자동 생성합니다.
하드코딩된 토픽 대신 종목의 섹터·업종·비즈니스 모델에 맞는 키워드를 동적으로 생성합니다.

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

### 4. TimesFM 베이스라인 예측 (`models/timesfm_runner.py`)

- Google TimesFM 2.5-200M 로컬 실행 (HuggingFace 캐시)
- 3개 호라이즌 순차 예측: Q10(비관) / Q50(중앙) / Q90(낙관)
- **Quantile Crossing 수정**: 독립 예측된 분위수가 교차하는 버그를 `sorted([q10, q50, q90])` 로 제거
- 예측 완료 후 즉시 GPU 메모리 해제

### 5. 4단계 심층 리서치 파이프라인

#### Stage 1 — 펀더멘털 분석 (`analysis/fundamental_analyzer.py`)

> **LLM이 숫자를 출력하지 않습니다.** 공식으로만 계산합니다.

```
health_adj = Σ (지표 점수 × 가중치)

  EPS 성장률    35%  — 성장률에 따라 -1.0 ~ +1.0 구간 매핑
  매출 성장률   25%  — 동일
  PE 배수 품질  25%  — Forward PE vs 섹터 기준, 낮을수록 좋음
  부채비율      15%  — 낮을수록 좋음

  결과 클리핑: [-0.30, +0.30]
```

Gemma4 3회 앙상블 → 성장 궤적 분류만 출력 (ACCELERATING / STABLE / DECELERATING / DECLINING)

#### Stage 2 — 매크로 레짐 분석 (`analysis/macro_regime_analyzer.py`)

> **VIX가 베이스를 결정합니다.** LLM은 ±0.05만 조정합니다.

```
VIX < 12  → +0.15  (RISK_ON)
VIX < 15  → +0.08
VIX < 20  →  0.00  (NORMAL)
VIX < 25  → -0.08
VIX < 30  → -0.15
VIX ≥ 30  → -0.20  (CRISIS)

Gemma4 앙상블 3회 → 5단계 분류 → 최대 ±0.05 fine-tune
```

#### Stage 3 — 이벤트 체인 분석 · 슬라이딩 윈도우 (`analysis/event_chain_analyzer.py`)

기존의 "Top-5 개별 분석" 방식 대신 **슬라이딩 윈도우**를 사용합니다.

```
최대 12개 기사 수집 (종목 뉴스 우선, 매크로 뉴스 보완)
    ↓
윈도우 크기=3, 스트라이드=2 → 약 5~6개 윈도우
    ↓
각 윈도우: LLM 1회 호출 → 5단계 분류만 출력 (숫자 직접 출력 금지)
  MICRO_SIGNAL / MID_SIGNAL / MACRO_SIGNAL:
    STRONG_BEARISH(-0.30) | BEARISH(-0.15) | NEUTRAL(0.00)
    BULLISH(+0.15) | STRONG_BULLISH(+0.30)
    ↓
윈도우별 클리핑: micro ±0.20, mid ±0.30, macro ±0.40
    ↓
포지션 가중 집계: 앞쪽 윈도우(관련성 높은 기사)에 높은 가중치
    ↓
상위 2개 윈도우 → 인과 체인 리포트 포함
```

**장점:**
- 단일 뉴스가 전체 예측을 좌우하는 현상 방지
- 동일 기사를 여러 문맥에서 중복 분석 → 안정적 신호
- 앞쪽(종목 직결) 기사에 자동으로 더 높은 가중치

#### Stage 4 — 테일 리스크 평가 (`analysis/tail_risk_analyzer.py`)

Stage 1-3 결과 + VIX + 기술 지표를 종합하여 극단적 가격 변동 확률을 평가합니다.
- 테일 리스크 점수 (0.0~1.0): Q10 밴드를 비대칭으로 확장 (하방 > 상방)
- 시나리오: 최악 케이스 / 최선 케이스 내러티브

### 6. 예측 보정 (`analysis/forecast_adjuster.py`)

**LLM 영향을 수학적으로 제한합니다.**

```
Stage 가중합:
  raw_adj = Fundamental(15%) + Macro(25%) + EventChain(35%) + TailRisk(25%)

합의도 감쇠 (Disagreement Dampening):
  각 Stage 신호 방향이 엇갈릴수록 전체 조정폭이 자동으로 줄어듦
  consensus_ratio = |Σ sign(stage_i)| / N   (0=완전 상충, 1=완전 일치)
  conf_adj = raw_adj × avg_confidence × consensus_ratio

호라이즌별 차등 캡:
  micro(1주)  → 최대 ±5%
  mid(1달)    → 최대 ±10%
  macro(분기) → 최대 ±15%

비대칭 밴드:
  Q10_new = Q10 × (1 + final_adj − tail_score × 0.10)  ← 하방 더 확장
  Q50_new = Q50 × (1 + final_adj)
  Q90_new = Q90 × (1 + final_adj + tail_score × 0.05)
```

---

## LLM 비결정성 억제 설계

| 문제 | 해결책 |
|------|--------|
| LLM이 자유롭게 숫자 출력 → 실행마다 결과가 크게 달라짐 | **5단계 분류만 허용** (STRONG_BEARISH~STRONG_BULLISH), 숫자 매핑은 코드 고정 |
| 펀더멘털 신호가 LLM 기분에 따라 결정 | **공식 기반 계산** (EPS/매출/PE/부채비율 가중합) |
| 매크로 레짐 신호가 불안정 | **VIX 룩업 테이블** 기반 + LLM은 ±0.05 fine-tune만 |
| 단일 뉴스가 결과를 좌우 | **슬라이딩 윈도우** + 윈도우별 임팩트 클리핑 |
| 단기 예측이 과도하게 흔들림 | **호라이즌별 차등 캡** (micro ±5% / mid ±10% / macro ±15%) |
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

(`reports/`는 생성 결과만 저장하며 소스 코드를 포함하지 않습니다)

---

## 요구 사항

- Python 3.11+
- CUDA GPU (TimesFM 추론 필요, ~4GB VRAM)
- Ollama + gemma4:e4b 모델
