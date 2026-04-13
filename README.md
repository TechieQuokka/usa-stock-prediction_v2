# US Stock Prediction Pipeline

TimesFM + Gemma4 기반 미국 주식 멀티 호라이즌 분석 파이프라인.

세 가지 시간 관점(매크로 10년 / 미드 120일 / 마이크로 60일)에서 주가 예측과 뉴스 감성 분석을 결합하여 투자 판단을 제공합니다.

---

## 아키텍처

```
main.py
└── pipeline/orchestrator.py
    ├── Step 1  data/collector.py          OHLCV 수집 (yfinance)
    ├── Step 2  data/news_fetcher.py       뉴스 수집 (Google News RSS)
    ├── Step 3  data/preprocessor.py       기술 지표 계산
    ├── Step 4  models/timesfm_runner.py   TimesFM 예측 (GPU)
    ├── Step 5                             GPU 메모리 해제
    ├── Step 6  analysis/*_analyzer.py     컨텍스트 블록 생성
    ├── Step 7  analysis/news_analyzer.py  Gemma4 뉴스 감성 분석
    ├── Step 8  models/gemma_client.py     Gemma4 최종 투자 판단
    ├── Step 9  visualization/charts.py   Plotly 차트 생성
    └── Step 10                            JSON 리포트 저장
```

---

## 설치

```bash
pip install -r requirements.txt
```

**requirements.txt 주요 패키지**
- `yfinance` — 미국 주식 OHLCV 데이터
- `timesfm` — Google TimesFM 2.5-200M 시계열 예측
- `torch` — GPU 추론
- `plotly` — 인터랙티브 차트
- `requests` / `beautifulsoup4` — Google News RSS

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
| `--ticker` | (필수) | 미국 주식 티커 심볼 (e.g. AAPL, TSLA, NVDA) |
| `--config` | `config.toml` | 설정 파일 경로 |
| `--output-dir` | `reports/` | 리포트 저장 경로 |

---

## 주요 티커 예시

| 회사 | 티커 |
|------|------|
| 테슬라 | `TSLA` |
| 애플 | `AAPL` |
| 엔비디아 | `NVDA` |
| 마이크로소프트 | `MSFT` |
| 구글 | `GOOGL` |
| 아마존 | `AMZN` |
| 메타 | `META` |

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
```

---

## 스크린샷

**TSLA Mid-Term View (120 Days) — 2026-04-13**

![TSLA Mid-Term Chart](docs/tsla_mid_chart.png)

*캔들차트 + SMA20/60 + MACD + RSI(14) + TimesFM 월간 예측 밴드*

---

## 출력

### 리포트 파일
```
reports/
├── TSLA_2026-04-13.json          # 전체 분석 결과 (JSON)
└── charts/
    ├── TSLA_macro.html           # 10년 캔들 + SMA200 + 분기 예측
    ├── TSLA_mid.html             # 120일 캔들 + MACD + RSI + 월간 예측
    ├── TSLA_micro.html           # 60일 캔들 + 볼린저밴드 + 주간 예측
    └── TSLA_dashboard.html       # 3-호라이즌 통합 대시보드
```

### 콘솔 출력 예시
```
  FINAL RESULT — Tesla, Inc. | 2026-04-13
  TimesFM + Gemma4 Recommendation : ■ HOLD
  Confidence                       : 70%
  News Sentiment                   : NEUTRAL  [~] NEUTRAL
  Dashboard → reports/charts/TSLA_dashboard.html
```

---

## 분석 파이프라인 상세

### 1. OHLCV 수집 (`data/collector.py`)
- `yfinance`로 세 가지 호라이즌 데이터 다운로드
- 일자별 캐시 저장 (`.cache/data/TSLA_macro_20260413.parquet`)
- 당일 재실행 시 캐시에서 즉시 로드

### 2. 뉴스 수집 (`data/news_fetcher.py`)
- **종목 뉴스**: Google News RSS로 종목별 최신 헤드라인 수집
- **매크로 뉴스**: 6개 US 시장 토픽 모니터링
  - Oil Price / Interest Rate (Fed) / Geopolitics / US Economy / Semiconductors / USD

### 3. 기술 지표 (`data/preprocessor.py`)
RSI(14), MACD(12,26,9), 볼린저밴드(20,2), ATR(14), SMA(20/60/200), EMA(12/26), OBV

### 4. TimesFM 예측 (`models/timesfm_runner.py`)
- Google TimesFM 2.5-200M 모델로 세 호라이즌 순차 예측
- Q10(비관) / Q50(중앙) / Q90(낙관) 분위수 출력
- 예측 완료 후 즉시 GPU 메모리 해제

### 5. Gemma4 분석 (`models/gemma_client.py`)
- Ollama로 로컬 실행 (gemma4:e4b 고정)
- **Stage 1**: 종목 뉴스 감성 분류 (POSITIVE / NEUTRAL / NEGATIVE)
- **Stage 2**: 매크로 뉴스의 간접 영향 평가
- **Stage 3**: TimesFM + 기술 지표 + 뉴스 통합 최종 판단 (BUY / SELL / HOLD)

---

## 캐시 초기화

```bash
rm -rf .cache/data/*
```

---

## 요구 사항

- Python 3.11+
- CUDA GPU (TimesFM 추론 필요, ~4GB VRAM)
- Ollama + gemma4:e4b 모델
