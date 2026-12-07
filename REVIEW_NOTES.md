
## 6. `REVIEW_NOTES.md` — обновлённый журнал

```markdown
# Журнал аудита и изменений

Этот файл — история аудита исходного проекта. Реализованный код находится
в модулях репозитория; здесь — что было исправлено и что осталось.

---

## Исходное состояние (до аудита)

Проект страдал от:
- жёсткой зависимости от `ruptures-rs` (нет wheels для свежих Python);
- невоспроизводимых результатов (`np.random.seed` глобальный, без фиксации версий);
- offline-пайплайна, маскирующегося под online (`center=True`, глобальные статистики);
- неатомарной записи источников (сбой загрузки перезаписывал старые данные);
- смешения processed / detections / plots в одну папку.

---

## Этап 1 — Стабилизация (фундамент)

### Зависимости
- `ruptures-rs` убран из обязательных. По умолчанию используется собственный
  DP fallback (`_fallback_detection` в `core.py`) с корректным objective для
  моделей `l2` и `normal`.
- `statsmodels`, `numpy`, `pandas` зафиксированы на конкретных версиях.
- `yfinance`, `holidays` — опциональны. Тесты работают без них.
- `rustures` / `ruptures_rs` — опциональные ускорители через `--backend`.

### Валидация и воспроизводимость
- `_read_indexed_csv` проверяет `(series_id, timestamp)`, а не только timestamp
  (для CBR и yfinance с общими датами).
- `baseline.py` фиксирует версии, seed-ы, SHA-256 исходников и результаты
  4 синтетических сценариев. `baselines/baseline_fallback_v1.json` — эталон.
- `test_baseline_regression.py` — регрессионный тест против эталона.
- `np.random.seed()` заменён на локальный `np.random.default_rng(seed)`.

### Online vs offline
- `OnlineDetector` — причинный детектор (`mark_outliers(..., causal=True)`).
- `StreamSimulator` явно подписан как симулятор, не детектор.
- README подчёркивает: offline STL и центрированные окна — не causal features.

---

## Этап 2 — Упрощение и калибровка

### Упрощение pipeline
- `cluster_outliers` сделан опциональным (`cfg["cluster_outliers"]`, default `False`).
  `is_outlier` больше не перезаписывается — это отдельный флаг,
  `is_isolated_outlier` и `cp_candidate` — отдельные колонки.
- `detect_for_series` упрощён: убран проход `trend` для общих рядов (дублировал
  mean после STL). Оставлены только `mean` и `variance`.
- Календарные события генерируются только при `config.GENERATE_CALENDAR_EVENTS=True`.

### Калибровка
- `calibrate.py` перебирает сетки штрафов для mean и variance проходов.
- Стабильные диапазоны: mean `6–50`, variance `10–100`.
- Дефолты `CP_PENALTY_MEAN=10`, `CP_PENALTY_VAR=30` — в стабильной зоне.
- `SERIES_CONFIG` поддерживает per-series `cp_penalty_mean` / `cp_penalty_var`.

---

## Этап 3 — NN pipeline

### `build_nn_dataset.py`
- Формулировка: **регрессия времени до следующей CP** (τ ∈ 1..180 дней или censored).
- Горизонт H=180 дней, bin size=5 дней → 37 классов (36 non-censored + censored).
- Окно W=200 точек (~1 год ежедневных данных).
- Признаки causal: rolling по прошлому, дни с последней CP, календарь.
- Хранение: `.npy` с memmap, не `.npz` — критично для обучения на 8 GB RAM.
- Сплit по series, а не по времени — честная проверка обобщения.
- Опционально `--include-synthetic-batch`: использует GT синтетики напрямую,
  без запуска DP-детектора.

### Генератор синтетики
- `generate_synthetic_batch` — 500+ рядов с random mean/variance/trend сценариями.
- **Баг исправлен**: rejection sampling давал ~5% выживания (70 из 300), заменён
  на генерацию через длины сегментов (100% выживания, `_sample_cps_via_gaps`).
- Плотность: `--min-gap 60 --min-cps 3 --max-cps 8` → ~40% censored в train.

### Текущее состояние (2026-11)

| Параметр | Значение |
| :--- | :--- |
| Train windows | 385 624 (6 real + 400 synth) |
| Val / test windows | 46 563 / 48 573 |
| Censored в train | 39.8% |
| Минимум на non-censored бин | ~3000 |
| Max windows на бин | ~9400 |

### `train_nn.py`
- Архитектура: GLU (feature gating) → SpatialDropout → TCN (4 блока) → SE →
  GlobalAvgPool → Dropout → Linear(37).
- Loss: Focal Loss (γ=2) с весами non-censored=3.0, censored=1.0.
- Метрики: Hit@5, MedAE, Precision@k, Censored accuracy, Coverage@80.
- Early stopping по val MedAE.

---

## Что осталось (не маскируется как решённое)

### Критично для production
- **Temporal holdout**: сейчас 6 реальных рядов целиком в train. Нужен split
  последних 20% каждого реального ряда в отдельный тест — чтобы честно
  проверить обобщение на «будущее».
- **Независимая разметка реальных рядов.** `data/events/events.csv` — ручная
  разметка, но её мало (5–11 CP на ряд). Расширить или использовать как
  weak validation.
- **Production-инференс**: сейчас модель возвращает распределение по бинам.
  Нужен CLI `predict --series X --asof 2026-01-15`, который выдаёт «ожидаемая
  дата следующей CP = X+τ̂».

### Методологические
- Штрафы (`CP_PENALTY_MEAN`, `CP_PENALTY_VAR`) калиброваны на синтетике
  (mean shift, variance shift, trend reversal). На реальных рядах чувствительность
  другая; per-series настройка рекомендована.
- Focal Loss γ=2 и веса классов (3.0/1.0) — эмпирический выбор; для
  конкретной цели («частота правильных ответов») может потребоваться
  калибровка по precision@k.
- `stl_period=0` для синтетики: `resid=0`, поэтому флаги выбросов строятся
  по `value`. Это семантически верно, но residual-панель на графике остаётся
  нулевой — не интерпретировать как «нет аномалий».
- `OnlineDetector` — простой baseline (rolling median/MAD). Для реального
  online-мониторинга рассмотреть `gridcp` (логарифмическая сложность) или
  `focus-cpt` после первого прототипа.

### Воспроизводимость
- Окружение тестировалось на Python 3.12, Windows 10/11. Linux/macOS должны
  работать, но нужен прогон `python -m unittest discover -s tests -v`.
- `statsmodels.STL` может давать незначительно отличающиеся `trend/seasonal/resid`
  на разных платформах (итеративный алгоритм). Фиксация версии `statsmodels==0.14.6`
  минимизирует расхождение, но не устраняет полностью.

---

## История запусков

| Дата | Событие |
| :--- | :--- |
| 2026-10-28 | Первый аудит: 20 тестов, fallback baseline F1=1.0 |
| 2026-10-28 | Единые метрики выбросов (`evaluation.py`), 28 тестов |
| 2026-11-09 | Baseline v1 зафиксирован, калибровка штрафов |
| 2026-11-12 | NN датасет v1 (5274 окна), обнаружен дисбаланс 51% censored |
| 2026-11-13 | Синтетика: фикс rejection sampling (500/500 vs 70/300) |
| 2026-11-13 | NN датасет v3: 385 624 train, 39.8% censored, готов к обучению |

## Как воспроизвести с нуля

```bash
# 1. Установка
python -m venv .venv && source .venv/bin/activate  # или .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Тесты (без сети, без data/)
python -m unittest discover -s tests -v

# 3. Базовый pipeline
python main.py collect
python main.py process
python main.py detect
python main.py evaluate --tolerance 5
python main.py report

# 4. Проверить воспроизводимость
python baseline.py --backend fallback
# baseline_fallback_v1.json должен совпасть с текущим выводом

# 5. NN датасет (если нужен)
python -m data_sources synthetic-batch --n-series 500 \
    --min-gap 60 --min-cps 3 --max-cps 8 --min-points 800 --max-points 1500
python build_nn_dataset.py --include-synthetic-batch

Если baseline не совпадает с эталоном — смотреть test_baseline_regression.py,
не «подгонять» JSON.


## 7. Команды для первого коммита

```bash
# Проверить, что ничего лишнего не попадёт в индекс
git status --porcelain

# Убедиться, что data/raw, data/processed, data/reports игнорируются
git check-ignore -v data/raw/ 2>/dev/null
git check-ignore -v data/processed/ 2>/dev/null
git check-ignore -v data/reports/ 2>/dev/null

# Убедиться, что events.csv НЕ игнорируется
git check-ignore -v data/events/events.csv  # должен вернуть пусто

# Убедиться, что baseline_fallback_v1.json НЕ игнорируется
git check-ignore -v baselines/baseline_fallback_v1.json  # должен вернуть пусто

# Добавить и закоммитить
git add .gitignore requirements.txt requirements-nn.txt README.md REVIEW_NOTES.md
git add main.py config.py core.py data_sources.py evaluation.py report.py
git add baseline.py calibrate.py build_nn_dataset.py
git add data/events/events.csv
git add baselines/baseline_fallback_v1.json
git add tests/

git commit -m "Foundation: stable CP detection + reproducible baseline + NN dataset pipeline"

# Опционально: первый тег для воспроизводимости
git tag -a v0.1.0-foundation -m "Stage 1-3 complete: detection, calibration, NN dataset ready"