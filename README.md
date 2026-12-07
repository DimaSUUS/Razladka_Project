# Time Series Change Point Detection

Учебный проект: сбор рыночных данных, офлайн-детекция change points (CP),
каузальный онлайн-детектор и supervised-модель для предсказания времени
до следующей CP. Разработан без жёсткой зависимости от `ruptures` /
`ruptures-rs`: используется собственный dynamic-programming fallback.

## Что умеет

- **Сбор**: CBR XML (USD/EUR/CNY к рублю), опционально yfinance,
  массовая генерация синтетических рядов.
- **Обработка**: STL-разложение, robust outliers, causal-признаки.
- **Детекция CP**: два прохода (mean shift + variance shift),
  DP-fallback по умолчанию, `rustures`/`ruptures_rs` как опция.
- **Оценка**: one-to-one precision/recall/F1 с допуском, mean offset.
- **Онлайн**: `OnlineDetector` — причинный (только прошлое) детектор.
- **Экспорт датасета**: `build_nn_dataset.py` — окна + метки для NN.
- **Обучение**: `train_nn.py` (TCN + focal loss) — предсказание τ до CP.

## Требования

- Python 3.10–3.12
- ~2 GB свободного диска (базовый проект + данные + чекпойнты)
- 8 GB RAM достаточно (датасет для NN читается через memmap)

## Установка

```bash
git clone <repo-url>
cd <repo>
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux/macOS
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

Для обучения NN дополнительно:
# CPU (~200 MB)
pip install torch --index-url https://download.pytorch.org/whl/cpu
# GPU (CUDA 12.1)
pip install torch --index-url https://download.pytorch.org/whl/cu121

Быстрый старт (без NN)

# 1. Сбор: CBR + базовая синтетика (yfinance опционален)
python main.py collect

# 2. Обработка: STL + outliers + календарные признаки
python main.py process

# 3. Детекция CP (по умолчанию fallback, без внешних зависимостей)
python main.py detect

# 4. Оценка на синтетическом ground truth
python main.py evaluate --tolerance 5

# 5. Графики и сводка
python main.py report

# 6. Воспроизводимый baseline (F1=1.0 на синтетике)
python baseline.py --backend fallback --output baselines/baseline_fallback_v1.json

# 7. Калибровка штрафов на синтетике
python calibrate.py --backend fallback

NN pipeline

# 1. Массовая генерация синтетики (500+ рядов)
python -m data_sources synthetic-batch --n-series 500 `
    --min-gap 60 --min-cps 3 --max-cps 8 `
    --min-points 800 --max-points 1500

# 2. Экспорт датасета (X: memmap, ~400k окон за 5–10 минут)
python build_nn_dataset.py --include-synthetic-batch

# 3. Обучение TCN (30 эпох, ~20–30 мин на CPU)
python train_nn.py --epochs 30

# Или быстрая проверка (5 эпох, ~3 мин)
python train_nn.py --epochs 5

Выход:

data/reports/nn_training/best_model.pt — чекпойнт лучшей модели

data/reports/nn_training/test_metrics.json — Hit@5, MedAE, Precision@k

data/reports/nn_training/history.json — кривая обучения

Структура проекта
.
├── main.py                    # CLI: collect / process / detect / evaluate / ...
├── config.py                  # пути, штрафы, series_config
├── core.py                    # STL, outliers, детекция CP, OnlineDetector
├── data_sources.py            # CBR, yfinance, синтетика
├── evaluation.py              # метрики CP и outliers
├── report.py                  # графики, сводки
├── baseline.py                # воспроизводимый benchmark
├── calibrate.py               # калибровка штрафов
├── build_nn_dataset.py        # экспорт датасета для NN
├── train_nn.py                # обучение TCN (требует torch)
├── requirements.txt           # базовые зависимости
├── requirements-nn.txt        # NN (torch)
├── baselines/
│   └── baseline_fallback_v1.json   # эталон (в git)
├── data/
│   ├── events/
│   │   └── events.csv         # ручная разметка (в git)
│   ├── raw/                   # генерируется
│   ├── processed/             # генерируется
│   └── reports/               # генерируется
└── tests/
    ├── test_core.py
    ├── test_data_contract.py
    ├── test_detection_benchmark.py
    ├── test_process_integration.py
    ├── test_sources.py
    └── test_baseline_regression.py

Тесты

python -m unittest discover -s tests -v

Все тесты используют фикстуры и моки — не требуют сети и не зависят
от data/. Регрессионный тест test_baseline_regression.py сравнивает
текущий pipeline с baselines/baseline_fallback_v1.json.

CLI — все команды
python main.py collect                    # CBR + синтетика
python main.py process [--allow-stale]    # STL + outliers
python main.py detect [--backend ...]     # CP detection
python main.py evaluate [--tolerance 5]   # F1 vs ground truth
python main.py report                     # графики + summary
python main.py check                      # диагностика raw / processed
python main.py inspect --series USD_RUB   # посмотреть processed
python main.py stream --series USD_RUB    # симулятор (без детекции)

--backend для detect/evaluate:
fallback (default) — встроенный DP, без зависимостей
rustures — если установлен rustures
ruptures_rs — если установлен ruptures-rs
auto — первый доступный

Воспроизводимость
Baseline: python baseline.py --backend fallback
сохраняет baselines/baseline_fallback_v1.json с:
версиями библиотек, версией Python;
параметрами штрафов;
seed-ами сценариев;
SHA-256 ключевых модулей;
результатами по 4 синтетическим сценариям (mean/variance/trend/no-change).

Калибровка: python calibrate.py --backend fallback
сохраняет data/reports/calibration.json с рекомендованными диапазонами.
Проверка после изменений:
python -m unittest discover -s tests -v
python baseline.py --backend fallback

Если baseline_fallback_v1.json не совпадает с новым прогоном — разобраться,
не «подгонять» ожидания.

Известные ограничения
Реальные финансовые ряды без независимой разметки. Оценки precision/recall
на FX/equities не имеют смысла без ручной разметки — они показывают только
устойчивость, а не точность. Ручная разметка хранится в data/events/events.csv.

Штрафы калиброваны на синтетике (CP_PENALTY_MEAN=10, CP_PENALTY_VAR=30).
На реальных рядах чувствительность другая; для регуляции — SERIES_CONFIG
(cp_penalty_mean, cp_penalty_var).

STL и центрированные статистики offline. Нельзя использовать как
causal features в прогнозной модели. Для causal — OnlineDetector.

stream — симулятор, не online-детектор. Реальная online-детекция через
OnlineDetector.update().

train_nn.py — прототип. Не путать с production-моделью: обучение на
синтетике + weak labels реальных рядов. Честная оценка на будущих данных
(temporal holdout) — следующий шаг.

Лицензия
Учебный проект. Использование данных CBR — согласно условиям ЦБ РФ.
yfinance — согласно условиям Yahoo Finance.

Проверка «с нуля» на другой машине
После git clone на чистой машине:
python -m venv .venv
.venv/Scripts/activate   # или source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v   # должно быть OK

python main.py collect
python main.py process
python main.py detect
python main.py evaluate --tolerance 5
python main.py report

python baseline.py --backend fallback

Если baseline.py выдал F1=1.0 на всех 4 кейсах и результат совпадает
с baselines/baseline_fallback_v1.json — проект разворачивается корректно.

Без yfinance и holidays — это норма, они опциональны. collect создаст
только CBR + синтетику, process обработает их, detect работает на fallback.


