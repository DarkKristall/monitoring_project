# Краткий отчёт по проекту

## Цель

Реализовать мониторинг ML-модели через Prometheus и Grafana.

## Решаемая задача

Используется датасет красного вина `winequality-red.csv`. Модель решает задачу бинарной классификации:

- `1`: качество вина `quality >= 6`;
- `0`: качество вина `quality < 6`.

## Модель

Модель построена как связка:

- `StandardScaler` — масштабирование признаков;
- `SGDClassifier(loss="log_loss")` — классификатор, похожий на логистическую регрессию, но с поддержкой инкрементального обучения через `partial_fit`.

Модель обучается в `app/train.py` и сохраняется в `model/model.joblib`.

## API

FastAPI-приложение находится в `app/main.py`.

Основные endpoints:

- `GET /health` — проверка сервиса и текущего качества модели;
- `POST /predict` — получение предсказания;
- `POST /retrain` — дообучение модели;
- `GET /metrics` — метрики в формате Prometheus;
- `GET /model-info` — информация о модели.

## Метрики Prometheus

В Prometheus передаются следующие метрики:

- `model_accuracy_score` — accuracy модели;
- `model_f1_score` — F1-score модели;
- `model_train_rows_seen_total` — количество объектов, которые модель использовала при обучении и дообучении;
- `model_prediction_requests_total` — количество запросов к модели;
- `model_prediction_errors_total` — количество ошибок предсказания;
- `model_prediction_latency_seconds` — задержка предсказаний;
- `model_retrain_requests_total` — количество запусков дообучения;
- `model_last_retrain_batch_size` — размер последнего batch для дообучения.

## Prometheus

Prometheus настроен в `prometheus/prometheus.yml`.

Он скрапит endpoint FastAPI:

```yaml
scrape_configs:
  - job_name: "wine-model-api"
    metrics_path: /metrics
    static_configs:
      - targets: ["app:8000"]
```

## Grafana

Grafana настраивается автоматически через provisioning:

- datasource Prometheus: `grafana/provisioning/datasources/prometheus.yml`;
- dashboard: `grafana/dashboards/wine_model_dashboard.json`.

На dashboard отображаются accuracy, F1, количество предсказаний, latency, количество дообучений и размер последнего batch.

## Дообучение модели

Дообучение реализовано через endpoint:

```text
POST /retrain
```

Если передать `sample_size`, сервис возьмёт случайную порцию данных из исходного датасета и выполнит `partial_fit`.

Пример:

```json
{
  "sample_size": 120
}
```

После дообучения обновляются метрики Prometheus и dashboard Grafana.

## Вывод

В проекте выполнены все критерии:

1. Модель создана и обучается.
2. Метрики модели отдаются через `/metrics` и скрапятся Prometheus.
3. В Grafana отображается dashboard с метриками модели.
4. Модель можно дообучать через `/retrain`.
