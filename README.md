# Мониторинг ML-модели: FastAPI + Prometheus + Grafana

Проект решает задачу классификации качества красного вина по датасету `winequality-red.csv`.
Цель — показать полный цикл мониторинга модели: обучение модели, выдача метрик в Prometheus, подключение Prometheus к Grafana и готовый dashboard с метриками модели.

## Что внутри

```text
wine_monitoring_project/
├── app/
│   ├── main.py              # FastAPI API: predict, retrain, health, metrics
│   └── train.py             # обучение модели и сохранение model.joblib
├── data/
│   └── winequality-red.csv  # датасет
├── prometheus/
│   └── prometheus.yml       # scrape /metrics у FastAPI
├── grafana/
│   ├── provisioning/
│   │   ├── datasources/     # автоматическое подключение Prometheus
│   │   └── dashboards/      # автоматическое подключение dashboard JSON
│   └── dashboards/
│       └── wine_model_dashboard.json
├── examples/
│   ├── predict.json
│   └── retrain.json
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Какой датасет и модель используются

Датасет: `winequality-red.csv`.

Цель классификации:

- `1` — хорошее вино, если `quality >= 6`
- `0` — плохое или среднее вино, если `quality < 6`

Модель: `SGDClassifier(loss="log_loss")` + `StandardScaler`.

Почему эта модель выбрана:

- она простая и быстро обучается;
- умеет `partial_fit`, значит её можно дообучать без полного переобучения с нуля;
- хорошо подходит для демонстрации мониторинга и обновления модели.

## Запуск проекта

Из папки проекта выполните:

```bash
docker compose up --build
```

После запуска будут доступны:

- FastAPI: <http://localhost:8000>
- Swagger UI: <http://localhost:8000/docs>
- Prometheus: <http://localhost:9090>
- Grafana: <http://localhost:3000>

Логин и пароль Grafana:

```text
admin / admin
```

Dashboard появится автоматически:

```text
Dashboards → ML Monitoring → Wine Quality Model Monitoring
```

## Как проверить Prometheus

Откройте:

```text
http://localhost:9090/targets
```

В списке targets должен быть job:

```text
wine-model-api
```

Статус должен быть:

```text
UP
```

Также можно открыть метрики напрямую:

```text
http://localhost:8000/metrics
```

И найти там метрики:

```text
model_accuracy_score
model_f1_score
model_train_rows_seen_total
model_prediction_requests_total
model_prediction_latency_seconds
model_retrain_requests_total
model_last_retrain_batch_size
```

## Как проверить предсказание

Через Swagger UI:

1. Откройте <http://localhost:8000/docs>
2. Найдите `POST /predict`
3. Нажмите `Try it out`
4. Вставьте JSON из `examples/predict.json`
5. Нажмите `Execute`

Пример через PowerShell:

```powershell
curl.exe -X POST "http://localhost:8000/predict" `
  -H "Content-Type: application/json" `
  --data-binary "@examples/predict.json"
```

После нескольких запросов на dashboard изменится график `Prediction request rate`.

## Как проверить дообучение модели

Через Swagger UI:

1. Откройте <http://localhost:8000/docs>
2. Найдите `POST /retrain`
3. Нажмите `Try it out`
4. Вставьте:

```json
{
  "sample_size": 120
}
```

5. Нажмите `Execute`

Или через PowerShell:

```powershell
curl.exe -X POST "http://localhost:8000/retrain" `
  -H "Content-Type: application/json" `
  --data-binary "@examples/retrain.json"
```

После этого на dashboard должны измениться:

- `Training rows seen`
- `Retrain requests`
- `Last retrain batch size`
- иногда `Model accuracy score` и `Model F1 score`

## Что отображается на dashboard Grafana

Dashboard уже создан в файле:

```text
grafana/dashboards/wine_model_dashboard.json
```

Панели:

1. `Model accuracy score` — текущая accuracy модели на validation-выборке.
2. `Model F1 score` — текущий F1-score модели.
3. `Training rows seen` — сколько объектов модель уже использовала при обучении и дообучении.
4. `Retrain requests` — сколько раз вызывали endpoint `/retrain`.
5. `Prediction request rate` — частота запросов к `/predict`.
6. `Average prediction latency` — средняя задержка предсказания.
7. `Model quality over time` — изменение accuracy и F1 во времени.
8. `Last retrain batch size` — размер последней порции данных для дообучения.

## Соответствие критериям проверки

| Критерий | Где реализовано |
|---|---|
| Создана модель | `app/train.py`, модель обучается и сохраняется в `model/model.joblib` |
| Метрики модели передаются в Prometheus | `app/main.py` отдаёт `/metrics`, `prometheus/prometheus.yml` скрапит `app:8000/metrics` |
| На dashboard отображены метрики модели | `grafana/dashboards/wine_model_dashboard.json` + provisioning Grafana |
| Модель можно дообучать | `POST /retrain`, внутри используется `partial_fit` |

## Что приложить к отчёту или сдаче

Рекомендую приложить 3 скриншота:

1. `http://localhost:8000/docs` — видно endpoints `/predict`, `/retrain`, `/metrics`.
2. `http://localhost:9090/targets` — видно, что Prometheus target `wine-model-api` имеет статус `UP`.
3. Grafana dashboard `Wine Quality Model Monitoring` — видно метрики модели.

## Остановка проекта

```bash
docker compose down
```

Чтобы удалить сохранённый volume с моделью:

```bash
docker compose down -v
```
