# Salary Prediction Platform Benchmark Report

Audit date: 2026-12-07

Repository revision: `28f89e2d7b5b124fee2bad889b255ea7927050bf`

## 1. Executive Summary

This audit reproduced the repository's existing preprocessing and model-selection protocol in a temporary MLflow database. The existing data was not modified and the existing `artifacts/model.pkl`, `artifacts/preprocessor.pkl`, datasets, and `mlflow.db` were not overwritten.

The benchmark selected Random Forest on validation R²:

- Validation R²: `0.8852077294231004`
- Validation MAE: `14331.203254166669 USD`
- Validation RMSE: `20095.57656718273 USD`
- Untouched test R²: `0.8774695653142752`
- Untouched test MAE: `15231.529028333336 USD`
- Untouched test RMSE: `21139.810563285857 USD`

The benchmark mean-salary baseline produced test R² `-0.00023343533648723103`, MAE `47105.68180533333 USD`, and RMSE `60399.005532664305 USD`.

The full reproduced training pipeline took `51.00171079998836` seconds in this environment.

## 2. Dataset Statistics

| Item | Result |
|---|---:|
| Raw dataset rows | 15,000 |
| Raw dataset columns | 19 |
| Records after cleaning | 15,000 |
| Duplicate records | 0 |
| Missing cells before preprocessing | 0 |
| Missing cells after preprocessing | 0 |
| Raw input columns after target and metadata removal | 12 |
| Source columns explicitly consumed by the ColumnTransformer | 11 |
| Transformed model feature count | 74 |
| Target | `salary_usd` |
| Target units | USD |
| Existing train partition | 12,000 |
| Existing test partition | 3,000 |
| Train/test ratio | 80% / 20% |
| Validation-fit rows | 9,600 |
| Validation rows | 2,400 |
| Overall fit/validation/test ratio | 64% / 16% / 20% |

The repository has no additional cleaning step. The preprocessor drops `job_title` because it is not included in the numeric or categorical ColumnTransformer column lists. The pipeline therefore uses 11 source columns and expands them to 74 numeric model features through one-hot encoding.

The excluded metadata columns are `job_id`, `company_name`, `posting_date`, `application_deadline`, `salary_currency`, and `required_skills`. The target is not included as an input.

## 3. Model Comparison Table

All metrics below come from the temporary benchmark using the 9,600-row fit subset and 2,400-row validation subset. The test set was not used for model selection.

| Candidate model | Validation R² | Validation MAE (USD) | Validation RMSE (USD) | Fit duration (seconds) |
|---|---:|---:|---:|---:|
| Linear Regression | 0.8516618177421087 | 16712.35163571473 | 22843.9196773378 | 0.07897059991955757 |
| Random Forest | 0.8852077294231004 | 14331.203254166669 | 20095.57656718273 | 6.125972300069407 |
| Gradient Boosting | 0.8848010966021878 | 14285.70223554967 | 20131.1377472451 | 2.8152402001433074 |
| Extra Trees | 0.8429034708808331 | 16155.620333333332 | 23508.63661749837 | 29.51442849985324 |
| KNN | 0.7950564830879048 | 19038.01016666667 | 26851.047962249846 | 0.0019146001432090998 |

The selected model is **Random Forest**.

### Existing MLflow Experiment Audit

Existing repository tracking database was inspected read-only.

The existing `AI_Salary_Intelligence` experiment contained one run:

| Run | Status | Existing stored metrics | Final model name |
|---|---|---|---|
| `gentle-crane-551` | FINISHED | Legacy test-set R² values: Linear Regression `0.8524310364805916`, Random Forest `0.8774695653142752`, Gradient Boosting `0.8797635343823643`, Extra Trees `0.8420436829063956`, KNN `0.7871315216004874`, and `r2_score` `0.8797635343823643` | Gradient Boosting |

This existing run did not contain validation R², MAE, or RMSE. Its candidate R² values are legacy test-set results and must not be interpreted as validation metrics. The benchmark did not modify this experiment.

## 4. Final Test Metrics

The Random Forest was refit on all 12,000 existing training rows and evaluated once on the untouched 3,000-row test partition.

| Evaluation | R² | MAE (USD) | RMSE (USD) |
|---|---:|---:|---:|
| Random Forest | 0.8774695653142752 | 15231.529028333336 | 21139.810563285857 |
| Mean-salary baseline | -0.00023343533648723103 | 47105.68180533333 | 60399.005532664305 |

The baseline is a one-value mean prediction using the mean salary of the 12,000 training rows. It was evaluated on the same untouched test partition.

## 5. Training Performance

| Measurement | Result |
|---|---:|
| Reproduced end-to-end benchmark pipeline | 51.00171079998836 seconds |
| Preprocessing fit and train transform | 0.14192850003018975 seconds |
| Preprocessing test transform | 0.0172865001950413 seconds |
| Final selected-model fit on 12,000 rows | 7.225672599859536 seconds |

Candidate fit durations:

| Candidate | Duration (seconds) |
|---|---:|
| Linear Regression | 0.07897059991955757 |
| Random Forest | 6.125972300069407 |
| Gradient Boosting | 2.8152402001433074 |
| Extra Trees | 29.51442849985324 |
| KNN | 0.0019146001432090998 |

## 6. Inference Latency

The existing `artifacts/model.pkl` and `artifacts/preprocessor.pkl` were loaded read-only. No artifact was overwritten.

The fixed sample was the first record of the existing test partition:

```text
job_title=NLP Engineer
experience_level=SE
employment_type=FL
company_location=Denmark
company_size=S
employee_residence=Denmark
education_required=Associate
years_experience=9
remote_ratio=100
job_description_length=2000
industry=Healthcare
benefits_score=7.1
```

Warm-up: 30 predictions.

Measurement count: 200 sequential direct/preprocessing-plus-model predictions.

| Measurement | Direct model predict | Preprocessor + model |
|---|---:|---:|
| Artifact | `model.pkl` | Both saved artifacts |
| First measured latency | 0.3939 ms | 14.0109 ms |
| Average | 0.7151295 ms | 15.286299 ms |
| p50 | 0.5773 ms | 12.8410 ms |
| p95 | 1.1561 ms | 31.8712 ms |
| Minimum | 0.3813 ms | 6.8688 ms |
| Maximum | 9.6118 ms | 45.3616 ms |

| Artifact | Size |
|---|---:|
| `artifacts/model.pkl` | 138,898 bytes (135.64 KiB) |
| `artifacts/preprocessor.pkl` | 3,679 bytes (3.59 KiB) |

## 7. Flask API Benchmark

### Flask test-client benchmark

The existing Flask test client used 30 warm-up POST requests and 200 measured POST requests to `/predictdata`.

| Metric | Result |
|---|---:|
| Successful requests | 200 |
| HTTP errors | 0 |
| Average response time | 14.178091993089765 ms |
| p50 | 13.128700200468302 ms |
| p95 | 17.1188001986593 ms |
| Sequential throughput | 70.51814689061877 requests/second |

This is a test-client measurement, not production throughput.

### Real local Flask HTTP benchmark

The application was started with:

```powershell
python -c "from app import app; app.run(host='127.0.0.1', port=8091, debug=False, use_reloader=False)"
```

This used the existing Flask development server with `debug=False` and no reloader. It did not use Gunicorn.

Startup readiness to HTTP 200 `/` measured `99.5 ms`. The endpoint received 20 warm-up POST requests and 100 measured POST requests.

| Metric | Result |
|---|---:|
| Successful requests | 100 |
| HTTP errors | 0 |
| HTTP 200 responses | 100 |
| Average response time | 58.169773 ms |
| p50 | 49.8183 ms |
| p95 | 116.5508 ms |
| Sequential throughput | 17.189131462918265 requests/second |

This is a single-process local Flask development-server measurement. It does not establish production scalability. Gunicorn was not installed in the Windows environment.

## 8. Hardware and Software Configuration

| Component | Value |
|---|---|
| Device | Acer Swift SFG14-73T |
| CPU | Intel Core Ultra 7 155H |
| Physical cores | 16 |
| Logical processors | 22 |
| Base clock | 1.4 GHz |
| OS | Windows 10, build 26300 |
| Python | 3.11.15 |
| Pandas | 2.3.3 |
| scikit-learn | 1.9.0 |
| MLflow | 3.13.0 |
| Flask | 3.1.3 |
| Gunicorn | Not installed in the Windows environment |
| RAM | 16,866,729,984 bytes (approximately 15.71 GiB) |

## 9. Exact Commands and Methodology

### Environment and dataset audit

```powershell
python --version
git remote -v
git rev-parse HEAD
git status --short
```

Dataset audit command:

```powershell
.\\.venv\\Scripts\\python.exe -c "..."
```

The inline script loaded `data/raw/ai_job_dataset.csv`, `artifacts/train.csv`, and `artifacts/test.csv`, and used Pandas `isna`, `duplicated`, and shape operations.

### Temporary training and inference benchmark

The temporary benchmark script was run with the project virtual-environment Python interpreter. Its machine-specific temporary location is omitted.

The benchmark script:

1. Loaded the existing raw and train/test CSV partitions.
2. Recreated the repository's numeric and categorical pipelines.
3. Fit preprocessing only on the existing 12,000-row training partition.
4. Split transformed training data 80/20 with `random_state=42`.
5. Fit all five candidates only on the 9,600-row fit subset.
6. Chose Random Forest on validation R².
7. Refit it on all 12,000 training rows.
8. Evaluated it once on the 3,000-row test partition.
9. Used temporary SQLite MLflow tracking; existing MLflow data was not modified.
10. Loaded existing model and preprocessor artifacts read-only for inference tests.

### Existing MLflow audit

The existing experiment was queried read-only through the repository's configured tracking database, looking up `AI_Salary_Intelligence` and sorting runs by start time. Its local database URI is omitted.

### Focused tests

```powershell
.\\.venv\\Scripts\\python.exe -c "import unittest; ..."
```

Equivalent unittest command:

```powershell
.\\.venv\\Scripts\\python.exe -m unittest discover -s tests -p test_model_trainer.py -v
```

### Full test command

```powershell
.\\.venv\\Scripts\\python.exe -m unittest discover -s tests -p 'test_*.py' -v
```

The local full-suite rerun set `PYSPARK_PYTHON` and `PYSPARK_DRIVER_PYTHON` to the virtual-environment Python executable so PySpark could launch a Python worker on Windows.

### Test-client API benchmark

The benchmark used `app.test_client()` with 30 warm-up POST requests and 200 timed POST requests.

### Real HTTP API benchmark

```powershell
python -c "from app import app; app.run(host='127.0.0.1', port=8091, debug=False, use_reloader=False)"
```

Measured POST requests used Python `urllib.request` and the fixed form shown above.

## 10. Limitations and Unverified Measurements

- The benchmark environment is Windows, not production hosting hardware.
- Sequential local measurements do not establish throughput or tail behavior under concurrent load.
- No Gunicorn installation was available in the Windows environment, so production WSGI throughput was not measured.
- RAM and CPU values were measured on a shared Windows laptop and are not production hardware results.
- Training and latency values are single-run observations affected by thermal state, filesystem caching, OS scheduling, and background processes.
- The existing MLflow run contains legacy test-set candidate R² values and is inconsistent with the current validation-first implementation. It does not provide MAE or RMSE.
- The pipeline's ColumnTransformer does not consume `job_title`, although it remains as a raw input column.
- The benchmark did not create or replace repository model artifacts. Temporary MLflow records were created outside the repository.

## A. Resume-ready metrics

- Achieved `0.8774695653142752` test R² and `15231.529028333336 USD` test MAE with Random Forest after validation-based model selection on 12,000 training records.
- Evaluated five candidate regressors and benchmarked their validation R², MAE, RMSE, and fit durations; the fastest fit was KNN at `0.0019146001432090998` seconds, while Random Forest reached validation R² `0.8852077294231004`.
- Measured `0.7151295 ms` average direct model prediction latency and `15.286299 ms` average preprocessor-plus-model latency for the saved artifacts.
- The fixed local Flask test client completed 200 POST requests with `70.51814689061877 requests/second`, zero HTTP errors, `13.128700200468302 ms` p50, and `17.1188001986593 ms` p95.

## B. Three strongest resume bullets

1. Benchmarked five regression models with validation-first selection and achieved `0.8774695653142752` untouched test R² and `15231.529028333336 USD` MAE on a 15,000-record salary dataset.
2. Improved evaluation methodology with an 64%/16%/20% fit/validation/test partition and measured end-to-end training at `51.00171079998836` seconds, including individual candidate fit durations.
3. Validated local Flask inference with 200 test-client requests at `70.51814689061877 req/s` and zero HTTP errors, plus `0.7151295 ms` average direct model prediction latency.

## C. Missing Measurements

- Production Gunicorn throughput: unavailable because Gunicorn is not installed in the Windows benchmark environment.
- Concurrent API throughput and production scalability: not measured.
- Independent cross-validation metrics: not measured; the existing protocol uses a single 80/20 validation split within the 12,000-row training partition.
