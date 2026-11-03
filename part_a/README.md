# Part A: Sydney Restaurant Ratings

Part A analyses historical Sydney restaurant listings for student ID 3170205. The allocation contains 3,000 listings, including 2,053 rated listings used for modelling. The data describes historical listings rather than Sydney restaurants today.

## Current structure

```text
part_a/
├── data/
│   ├── allocated/
│   │   ├── allocation_manifest.json
│   │   ├── student_restaurants_3170205.csv
│   └── raw/
│       ├── sydney.geojson
│       └── zomato_rating_ml.csv
├── notebooks/
│   └── part_a_restaurant_analysis.ipynb
├── examples/
│   ├── normal_input.csv
│   ├── missing_cost_input.csv
│   └── unseen_subzone_input.csv
├── models/
│   ├── gradient_boosting_regression_metadata.json
│   └── gradient_boosting_regression_pipeline.joblib
├── outputs/
│   ├── cleaned_analysis.csv
│   ├── figures/
│   ├── html/
│   └── tables/
├── docker_run/
│   ├── allocation/
│   ├── outputs/
│   ├── models/
│   ├── examples/
│   └── predictions/
├── src/
│   ├── allocate_data.py
│   ├── part_a_workflow.py
│   ├── predict.py
│   └── run_pipeline.py
├── requirements.txt
├── requirements-notebook.txt
├── Dockerfile
├── .dockerignore
└── .gitattributes
```

The raw CSV, GeoJSON and allocation script are the supplied files. The raw-data Git rule is in `part_a/.gitattributes`.

## Notebook analysis

The notebook covers A1–A9:

- data audit and exploratory analysis;
- coordinate checks and suburb mapping;
- interactive plots, including a 3D chart;
- regression and classification;
- PCA, feature importance and SHAP.

The notebook uses the allocated data and model seed `3170205` recorded in `allocation_manifest.json`. Its saved outputs show a shared stratified split of 1,642 training listings and 411 test listings.

## Selected models

Training-set cross-validation selects gradient boosting for regression and random forest for classification.

| Task | Selected model | Saved test result |
|---|---|---:|
| Regression | Gradient boosting | RMSE 0.4152; R² 0.1758 |
| Classification | Random forest | Macro-F1 0.6477; recall 64.8% |

## Opening the notebook

Open [part_a/notebooks/part_a_restaurant_analysis.ipynb](notebooks/part_a_restaurant_analysis.ipynb) from the repository in VS Code or JupyterLab. The saved outputs show the current analysis and results.

## Local commands

Run the notebook from the repository root with:

```bash
jupyter nbconvert --to notebook --execute --inplace part_a/notebooks/part_a_restaurant_analysis.ipynb --ExecutePreprocessor.timeout=900 --ExecutePreprocessor.kernel_name=python3
```

The standalone workflow uses the same allocation, coordinate screening, split, model candidates and exports without running the notebook:

```bash
python part_a/src/run_pipeline.py
```

The command accepts `--raw-data`, `--geojson`, `--allocation-dir`, `--output-dir`, `--model-dir` and `--examples-dir` for mounted or temporary locations.

The saved regression pipeline is `part_a/models/gradient_boosting_regression_pipeline.joblib`. Run standalone prediction from the repository root with:

```bash
python part_a/src/predict.py --input part_a/examples/normal_input.csv --model part_a/models/gradient_boosting_regression_pipeline.joblib --output /tmp/part_a_predictions.csv
```

The same script also runs from `part_a/`:

```bash
cd part_a
python src/predict.py --input examples/normal_input.csv --model models/gradient_boosting_regression_pipeline.joblib --output /tmp/part_a_predictions.csv
```

The requirements file records the tested Python package versions. The local workflow uses the notebook for analysis and the prediction script for model loading and prediction; it does not retrain the model during prediction.

The tested local environment uses Python 3.14.7. Runtime packages are in `requirements.txt`; notebook packages are added in `requirements-notebook.txt`.

## Docker commands

The Compose services provide the short demonstration commands. Run them from `part_a/`:

```bash
docker compose run --rm pipeline
docker compose run --rm predict
```

Compose uses a default container user of `1000:1000`, so these commands need no Linux-specific setup on Docker Desktop. On Linux or WSL, `PART_A_UID=$(id -u) PART_A_GID=$(id -g)` can be set before the commands when host ownership requires it.

The pipeline writes allocation files, outputs, models and examples under `docker_run/`. The prediction service uses the existing `models/` and `examples/` files and writes `docker_run/predictions/normal_predictions.csv`; it does not require the pipeline or raw data. Clear only the generated demonstration contents with:

```bash
python reset_docker_run.py
```

Build the standalone image from `part_a/`:

```bash
cd part_a
docker build --tag 3170205-part-a:v1.0 .
```

Run the full pipeline with raw data read-only and empty writable destinations:

```bash
PART_A=/path/to/u3170205-dsts11523-final-project/part_a
RUN_DIR=$(mktemp -d /tmp/part_a-run.XXXXXX)
mkdir -p "$RUN_DIR/allocation" "$RUN_DIR/outputs" "$RUN_DIR/models" "$RUN_DIR/examples"
docker run --rm --user "$(id -u):$(id -g)" --env HOME=/tmp/home --tmpfs /tmp \
  -v "$PART_A/data/raw:/input/raw:ro" \
  -v "$RUN_DIR/allocation:/work/allocation" \
  -v "$RUN_DIR/outputs:/work/outputs" \
  -v "$RUN_DIR/models:/work/models" \
  -v "$RUN_DIR/examples:/work/examples" \
  3170205-part-a:v1.0 /app/src/run_pipeline.py \
  --raw-data /input/raw/zomato_rating_ml.csv \
  --geojson /input/raw/sydney.geojson \
  --allocation-dir /work/allocation --output-dir /work/outputs \
  --model-dir /work/models --examples-dir /work/examples
```

Run prediction only with the saved model and one input file:

```bash
PRED_DIR=$(mktemp -d /tmp/part_a-prediction.XXXXXX)
docker run --rm --user "$(id -u):$(id -g)" --env HOME=/tmp/home --tmpfs /tmp \
  -v "$PART_A/models:/input/model:ro" \
  -v "$PART_A/examples/normal_input.csv:/input/normal.csv:ro" \
  -v "$PRED_DIR:/output" \
  3170205-part-a:v1.0 /app/src/predict.py \
  --input /input/normal.csv \
  --model /input/model/gradient_boosting_regression_pipeline.joblib \
  --output /output/normal_predictions.csv
```

The same prediction command accepts the missing-cost, unseen-subzone and missing-column example files. The measured local-versus-Docker maximum prediction difference is `0.0` with `atol=1e-10` and `rtol=0`.

## Limitations

The data is historical and the allocation does not represent the current Sydney restaurant market. Coordinate screening uses available map and area evidence, so some coordinate uncertainty remains. The extreme rating bands contain limited examples, and model errors are larger for rare extreme ratings.
