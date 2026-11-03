# Part A: Sydney Restaurant Ratings

Student ID: **3170205**

I analysed 3,000 historical Sydney restaurant listings and used the 2,053 rated listings to build regression and classification models.

## Run with Docker Compose

Start Docker and open a terminal in the repository root. Python is also needed to run the reset script.

```bash
cd part_a
```

Run all commands below from `part_a/`.

The Part A `.env` file sets `COMPOSE_IGNORE_ORPHANS=1` so Compose does not show an orphan-container warning when the stopped pipeline container remains for inspection. It contains no secrets, credentials or API codes.

### 1. Build the image

```bash
docker build --tag 3170205-part-a:v1.0 .
```

The image uses Python 3.14.7 and the package versions in `requirements.txt`. Only the scripts and packages needed to run the system are included. Data and results are shared through mounted folders.

### 2. Prepare the output folders

```bash
python reset_docker_run.py
```

The reset script creates `docker_run/` with five subfolders: `allocation`, `outputs`, `models`, `examples` and `predictions`. Running it again clears the files from previous Docker runs. The other project folders are left unchanged. `docker_run/` is ignored by Git.

### 3. Run the full pipeline

```bash
docker compose run pipeline
```

The pipeline allocates the data, cleans it, creates the train/test split, trains the models and saves the results. Both modelling tasks use the same split. The container can read the raw data but cannot change it.

The completed run produces these results:

| Item | Result |
|---|---:|
| Allocated listings | 3,000 |
| Rated listings | 2,053 |
| Training / test listings | 1,642 / 411 |
| Model seed | 3170205 |
| Selected regressor | Gradient boosting |
| Test RMSE | 0.4151639087 |
| Test R² | 0.1758089926 |
| Selected classifier | Random forest |
| Test macro-F1 | 0.6477142857 |

The console shows actual and predicted ratings for the first 10 test listings. These listings were kept out of training. All 411 test predictions are saved in `docker_run/outputs/tables/a6_test_predictions.csv`.

Results are saved under `docker_run/`: cleaned data, figures, HTML plots and tables in `outputs/`, the saved model in `models/`, and example inputs in `examples/`.

### 4. Run prediction only

```bash
docker compose run predict
```

For prediction, I use the saved gradient-boosting regression pipeline in `models/`. This command reads `examples/normal_input.csv` and predicts with that model, without training again. It can run without running the pipeline command first.

The console shows the restaurant inputs, actual ratings, predictions and errors:

| Subzone | Actual rating | Predicted rating | Absolute error |
|---|---:|---:|---:|
| Mascot | 3.200 | 3.240 | 0.040 |
| Freshwater | 3.400 | 3.247 | 0.153 |

Predictions are saved in `docker_run/predictions/normal_predictions.csv`. The actual ratings are read separately from `examples/normal_reference.csv` to calculate the errors. They are not passed to the model. The console rounds the values; the CSV saves the full predictions.

The containers remain after they finish, so the lecturer can inspect them in Docker Desktop or with Docker commands. Run the reset script to remove the Part A containers before another demonstration.

## Prediction checks

I checked prediction with a missing cost, an unseen subzone and a missing cost column. The commands below repeat these checks using the saved model.

### Missing cost value

```bash
docker compose run predict /app/src/predict.py --input /input/examples/missing_cost_input.csv --model /input/model/gradient_boosting_regression_pipeline.joblib --output /output/missing_cost_predictions.csv
```

The prediction is approximately **3.132362**. The missing cost is filled using the value learned by the imputer during training.

### Unseen subzone

```bash
docker compose run predict /app/src/predict.py --input /input/examples/unseen_subzone_input.csv --model /input/model/gradient_boosting_regression_pipeline.joblib --output /output/unseen_subzone_predictions.csv
```

The prediction is approximately **3.239854**. The encoder handles the new subzone without stopping the prediction.

### Missing cost column

```bash
docker compose run predict /app/src/predict.py --input /input/examples/missing_cost_column_input.csv --model /input/model/gradient_boosting_regression_pipeline.joblib --output /output/missing_cost_column_predictions.csv
```

The script stops with exit status **1** and an error naming the missing `cost` column. No prediction file is created.

## Run locally and compare predictions

For a local run, use Python 3.14.7 and install the packages:

```bash
python -m pip install -r requirements.txt
```

Run the full pipeline locally with:

```bash
python src/run_pipeline.py
```

The local run saves files in `data/allocated/`, `outputs/`, `models/` and `examples/`.

To repeat the comparison, use the same input and saved model locally and in Docker:

```bash
python reset_docker_run.py
python src/predict.py --input examples/normal_input.csv --model models/gradient_boosting_regression_pipeline.joblib --reference examples/normal_reference.csv --output docker_run/predictions/local_predictions.csv
docker compose run predict
python -c "import numpy as np; import pandas as pd; a=pd.read_csv('docker_run/predictions/local_predictions.csv')['prediction']; b=pd.read_csv('docker_run/predictions/normal_predictions.csv')['prediction']; print('Maximum absolute difference:', np.max(np.abs(a.to_numpy()-b.to_numpy()))); np.testing.assert_allclose(a,b,atol=1e-10,rtol=0)"
```

The local and Docker predictions matched exactly: the maximum absolute difference was **0.0**. The comparison uses `atol=1e-10` and `rtol=0`.

## Notebook analysis

All analysis is in the [restaurant analysis notebook](notebooks/part_a_restaurant_analysis.ipynb), covering the data audit, EDA, maps, modelling, PCA, feature importance and SHAP. It can be opened and run in VS Code or JupyterLab using the packages in `requirements-notebook.txt`. The Docker pipeline runs independently of the notebook.

## Direct Docker commands

The full pipeline and prediction can also run directly with Docker. Use either these commands or Docker Compose. These commands use Linux/WSL syntax. Build the image and run `python reset_docker_run.py` first, as shown above.

### Full pipeline

```bash
docker run --name 3170205-part-a-pipeline --user "$(id -u):$(id -g)" --env HOME=/tmp/home --tmpfs /tmp \
  -v "$PWD/data/raw:/input/raw:ro" \
  -v "$PWD/docker_run/allocation:/work/allocation" \
  -v "$PWD/docker_run/outputs:/work/outputs" \
  -v "$PWD/docker_run/models:/work/models" \
  -v "$PWD/docker_run/examples:/work/examples" \
  3170205-part-a:v1.0 /app/src/run_pipeline.py \
  --raw-data /input/raw/zomato_rating_ml.csv \
  --geojson /input/raw/sydney.geojson \
  --allocation-dir /work/allocation --output-dir /work/outputs \
  --model-dir /work/models --examples-dir /work/examples
```

### Prediction only

```bash
docker run --name 3170205-part-a-predict --user "$(id -u):$(id -g)" --env HOME=/tmp/home --tmpfs /tmp \
  -v "$PWD/models:/input/model:ro" \
  -v "$PWD/examples:/input/examples:ro" \
  -v "$PWD/docker_run/predictions:/output" \
  3170205-part-a:v1.0 /app/src/predict.py \
  --input /input/examples/normal_input.csv \
  --model /input/model/gradient_boosting_regression_pipeline.joblib \
  --reference /input/examples/normal_reference.csv \
  --output /output/normal_predictions.csv
```

On Linux/WSL, if the generated files have ownership problems, run Compose with your user and group IDs:

```bash
PART_A_UID=$(id -u) PART_A_GID=$(id -g) docker compose run pipeline
PART_A_UID=$(id -u) PART_A_GID=$(id -g) docker compose run predict
```

## Limitations

The data is historical, so the findings do not describe Sydney restaurants today. Some locations remain uncertain, and there are few listings at the rating extremes. Feature importance and SHAP show what the model uses, not what causes a higher rating.
