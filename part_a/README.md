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
├── src/
│   ├── allocate_data.py
│   ├── part_a_workflow.py
│   └── predict.py
├── requirements.txt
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

## Limitations

The data is historical and the allocation does not represent the current Sydney restaurant market. Coordinate screening uses available map and area evidence, so some coordinate uncertainty remains. The extreme rating bands contain limited examples, and model errors are larger for rare extreme ratings.
