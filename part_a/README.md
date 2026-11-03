# Part A: Sydney Restaurant Ratings

Part A analyses historical Sydney restaurant listings for student ID 3170205. The allocation contains 3,000 listings, including 2,053 rated listings used for modelling. The data describes historical listings rather than Sydney restaurants today.

## Current structure

```text
part_a/
├── data/
│   ├── allocated/
│   │   ├── allocation_manifest.json
│   │   ├── student_restaurants_3170205.csv
│   │   └── verification_code.txt
│   └── raw/
│       ├── sydney.geojson
│       └── zomato_rating_ml.csv
├── notebooks/
│   └── part_a_restaurant_analysis.ipynb
├── src/
│   └── allocate_data.py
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

The notebook uses the allocated data and the model seed recorded in `allocation_manifest.json`. Its saved outputs show a shared stratified split of 1,642 training listings and 411 test listings.

## Selected models

Training-set cross-validation selects gradient boosting for regression and random forest for classification.

| Task | Selected model | Saved test result |
|---|---|---:|
| Regression | Gradient boosting | RMSE 0.4152; R² 0.1758 |
| Classification | Random forest | Macro-F1 0.6477; recall 64.8% |

## Opening the notebook

Open [part_a/notebooks/part_a_restaurant_analysis.ipynb](notebooks/part_a_restaurant_analysis.ipynb) from the repository in VS Code or JupyterLab. The saved outputs show the current analysis and results.

## Limitations

The data is historical and the allocation does not represent the current Sydney restaurant market. Coordinate screening uses available map and area evidence, so some coordinate uncertainty remains. The extreme rating bands contain limited examples, and model errors are larger for rare extreme ratings.
