# Part A: Sydney Restaurant Ratings

This part investigates historical Sydney restaurant listings for student ID 3170205. It describes the supplied historical data and does not represent Sydney restaurants today. The current analysis is in [part_a/notebooks/part_a_restaurant_analysis.ipynb](notebooks/part_a_restaurant_analysis.ipynb).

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

The raw CSV, GeoJSON and allocation script are the supplied files and were preserved unchanged. The raw-data Git rule is in `part_a/.gitattributes`.

## Allocation and setup

The supplied allocation was made for student ID `3170205`. The manifest records allocation version `sydney-ml-v2`, 3,000 allocated rows and `MODEL_SEED = 3170205`. The rating-band counts are 60 below 2.5, 1,286 from 2.5–3.4, 547 from 3.5–3.9, 145 from 4.0–4.4, 15 at 4.5 or above and 947 without a rating.

The source CSV fingerprint recorded in the manifest is `39350cb09da227bd289581347f3f20466eb326b5dc88b547a263a8e69b126289`. The allocated-data fingerprint is `79cfee05119e958ad99e4782eda5013dd8af887cdfc69fc7fe9964d766ae6f55`, and the verification code is `SYD-8C3AD4EF7DE030E53F14AD34`.

## Completed notebook work

The saved notebook contains the completed exploratory and modelling analysis for A1–A9. Its saved outputs show the following:

- A1 audited the 3,000 rows, types, missingness, ranges, summary statistics, repeated names, duplicate records, cost outliers and coordinate values. It found 947 missing ratings, 108 missing costs, 97 missing coordinate pairs and seven missing venue types. There were no exact duplicate rows or repeated record IDs, and 16 rows had repeated names.
- A2 answered six questions with labelled plots and explanations. The analysis covered distributions, common subzones/cuisines/types, cost by rating band, Spearman relationships, café versus fine-dining ratings and combined cost/cuisine-count/venue patterns.
- A3 matched coordinate points to the supplied suburb shapes using a common CRS, excluded the 23 shape-less suburbs from matching and reviewed coordinate consistency against subzone labels. The original spatial match was 2,584 matched, 319 unmatched with usable coordinates and 97 without coordinates. The review retained 2,809 coordinate pairs and withheld 94 uncertain pairs. The suburb map counted allocated Cafe listings using retained coordinates.
- A4 displayed Plotly interactive cost-rating, three-dimensional and coordinate views with hover, zoom, rotation or legend selection. The notebook explains what these interactions reveal beyond static plots.
- A5 excluded unrated rows from supervised modelling, kept `record_id` and `title` out of predictors, used the checked features and cuisine count, and placed learned imputation, encoding and scaling in pipelines. A single stratified 80/20 split was shared by regression and classification: 1,642 training rows and 411 test rows, with 565 and 142 positive class labels respectively.
- A6 compared a training-mean baseline, linear regression, NumPy batch gradient descent, Ridge, random forest and gradient boosting. The loss plot and the gradient-descent comparison with linear regression were saved in the notebook.
- A7 compared a majority baseline, logistic regression, random forest, gradient boosting and k-nearest neighbours. It reported accuracy, precision, recall, F1, macro-F1 and confusion matrices.
- A8 scaled encoded features, plotted explained variance and the first two components, and compared Ridge with and without 90% PCA. The saved analysis found that 372 components retained 90% of variance.
- A9 reported test permutation importance and SHAP results for the selected gradient-boosting regressor, plus permutation importance for the selected classifier. The notebook explains that these results describe model use rather than causation.

## Selected models and saved notebook results

Training-set five-fold cross-validation selected gradient boosting for regression and random forest for classification. The test results below are the values saved in the notebook; this stage did not rerun the notebook.

| Regression model | MSE | RMSE | R² |
|---|---:|---:|---:|
| Mean baseline | 0.209171 | 0.457352 | -0.000209 |
| Linear regression | 0.199650 | 0.446822 | 0.045320 |
| NumPy gradient descent | 0.199651 | 0.446823 | 0.045315 |
| Ridge | 0.192454 | 0.438696 | 0.079729 |
| Random forest | 0.176815 | 0.420493 | 0.154513 |
| Gradient boosting | 0.172361 | 0.415164 | 0.175809 |

Gradient boosting had CV RMSE 0.432218, narrowly below random forest at 0.432241 and the mean baseline at 0.455037. The NumPy gradient-descent and linear-regression predictions differed by saved test RMSE 0.0006484641.

| Classification model | Accuracy | Precision | Recall | F1 | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Majority baseline | 0.654501 | 0 | 0 | 0 | 0.395588 |
| Logistic regression | 0.669100 | 0.525424 | 0.436620 | 0.476923 | 0.617465 |
| Random forest | 0.664234 | 0.511111 | 0.647887 | 0.571429 | 0.647714 |
| Gradient boosting | 0.676399 | 0.600000 | 0.190141 | 0.288770 | 0.539661 |
| K-nearest neighbours | 0.639903 | 0.470588 | 0.338028 | 0.393443 | 0.568694 |

Random forest had the highest CV macro-F1 at 0.628859. Its saved test confusion counts were TN 181, FP 88, FN 50 and TP 92. It found more positive cases than the majority baseline, although its accuracy was only slightly higher than that baseline.

## Opening the notebook

The notebook is stored under `part_a/notebooks/` and uses paths relative to the repository structure. Open it from the repository in JupyterLab or another compatible notebook viewer. Its saved outputs document the current results. The notebook has not been packaged with a repository requirements file, so dependency installation commands are not specified here. Dependency version pinning is pending.

If the notebook is run later, it should use only the allocated CSV, the manifest and the supplied raw GeoJSON. It should not replace the saved outputs without an authorised verification step. Any newly obtained results should be compared with the saved notebook results and reported separately.

## Limitations

The dataset is historical and the allocated rating bands are fixed, so the findings do not describe the current Sydney market. The 947 unrated rows cannot be used for supervised evaluation. Coordinate screening used distance, named-area evidence and nearby allocated listings; retained coordinates may still be inaccurate, and the allocation-wide peer screen is a limitation. The model predictions are drawn towards common middle ratings and perform poorly at rare rating extremes. The highest rating band has only 15 allocated rows. Feature importance and SHAP do not establish causal effects.

## Pending assignment work

The notebook analysis does not yet provide the physical reproducibility and deployment deliverables required by A10–A12. Pending work includes:

- exporting cleaned data, the coordinate audit, split `record_id` files, static figures, map counts and an interactive HTML file;
- saving the fitted gradient-boosting preprocessing-and-model pipeline under `models/`;
- creating and testing `src/predict.py`, including missing-cost, unseen-subzone and missing-column cases;
- comparing local and Docker predictions on the same input;
- adding exact dependency versions, `Dockerfile`, `.dockerignore`, bind-mounted pipeline and prediction commands;
- documenting those commands and outputs in this README; and
- completing the required Git history, final tag, report, presentation and submission checks.

These items have not been claimed as complete because the corresponding files or verification evidence are not currently present.
