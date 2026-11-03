"""Run the complete local Part A workflow without a notebook."""

import argparse
import hashlib
import importlib.metadata as package_metadata
import json
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import seaborn as sns
import shap
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from part_a_workflow import (
    FEATURE_COLUMNS,
    build_preprocessor,
    ensure_verified_allocation,
    fit_classification_models,
    fit_regression_models,
    make_coordinate_review,
    make_model_pipeline,
    parse_labels,
    prepare_model_split,
    predict_with_pipeline,
    rating_band_labels,
    write_prediction_examples,
)

warnings.filterwarnings("ignore")
PALETTE = ["#18354A", "#168A91", "#C46B46", "#D1A44A", "#78638C"]
BANDS = ["Below 2.5", "2.5–3.4", "3.5–3.9", "4.0–4.4", "4.5+"]
TARGET = "rating_number_historical"


def configure_style():
    """Use the notebook's static plotting style without requiring a display."""
    plt.style.use("classic")
    sns.set_palette(PALETTE)
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.grid": False,
            "axes.edgecolor": "#657582",
            "axes.labelcolor": "#243746",
            "text.color": "#243746",
            "xtick.color": "#455A69",
            "ytick.color": "#455A69",
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "figure.dpi": 110,
        }
    )


def save_plot(figure_dir, filename):
    """Save the current figure using the existing figure convention."""
    for axis in plt.gcf().axes:
        axis.grid(False, which="both")
    plt.tight_layout()
    plt.savefig(figure_dir / filename, dpi=180, bbox_inches="tight")
    plt.close()


def write_eda_outputs(df, output_dir, figure_dir, table_dir):
    """Write the audit and EDA tables and static figures."""
    audit = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "missing_n": df.isna().sum(),
            "missing_pct": df.isna().mean() * 100,
            "unique_nonmissing": df.nunique(),
        }
    )
    summary = df.select_dtypes(include="number").describe().T
    summary["skewness"] = df.select_dtypes(include="number").skew()
    audit.to_csv(table_dir / "a1_audit.csv")
    summary.round(3).to_csv(table_dir / "a1_numeric_summary.csv")
    audit.missing_pct.sort_values().plot.barh(figsize=(8, 4), color=PALETTE[0])
    plt.xlabel("Missing records (%)")
    plt.title("Missingness in the 3,000 allocated listings")
    save_plot(figure_dir, "a1_missingness.png")

    eda = df.copy()
    eda["cuisine_labels"] = eda.cuisine.map(parse_labels)
    eda["venue_labels"] = eda.type.map(parse_labels)
    eda["n_cuisines"] = eda.cuisine_labels.map(
        lambda values: len([value for value in values if value != "__MISSING__"])
    )
    eda["rating_band"] = rating_band_labels(eda[TARGET])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    sns.histplot(df.cost.dropna(), bins=35, ax=axes[0], color=PALETTE[0])
    axes[0].set(xlabel="Average cost for two (AUD)", title="Observed cost distribution")
    sns.boxplot(x=df.cost, ax=axes[1], color="#63A8AB")
    axes[1].set(xlabel="Cost spread and unusual values", ylabel="Observed listings")
    sns.histplot(df[TARGET].dropna(), bins=np.arange(1.75, 5.06, 0.1), ax=axes[2], color=PALETTE[2])
    axes[2].set(xlabel="Historical rating", title="Observed rating distribution")
    save_plot(figure_dir, "a2_q1_distributions.png")

    rated_target = df[TARGET].dropna()
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    sns.histplot(rated_target, bins=np.arange(1.75, 5.06, 0.1), color=PALETTE[0], ax=axes[0, 0])
    axes[0, 0].set(title=f"Historical rating distribution (n={len(rated_target):,})", xlabel="Historical rating")
    sns.boxplot(x=rated_target, color=PALETTE[1], ax=axes[0, 1])
    axes[0, 1].set(title="Historical rating: median, quartiles and extremes", xlabel="Historical rating")
    band_frequency = rating_band_labels(rated_target).value_counts(sort=False)
    band_frequency.plot.bar(ax=axes[1, 0], color=PALETTE, rot=0, edgecolor="white")
    axes[1, 0].set(title="Allocated rating-band counts", xlabel="Rating band", ylabel="Number of listings")
    class_frequency = (rated_target >= 3.5).value_counts().reindex([False, True])
    axes[1, 1].bar(["Below 3.5 (0)", "3.5 or above (1)"], class_frequency, color=PALETTE[:2])
    axes[1, 1].set(title="Classification target balance", ylabel="Number of listings")
    save_plot(figure_dir, "a2_target_distribution.png")

    sub_counts = df.subzone.value_counts()
    cuisine_counts = eda.cuisine_labels.explode().loc[lambda values: values != "__MISSING__"].value_counts()
    venue_counts = eda.venue_labels.explode().loc[lambda values: values != "__MISSING__"].value_counts()
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for counts, axis, title in zip([sub_counts, cuisine_counts, venue_counts], axes, ["Top subzone labels", "Top cuisine labels", "Top venue labels"]):
        counts.head(10).sort_values().plot.barh(ax=axis, color=PALETTE[0])
        axis.set(title=title, xlabel="Number of listings", ylabel="")
    save_plot(figure_dir, "a2_q2_categories.png")
    sub_counts.to_frame("records").to_csv(table_dir / "a2_subzone_counts.csv")
    cuisine_counts.to_frame("records").to_csv(table_dir / "a2_cuisine_counts.csv")
    venue_counts.to_frame("records").to_csv(table_dir / "a2_venue_counts.csv")

    band_cost = eda.groupby("rating_band", observed=False).agg(total=("record_id", "size"), cost_n=("cost", "count"), median_cost=("cost", "median"), mean_cost=("cost", "mean"))
    band_cost.round(3).to_csv(table_dir / "a2_cost_by_rating_band.csv")
    plt.figure(figsize=(9, 5))
    sns.boxplot(data=eda.dropna(subset=["rating_band", "cost"]), x="rating_band", y="cost", order=BANDS, color="#63A8AB")
    plt.xlabel("Historical rating band")
    plt.ylabel("Average cost for two (AUD)")
    plt.title("Cost by rating band; consult table for available sample sizes")
    save_plot(figure_dir, "a2_q3_cost_by_rating_band.png")

    corr_rows = []
    for other in [TARGET, "n_cuisines"]:
        pairs = eda[["cost", other]].dropna()
        rho, p_value = spearmanr(pairs.cost, pairs[other])
        corr_rows.append({"pair": f"cost vs {other}", "n": len(pairs), "Spearman_rho": rho, "p_value": p_value})
    pd.DataFrame(corr_rows).set_index("pair").to_csv(table_dir / "a2_correlations.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.scatterplot(data=eda, x="cost", y=TARGET, alpha=0.35, s=18, ax=axes[0])
    sns.regplot(data=eda, x="cost", y=TARGET, scatter=False, ci=None, line_kws={"color": PALETTE[2], "linewidth": 2}, ax=axes[0])
    sns.boxplot(data=eda, x="n_cuisines", y="cost", color="#63A8AB", ax=axes[1])
    axes[0].set(title="Cost and historical rating", xlabel="Cost for two (AUD)", ylabel="Historical rating")
    axes[1].set(title="Cost and number of cuisine labels", xlabel="Number of cuisines", ylabel="Cost for two (AUD)")
    save_plot(figure_dir, "a2_q4_correlations.png")

    comparison_labels = ["Café", "Fine Dining"]
    if "Cafés" not in venue_counts.index and "Cafes" in venue_counts.index:
        comparison_labels[0] = "Cafes"
    parts = []
    for label in comparison_labels:
        part = eda.loc[eda.venue_labels.map(lambda values: label in values), ["record_id", TARGET]].copy()
        part["venue_group"] = label
        parts.append(part)
    venue_compare = pd.concat(parts, ignore_index=True)
    plt.figure(figsize=(7, 4))
    sns.boxplot(data=venue_compare, x="venue_group", y=TARGET, color="#63A8AB")
    plt.title("Historical rating by venue type")
    plt.xlabel("Venue label")
    plt.ylabel("Historical rating")
    save_plot(figure_dir, "a2_q5_venue_ratings.png")

    plt.figure(figsize=(7, 5))
    sns.heatmap(eda[["cost", TARGET, "n_cuisines"]].corr(method="spearman"), annot=True, fmt=".2f", vmin=-1, vmax=1, cmap="coolwarm")
    plt.title("Spearman associations (pairwise observed values)")
    save_plot(figure_dir, "a2_q6_spearman_heatmap.png")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.scatterplot(data=eda, x="cost", y=TARGET, hue="n_cuisines", palette="viridis", alpha=0.45, s=20, ax=axes[0])
    joined = venue_compare.merge(eda[["record_id", "cost"]], on="record_id", how="left")
    sns.scatterplot(data=joined, x="cost", y=TARGET, hue="venue_group", alpha=0.45, s=20, ax=axes[1])
    axes[0].set(title="Cost, rating and cuisine variety", xlabel="Cost for two (AUD)", ylabel="Historical rating")
    axes[1].set(title="Cost–rating relationship by venue group", xlabel="Cost for two (AUD)", ylabel="Historical rating")
    save_plot(figure_dir, "a2_q6_joint_patterns.png")
    return eda, sub_counts, cuisine_counts, venue_counts


def write_map_outputs(df, analysis, review, suburbs, joined_geo, matched, figure_dir, table_dir, html_dir):
    """Write coordinate audit, static maps and the offline interactive map."""
    review_columns = ["record_id", "title", "subzone", "lat", "lng", "matched_suburb", "location_assessment", "decision", "evidence"]
    review[review_columns].to_csv(table_dir / "a3_coordinate_audit.csv", index=False)
    spatial_counts = pd.DataFrame({"records": [int(matched.sum()), int((~matched).sum()), int((df.lat.isna() | df.lng.isna()).sum())]}, index=["Matched", "Unmatched with usable coordinates", "Without usable coordinates"])
    spatial_counts.to_csv(table_dir / "a3_spatial_counts.csv")

    ax = suburbs.to_crs(4326).plot(figsize=(10, 8), color="#eeeeee", edgecolor="#999999", linewidth=0.25)
    available = df.lat.notna() & df.lng.notna()
    points = gpd.GeoDataFrame(df.loc[available].copy(), geometry=gpd.points_from_xy(df.loc[available, "lng"], df.loc[available, "lat"]), crs=4326)
    points["decision"] = points.record_id.map(review.set_index("record_id").decision)
    for decision, color, label in [("retain", PALETTE[0], "Retained coordinates"), ("exclude_coordinates", PALETTE[2], "Withheld coordinates")]:
        points.loc[points.decision.eq(decision)].plot(ax=ax, color=color, markersize=7, alpha=0.6, label=label)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
    ax.set(xlabel="Longitude", ylabel="Latitude", title="Original points and supplied map coverage")
    save_plot(figure_dir, "a3_coordinate_screening.png")

    cuisine_choice = analysis.cuisine_labels.explode().loc[lambda values: values != "__MISSING__"].value_counts().index[0]
    cuisine_ids = set(analysis.loc[analysis.cuisine_labels.map(lambda values: cuisine_choice in values), "record_id"]) if "cuisine_labels" in analysis else set()
    retained_ids = set(review.loc[review.decision.eq("retain"), "record_id"])
    counts = joined_geo.loc[matched & joined_geo.record_id.isin(cuisine_ids) & joined_geo.record_id.isin(retained_ids)].groupby("index_right").size()
    mapped = suburbs.copy()
    mapped["restaurant_count"] = mapped.index.to_series().map(counts).fillna(0).astype(int)
    ax = mapped.plot(column="restaurant_count", cmap="YlGnBu", legend=True, figsize=(10, 9), edgecolor="grey", linewidth=0.15)
    ax.set_title(f"Allocated listings serving {cuisine_choice} by suburb (screened coordinates)")
    ax.set_xlabel("Longitude (degrees east)")
    ax.set_ylabel("Latitude (degrees north)")
    save_plot(figure_dir, "a3_cafe_suburb_map.png")
    mapped.drop(columns="geometry").to_csv(table_dir / "a3_cafe_suburb_counts.csv", index=False)

    map_data = df.loc[df.lat.notna() & df.lng.notna()].copy()
    lookup = review.set_index("record_id")
    map_data["screening_decision"] = map_data.record_id.map(lookup.decision)
    map_data["screening_group"] = map_data.record_id.map(lookup.review_group)
    map_data["display_group"] = np.select([map_data.screening_decision.ne("retain"), map_data[TARGET].isna()], ["Withheld coordinates", "Retained · unrated"], default="Retained · rated")
    pio.templates["classic_clean"] = pio.templates["simple_white"]
    pio.templates["classic_clean"].layout.update(font=dict(family="Arial, sans-serif", size=13, color="#243746"), paper_bgcolor="white", plot_bgcolor="white")
    coordinate_map = go.Figure()
    outline_lons, outline_lats = [], []
    for geometry in suburbs.to_crs(4326).geometry:
        polygons = list(geometry.geoms) if geometry.geom_type == "MultiPolygon" else [geometry]
        for polygon in polygons:
            x, y = polygon.exterior.xy
            outline_lons.extend(list(x) + [None])
            outline_lats.extend(list(y) + [None])
    coordinate_map.add_trace(go.Scattermap(lon=outline_lons, lat=outline_lats, mode="lines", line=dict(color="#BAC7CE", width=0.7), hoverinfo="skip", showlegend=False, name="Supplied suburb boundaries"))
    for label, colour in [("Retained · rated", PALETTE[1]), ("Retained · unrated", "#8595A2"), ("Withheld coordinates", PALETTE[2])]:
        group = map_data.loc[map_data.display_group.eq(label)]
        coordinate_map.add_trace(go.Scattermap(lon=group.lng, lat=group.lat, mode="markers", marker=dict(size=9, opacity=0.82, color=colour), name=f"{label} ({len(group):,})"))
    coordinate_map.update_layout(template="classic_clean", title=f"All {len(map_data):,} supplied coordinate pairs — hover, zoom and filter", map=dict(style="white-bg", center=dict(lon=float((map_data.lng.min()+map_data.lng.max())/2), lat=float((map_data.lat.min()+map_data.lat.max())/2)), zoom=8.8), height=780, margin=dict(l=50, r=100, t=100, b=120))
    coordinate_map.write_html(html_dir / "a3_coordinate_map.html", include_plotlyjs=True, full_html=True)


def write_interactive_outputs(eda, cuisine_counts, html_dir):
    """Write the two required offline interactive charts."""
    pio.templates["classic_clean"] = pio.templates["simple_white"]
    pio.templates["classic_clean"].layout.update(font=dict(family="Arial, sans-serif", size=13, color="#243746"), paper_bgcolor="white", plot_bgcolor="white")
    interactive = px.scatter(eda.dropna(subset=["cost", TARGET]), x="cost", y=TARGET, color="n_cuisines", hover_name="title", hover_data=["record_id", "subzone"], title="Historical cost and rating: hover, zoom and inspect")
    interactive.update_layout(template="classic_clean", height=560)
    interactive.write_html(html_dir / "a4_cost_rating.html", include_plotlyjs=True, full_html=True)
    three_data = eda.dropna(subset=["cost", TARGET]).copy()
    three_data["band_label"] = three_data.rating_band.astype(str)
    chart = px.scatter_3d(three_data, x="cost", y="n_cuisines", z=TARGET, color="band_label", category_orders={"band_label": BANDS}, color_discrete_sequence=PALETTE, hover_name="title", title="3D exploration: cost, cuisine variety and historical rating")
    chart.update_traces(marker_size=4)
    chart.update_layout(template="classic_clean", height=720)
    chart.write_html(html_dir / "a4_cost_cuisine_rating_3d.html", include_plotlyjs=True, full_html=True)


def write_model_outputs(split, reg_searches, reg_cv, reg_winner, class_searches, class_cv, class_winner, model_seed, figure_dir, table_dir, model_dir, examples_dir):
    """Evaluate models and write the existing modelling, PCA and explanation outputs."""
    reg_predictions = {name: search.predict(split["X_test"]) for name, search in reg_searches.items()}
    reg_rows = []
    for name, pred in reg_predictions.items():
        mse = mean_squared_error(split["y_test"], pred)
        reg_rows.append({"model": name, "MSE": mse, "RMSE": np.sqrt(mse), "R2": r2_score(split["y_test"], pred)})
    reg_test = pd.DataFrame(reg_rows).set_index("model")
    reg_cv.to_csv(table_dir / "a6_regression_cv_metrics.csv")
    reg_test.to_csv(table_dir / "a6_regression_test_metrics.csv")
    gd = reg_searches["NumPy gradient descent"].best_estimator_.named_steps["model"]
    plt.figure(figsize=(8, 4)); plt.plot(gd.loss_history_); plt.xlabel("Full-batch iteration"); plt.ylabel("Training MSE"); plt.title("NumPy gradient descent: loss at every iteration"); save_plot(figure_dir, "a6_gradient_descent_loss.png")
    final_reg = reg_searches[reg_winner].best_estimator_
    pred = reg_predictions[reg_winner]
    test_predictions = pd.DataFrame(
        {
            "record_id": split["rated"].iloc[split["test_idx"]]["record_id"].to_numpy(),
            "actual_rating": split["y_test"].to_numpy(),
            "predicted_rating": pred,
        }
    )
    test_predictions["absolute_error"] = (
        test_predictions["actual_rating"] - test_predictions["predicted_rating"]
    ).abs()
    test_predictions.to_csv(table_dir / "a6_test_predictions.csv", index=False)
    console_predictions = test_predictions.head(10).copy()
    print("\nHeld-out test ratings: actual versus predicted")
    print(
        console_predictions.assign(
            actual_rating=console_predictions["actual_rating"].round(3),
            predicted_rating=console_predictions["predicted_rating"].round(3),
            absolute_error=console_predictions["absolute_error"].round(3),
        ).to_string(index=False)
    )
    residual = split["y_test"].to_numpy() - pred
    fig, axes = plt.subplots(1, 2, figsize=(12, 4)); axes[0].scatter(split["y_test"], pred, alpha=0.45, s=20); axes[0].plot([1.8, 4.9], [1.8, 4.9], "r--"); axes[0].set(xlabel="Observed rating", ylabel="Predicted rating", title=f"Observed vs predicted: {reg_winner}"); axes[1].scatter(pred, residual, alpha=0.45, s=20); axes[1].axhline(0, color="red", linestyle="--"); axes[1].set(xlabel="Predicted rating", ylabel="Observed − predicted", title="Residual diagnostic"); save_plot(figure_dir, "a6_residuals.png")

    class_predictions = {name: search.predict(split["X_test"]) for name, search in class_searches.items()}
    class_rows = []
    for name, pred in class_predictions.items():
        class_rows.append({"model": name, "accuracy": accuracy_score(split["yc_test"], pred), "precision": precision_score(split["yc_test"], pred, zero_division=0), "recall": recall_score(split["yc_test"], pred, zero_division=0), "F1": f1_score(split["yc_test"], pred, zero_division=0), "macro_F1": f1_score(split["yc_test"], pred, average="macro", zero_division=0)})
    class_test = pd.DataFrame(class_rows).set_index("model")
    class_cv.to_csv(table_dir / "a7_classification_cv_metrics.csv")
    class_test.to_csv(table_dir / "a7_classification_test_metrics.csv")
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    for axis, (name, pred) in zip(axes.flat, class_predictions.items()):
        ConfusionMatrixDisplay(confusion_matrix(split["yc_test"], pred, labels=[0, 1]), display_labels=["Below 3.5", "3.5+"]).plot(ax=axis, cmap="Blues", colorbar=False)
        axis.set_title(name)
    for axis in axes.flat[len(class_predictions):]: axis.axis("off")
    save_plot(figure_dir, "a7_confusion_matrices.png")

    pca_prepare = Pipeline([("prepare", clone(build_preprocessor())), ("scale", StandardScaler())])
    z_train = pca_prepare.fit_transform(split["X_train"], split["y_train"])
    pca_full = PCA(svd_solver="full").fit(z_train)
    cumulative = np.cumsum(pca_full.explained_variance_ratio_)
    n90 = int(np.searchsorted(cumulative, 0.90) + 1)
    variance = pd.DataFrame({"component": np.arange(1, len(cumulative) + 1), "variance_ratio": pca_full.explained_variance_ratio_, "cumulative": cumulative})
    variance.to_csv(table_dir / "a8_pca_variance.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4)); axes[0].plot(variance.component, variance.variance_ratio); axes[0].set(xlabel="Component", ylabel="Explained variance ratio", title="PCA scree plot (all components)"); axes[1].plot(variance.component, cumulative); axes[1].axhline(0.90, color="red", linestyle="--"); axes[1].axvline(n90, color="grey", linestyle=":"); axes[1].set(xlabel="Number of components", ylabel="Cumulative explained variance", title=f"90% variance: {n90} components"); save_plot(figure_dir, "a8_explained_variance.png")
    projection = pca_full.transform(z_train)
    plot_pca = pd.DataFrame({"PC1": projection[:, 0], "PC2": projection[:, 1], "rating_band": rating_band_labels(split["y_train"]).astype(str).to_numpy()})
    plt.figure(figsize=(8, 6)); sns.scatterplot(data=plot_pca, x="PC1", y="PC2", hue="rating_band", hue_order=BANDS, alpha=0.55, s=22); plt.title("Training listings: PCA coloured by historical rating band"); save_plot(figure_dir, "a8_pca_projection.png")
    ridge_model = clone(reg_searches["Ridge"].best_estimator_.named_steps["model"])
    pca_rows = []
    for label, use_pca in [("Ridge without PCA", False), ("Ridge with 90% PCA", True)]:
        scores = cross_validate(make_model_pipeline(clone(ridge_model), use_pca=use_pca), split["X_train"], split["y_train"], cv=split["folds"], scoring="neg_root_mean_squared_error", return_train_score=True)
        pca_rows.append({"pipeline": label, "train_RMSE": -scores["train_score"].mean(), "CV_RMSE": -scores["test_score"].mean(), "CV_SD": scores["test_score"].std()})
    pd.DataFrame(pca_rows).set_index("pipeline").to_csv(table_dir / "a8_pca_comparison.csv")

    tree_names = ["Random forest", "Gradient boosting"]
    explain_name = reg_winner if reg_winner in tree_names else min(tree_names, key=lambda name: reg_cv.loc[name, "CV_RMSE"])
    explain_model = reg_searches[explain_name].best_estimator_
    importance = permutation_importance(explain_model, split["X_test"], split["y_test"], scoring="neg_root_mean_squared_error", n_repeats=10, random_state=model_seed, n_jobs=1)
    importance_table = pd.DataFrame({"feature": FEATURE_COLUMNS, "RMSE_increase_mean": importance.importances_mean, "SD": importance.importances_std}).set_index("feature").sort_values("RMSE_increase_mean", ascending=False)
    importance_table.to_csv(table_dir / "a9_regression_permutation_importance.csv")
    ordered = importance_table.sort_values("RMSE_increase_mean"); ordered.RMSE_increase_mean.plot.barh(xerr=ordered.SD, figsize=(8, 5), color=PALETTE[0]); plt.xlabel("Increase in test RMSE after permutation (± shuffle SD)"); plt.title(f"Original-feature importance: {explain_name}"); save_plot(figure_dir, "a9_regression_importance.png")
    prepared = explain_model.named_steps["prepare"].transform(split["X_test"]); z_test = explain_model.named_steps["scale"].transform(prepared); feature_names = explain_model.named_steps["prepare"].get_feature_names_out(); z_frame = pd.DataFrame(z_test, columns=feature_names, index=split["X_test"].index)
    explanation = shap.TreeExplainer(explain_model.named_steps["model"])(z_frame, check_additivity=True)
    shap.summary_plot(explanation.values, z_frame, max_display=20, show=False); plt.title(f"Full test-set SHAP summary: {explain_name}"); save_plot(figure_dir, "a9_shap_summary.png")
    shap_rank = pd.DataFrame({"feature": feature_names, "mean_abs_SHAP": np.abs(explanation.values).mean(axis=0)}).sort_values("mean_abs_SHAP", ascending=False); shap_rank.to_csv(table_dir / "a9_shap_ranking.csv", index=False)
    shap.plots.waterfall(explanation[0], max_display=12, show=False); save_plot(figure_dir, "a9_shap_waterfall.png")
    final_clf = class_searches[class_winner].best_estimator_
    class_importance = permutation_importance(final_clf, split["X_test"], split["yc_test"], scoring="f1_macro", n_repeats=10, random_state=model_seed, n_jobs=1)
    class_table = pd.DataFrame({"feature": FEATURE_COLUMNS, "macro_F1_decrease": class_importance.importances_mean, "SD": class_importance.importances_std}).set_index("feature").sort_values("macro_F1_decrease", ascending=False); class_table.to_csv(table_dir / "a9_classification_permutation_importance.csv")
    ordered = class_table.sort_values("macro_F1_decrease"); ordered.macro_F1_decrease.plot.barh(xerr=ordered.SD, figsize=(8, 5), color=PALETTE[2]); plt.xlabel("Decrease in test macro-F1 after permutation (± shuffle SD)"); plt.title(f"Classification input importance: {class_winner}"); save_plot(figure_dir, "a9_classification_importance.png")

    model_path = model_dir / "gradient_boosting_regression_pipeline.joblib"
    joblib.dump(final_reg, model_path)
    metadata = {"model": reg_winner, "selected_parameters": {key: str(value) for key, value in reg_searches[reg_winner].best_params_.items()}, "model_seed": int(model_seed), "required_input_columns": FEATURE_COLUMNS, "test_metrics": {key: float(value) for key, value in reg_test.loc[reg_winner].items()}, "packages": {name: package_metadata.version(name) for name in ["numpy", "pandas", "scikit-learn", "joblib"]}}
    (model_dir / "gradient_boosting_regression_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    test_record_ids = split["rated"].iloc[split["test_idx"]]["record_id"].to_numpy()
    write_prediction_examples(split["X_test"], split["y_test"], test_record_ids, final_reg, examples_dir)
    return reg_test, class_test, reg_winner, class_winner, model_path


def build_parser():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-data", type=Path, default=root / "data/raw/zomato_rating_ml.csv")
    parser.add_argument("--geojson", type=Path, default=root / "data/raw/sydney.geojson")
    parser.add_argument("--allocation-dir", type=Path, default=root / "data/allocated")
    parser.add_argument("--output-dir", type=Path, default=root / "outputs")
    parser.add_argument("--model-dir", type=Path, default=root / "models")
    parser.add_argument("--examples-dir", type=Path, default=root / "examples")
    parser.add_argument("--student-id", default="3170205")
    return parser


def main():
    configure_style()
    args = build_parser().parse_args()
    if str(args.student_id) != "3170205":
        raise ValueError("This Part A allocation is for student ID 3170205 only.")
    for path in [args.output_dir, args.model_dir, args.examples_dir]:
        path.mkdir(parents=True, exist_ok=True)
    figure_dir = args.output_dir / "figures"; table_dir = args.output_dir / "tables"; html_dir = args.output_dir / "html"
    for path in [figure_dir, table_dir, html_dir]: path.mkdir(parents=True, exist_ok=True)
    part_a_dir = Path(__file__).resolve().parents[1]
    dataset_path, manifest = ensure_verified_allocation(part_a_dir, args.student_id, args.raw_data, args.geojson, args.allocation_dir)
    df = pd.read_csv(dataset_path)
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    allocation_check = pd.DataFrame({"Expected": [60, 1286, 547, 145, 15, 947], "Observed": [int((rating_band_labels(df[TARGET]) == label).sum()) for label in BANDS] + [int(df[TARGET].isna().sum())]}, index=BANDS + ["No rating"])
    allocation_check.to_csv(table_dir / "a1_allocation_check.csv")
    eda, sub_counts, cuisine_counts, venue_counts = write_eda_outputs(df, args.output_dir, figure_dir, table_dir)
    review, suburbs, joined_geo, matched, spatial_counts, multiple = make_coordinate_review(df, gpd.read_file(args.geojson))
    invalid_cost = df.cost.notna() & (df.cost <= 0)
    analysis = df.copy(); analysis.loc[invalid_cost, "cost"] = np.nan
    trusted = (
        review.set_index("record_id").decision.reindex(df.record_id).eq("retain").to_numpy()
        & df.lat.notna().to_numpy()
        & df.lng.notna().to_numpy()
    )
    analysis.loc[~trusted, ["lat", "lng"]] = np.nan
    analysis.to_csv(args.output_dir / "cleaned_analysis.csv", index=False)
    analysis["cuisine_labels"] = analysis.cuisine.map(parse_labels)
    analysis["n_cuisines"] = analysis.cuisine_labels.map(lambda values: len([value for value in values if value != "__MISSING__"]))
    write_map_outputs(df, analysis, review, suburbs, joined_geo, matched, figure_dir, table_dir, html_dir)
    write_interactive_outputs(eda, cuisine_counts, html_dir)
    split = prepare_model_split(analysis, TARGET, manifest["model_seed"])
    split_record = split["rated"][["record_id"]].copy(); split_record["split"] = np.where(np.isin(np.arange(len(split["rated"])), split["train_idx"]), "train", "test"); split_record.to_csv(table_dir / "a5_split_record_ids.csv", index=False)
    reg_searches, reg_cv, reg_winner = fit_regression_models(split, manifest["model_seed"])
    class_searches, class_cv, class_winner = fit_classification_models(split, manifest["model_seed"])
    reg_test, class_test, reg_winner, class_winner, model_path = write_model_outputs(split, reg_searches, reg_cv, reg_winner, class_searches, class_cv, class_winner, manifest["model_seed"], figure_dir, table_dir, args.model_dir, args.examples_dir)
    print(f"Allocated rows: {len(df)} | Rated rows: {len(split['rated'])} | Model seed: {manifest['model_seed']}")
    print(f"Regression selected by CV: {reg_winner}; test RMSE={reg_test.loc[reg_winner, 'RMSE']:.10f}; R2={reg_test.loc[reg_winner, 'R2']:.10f}")
    print(f"Classification selected by CV: {class_winner}; test macro-F1={class_test.loc[class_winner, 'macro_F1']:.10f}")
    print(f"Saved outputs: {args.output_dir}")
    print(f"Saved model: {model_path}")
    print(f"Saved examples: {args.examples_dir}")


if __name__ == "__main__":
    main()
