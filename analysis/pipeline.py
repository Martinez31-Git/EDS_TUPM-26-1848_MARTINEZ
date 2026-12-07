import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import plot
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "wdbc.csv"
OUTPUT_DIR = ROOT / "instance" / "research_outputs"
RANDOM_STATE = 2026
N_SPLITS = 5
N_BINS = 10
MODEL_FACTORIES = {
    "Logistic regression": lambda: make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
    ),
    "Random forest": lambda: RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
        n_jobs=1,
    ),
}


def load_dataset(path=DATA_PATH):
    data = pd.read_csv(path)
    data = data.dropna(axis=1, how="all")
    data = data.loc[:, ~data.columns.str.startswith("Unnamed:")]
    required = {"id", "diagnosis"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing))}")

    feature_columns = [column for column in data.columns if column not in required]
    if not feature_columns:
        raise ValueError("Dataset contains no predictor columns.")
    if data["id"].isna().any() or data["id"].duplicated().any():
        raise ValueError("Dataset sample IDs must be present and unique.")
    if data["diagnosis"].isna().any() or not set(data["diagnosis"].unique()).issubset({"B", "M"}):
        raise ValueError("Diagnosis must contain only non-missing B/M labels.")

    features = data[feature_columns].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Predictor values must be finite and complete.")

    labels = data["diagnosis"].map({"B": 0, "M": 1}).astype(int)
    return data, features, labels


def cross_validated_predictions(features, labels, sample_ids):
    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    fold_assignments = np.zeros(len(labels), dtype=int)

    for fold_number, (train_indices, test_indices) in enumerate(
        splitter.split(features, labels), start=1
    ):
        fold_assignments[test_indices] = fold_number
        for model_name, model_factory in MODEL_FACTORIES.items():
            estimator = clone(model_factory())
            estimator.fit(features.iloc[train_indices], labels.iloc[train_indices])
            malignant_index = list(estimator.classes_).index(1)
            probabilities = estimator.predict_proba(features.iloc[test_indices])[:, malignant_index]
            for row_index, probability in zip(test_indices, probabilities):
                rows.append(
                    {
                        "sample_id": sample_ids.iloc[row_index],
                        "model": model_name,
                        "fold": fold_number,
                        "p_malignant": float(probability),
                        "y_malignant": int(labels.iloc[row_index]),
                    }
                )

    predictions = pd.DataFrame(rows)
    predictions["predicted_label"] = (predictions["p_malignant"] >= 0.5).astype(int)
    return predictions, fold_assignments


def calibration_table(predictions, bin_count=N_BINS):
    edges = np.linspace(0.0, 1.0, bin_count + 1)
    bin_indices = np.minimum(
        np.digitize(predictions["p_malignant"], edges[1:-1], right=False),
        bin_count - 1,
    )
    labeled = predictions.assign(bin_index=bin_indices)
    records = []
    for (model, bin_index), group in labeled.groupby(["model", "bin_index"], sort=True):
        records.append(
            {
                "model": model,
                "bin_index": int(bin_index),
                "bin_lower": float(edges[bin_index]),
                "bin_upper": float(edges[bin_index + 1]),
                "mean_predicted_probability": float(group["p_malignant"].mean()),
                "observed_malignant_rate": float(group["y_malignant"].mean()),
                "count": int(len(group)),
            }
        )
    return pd.DataFrame(records)


def expected_calibration_error(predictions, bins):
    grouped = bins[bins["model"] == predictions["model"].iloc[0]]
    weighted_gap = (
        grouped["count"]
        * (grouped["observed_malignant_rate"] - grouped["mean_predicted_probability"]).abs()
    ).sum()
    return float(weighted_gap / len(predictions))


def metric_records(predictions, calibration_bins):
    metrics = []
    for model_name, group in predictions.groupby("model", sort=False):
        metrics.append(
            {
                "model": model_name,
                "n_samples": int(len(group)),
                "brier_score": float(brier_score_loss(group["y_malignant"], group["p_malignant"])),
                "expected_calibration_error": expected_calibration_error(group, calibration_bins),
                "roc_auc": float(roc_auc_score(group["y_malignant"], group["p_malignant"])),
                "log_loss": float(log_loss(group["y_malignant"], group["p_malignant"], labels=[0, 1])),
                "accuracy_at_0_5": float(
                    accuracy_score(group["y_malignant"], group["predicted_label"])
                ),
            }
        )
    return metrics


def feature_summary(features, labels):
    summary = features.describe().T
    summary["skewness"] = features.skew()
    summary["iqr"] = summary["75%"] - summary["25%"]
    outlier_counts = {}
    for feature in features.columns:
        lower = summary.loc[feature, "25%"] - 1.5 * summary.loc[feature, "iqr"]
        upper = summary.loc[feature, "75%"] + 1.5 * summary.loc[feature, "iqr"]
        outlier_counts[feature] = int(((features[feature] < lower) | (features[feature] > upper)).sum())
    summary["tukey_outlier_count"] = pd.Series(outlier_counts)
    summary["correlation_with_malignant_label"] = features.corrwith(labels)
    summary.index.name = "feature"
    return summary.reset_index()


def save_static_charts(predictions, bins, metrics, output_dir):
    model_names = [metric["model"] for metric in metrics]
    colors = ["#1d6f8a", "#c45b26"]

    fig, (axis, count_axis) = plt.subplots(
        2,
        1,
        figsize=(8, 8),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )
    axis.plot([0, 1], [0, 1], linestyle="--", color="#6b7280", label="Perfect calibration")
    bin_centers = np.arange(N_BINS) * (1.0 / N_BINS) + (0.5 / N_BINS)
    bar_width = 0.035
    for model_index, (model_name, color) in enumerate(zip(model_names, colors)):
        model_bins = bins[bins["model"] == model_name]
        axis.plot(
            model_bins["mean_predicted_probability"],
            model_bins["observed_malignant_rate"],
            marker="o",
            linewidth=2,
            color=color,
            label=model_name,
        )
        counts = model_bins.set_index("bin_index")["count"].reindex(range(N_BINS), fill_value=0)
        count_axis.bar(
            bin_centers + (model_index - 0.5) * bar_width,
            counts,
            width=bar_width,
            color=color,
            label=model_name,
        )
    axis.set(xlim=(0, 1), ylim=(0, 1), ylabel="Observed malignant rate",
             title="Out-of-fold confidence calibration")
    axis.grid(alpha=0.25)
    axis.legend(loc="upper left")
    count_axis.set(
        xlim=(0, 1),
        xlabel="Predicted-probability bin (equal-width bins on [0, 1])",
        ylabel="Bin count",
    )
    count_axis.set_xticks(bin_centers, [f"{index / N_BINS:.1f}–{(index + 1) / N_BINS:.1f}"
                                        for index in range(N_BINS)], rotation=30, ha="right")
    count_axis.grid(axis="y", alpha=0.2)
    count_axis.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(output_dir / "calibration_curve.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(model_names), figsize=(11, 4.5), sharex=True, sharey=True)
    for axis, model_name, color in zip(axes, model_names, colors):
        group = predictions[predictions["model"] == model_name]
        for outcome, label, fill in [(0, "Benign", "#4b9b75"), (1, "Malignant", color)]:
            values = group.loc[group["y_malignant"] == outcome, "p_malignant"]
            axis.hist(values, bins=np.linspace(0, 1, 21), alpha=0.65, label=label, color=fill)
        axis.set(title=model_name, xlabel="Predicted probability of malignancy")
        axis.grid(axis="y", alpha=0.2)
        axis.legend()
    axes[0].set_ylabel("Out-of-fold sample count")
    fig.suptitle("Predicted probability distributions by observed outcome")
    fig.tight_layout()
    fig.savefig(output_dir / "probability_distribution.png", dpi=180)
    plt.close(fig)

    metric_names = ["expected_calibration_error", "brier_score"]
    labels = ["ECE (10 equal-width bins)", "Brier score"]
    x = np.arange(len(metric_names))
    width = 0.34
    fig, axis = plt.subplots(figsize=(8, 5))
    for model_index, (model_name, color) in enumerate(zip(model_names, colors)):
        values = [next(item[key] for item in metrics if item["model"] == model_name)
                  for key in metric_names]
        bars = axis.bar(x + (model_index - 0.5) * width, values, width, label=model_name, color=color)
        axis.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    axis.set_xticks(x, labels)
    axis.set_ylabel("Score (lower is better)")
    axis.set_title("Calibration and probability error by model")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "calibration_metrics.png", dpi=180)
    plt.close(fig)


def add_animation_controls(figure, frame_names):
    figure.update_layout(
        updatemenus=[
            {
                "type": "buttons",
                "showactive": False,
                "buttons": [
                    {
                        "label": "Play",
                        "method": "animate",
                        "args": [None, {"frame": {"duration": 650, "redraw": True},
                                        "transition": {"duration": 250}, "fromcurrent": True}],
                    },
                    {
                        "label": "Pause",
                        "method": "animate",
                        "args": [[None], {"frame": {"duration": 0, "redraw": False},
                                          "mode": "immediate", "transition": {"duration": 0}}],
                    },
                ],
            }
        ],
        sliders=[
            {
                "steps": [
                    {
                        "label": name,
                        "method": "animate",
                        "args": [[name], {"mode": "immediate", "frame": {"duration": 0, "redraw": True},
                                          "transition": {"duration": 0}}],
                    }
                    for name in frame_names
                ]
            }
        ],
    )


def save_animations(predictions, bins, output_dir):
    model_names = list(MODEL_FACTORIES)
    colors = ["#1d6f8a", "#c45b26"]
    frame_names = [f"Through bin {index + 1}" for index in range(N_BINS)]
    initial_data = []
    for model_name, color in zip(model_names, colors):
        first_bin = bins[(bins["model"] == model_name) & (bins["bin_index"] == 0)]
        initial_data.append(
            go.Scatter(
                x=first_bin["mean_predicted_probability"],
                y=first_bin["observed_malignant_rate"],
                mode="lines+markers",
                name=model_name,
                line={"color": color},
                customdata=first_bin[["count"]],
                hovertemplate="Predicted %{x:.2f}<br>Observed %{y:.2f}<br>n=%{customdata[0]}<extra></extra>",
            )
        )
    reliability = go.Figure(
        data=initial_data,
        layout=go.Layout(
            title="Calibration curve revealed across probability bins",
            xaxis={"title": "Mean predicted probability", "range": [0, 1]},
            yaxis={"title": "Observed malignant rate", "range": [0, 1]},
            shapes=[{"type": "line", "x0": 0, "y0": 0, "x1": 1, "y1": 1,
                     "line": {"dash": "dash", "color": "#6b7280"}}],
            legend={"orientation": "h"},
        ),
        frames=[],
    )
    reliability.frames = [
        go.Frame(
            name=frame_name,
            data=[
                go.Scatter(
                    x=(subset := bins[(bins["model"] == model_name) & (bins["bin_index"] <= frame_index)])
                    ["mean_predicted_probability"],
                    y=subset["observed_malignant_rate"],
                    mode="lines+markers",
                    name=model_name,
                    line={"color": color},
                    customdata=subset[["count"]],
                    hovertemplate="Predicted %{x:.2f}<br>Observed %{y:.2f}<br>n=%{customdata[0]}<extra></extra>",
                )
                for model_name, color in zip(model_names, colors)
            ],
            traces=[0, 1],
        )
        for frame_index, frame_name in enumerate(frame_names)
    ]
    add_animation_controls(reliability, frame_names)
    reliability.write_html(output_dir / "reliability_animation.html", include_plotlyjs=True, full_html=True)

    fold_names = [f"Fold {index}" for index in range(1, N_SPLITS + 1)]
    fold_frames = []
    for fold in range(1, N_SPLITS + 1):
        frame_data = []
        for model_name, color in zip(model_names, colors):
            fold_predictions = predictions[
                (predictions["fold"] == fold) & (predictions["model"] == model_name)
            ]
            fold_bins = calibration_table(fold_predictions, bin_count=5)
            frame_data.append(
                go.Scatter(
                    x=fold_bins["mean_predicted_probability"],
                    y=fold_bins["observed_malignant_rate"],
                    mode="lines+markers",
                    name=model_name,
                    line={"color": color},
                    customdata=fold_bins[["count"]],
                    hovertemplate="Predicted %{x:.2f}<br>Observed %{y:.2f}<br>n=%{customdata[0]}<extra></extra>",
                )
            )
        fold_frames.append(go.Frame(name=f"Fold {fold}", data=frame_data, traces=[0, 1]))

    first_fold_data = fold_frames[0].data
    fold_figure = go.Figure(
        data=first_fold_data,
        layout=go.Layout(
            title="Reliability by held-out cross-validation fold",
            xaxis={"title": "Mean predicted probability", "range": [0, 1]},
            yaxis={"title": "Observed malignant rate", "range": [0, 1]},
            shapes=[{"type": "line", "x0": 0, "y0": 0, "x1": 1, "y1": 1,
                     "line": {"dash": "dash", "color": "#6b7280"}}],
            legend={"orientation": "h"},
        ),
        frames=fold_frames,
    )
    add_animation_controls(fold_figure, fold_names)
    fold_figure.write_html(output_dir / "fold_animation.html", include_plotlyjs=True, full_html=True)


def run_pipeline():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. See README.md for provenance and setup."
        )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    source_data, features, labels = load_dataset()
    predictions, _ = cross_validated_predictions(features, labels, source_data["id"])
    bins = calibration_table(predictions)
    metrics = metric_records(predictions, bins)
    stats = feature_summary(features, labels)

    predictions.to_csv(OUTPUT_DIR / "predictions.csv", index=False)
    bins.to_csv(OUTPUT_DIR / "calibration_bins.csv", index=False)
    stats.to_csv(OUTPUT_DIR / "feature_summary.csv", index=False)

    fold_metric_rows = []
    for (fold, model), group in predictions.groupby(["fold", "model"], sort=True):
        fold_bins = calibration_table(group, bin_count=N_BINS)
        fold_metric_rows.append(
            {
                "fold": int(fold),
                "model": model,
                "n_samples": int(len(group)),
                "brier_score": float(brier_score_loss(group["y_malignant"], group["p_malignant"])),
                "expected_calibration_error": expected_calibration_error(group, fold_bins),
                "roc_auc": float(roc_auc_score(group["y_malignant"], group["p_malignant"])),
            }
        )
    pd.DataFrame(fold_metric_rows).to_csv(OUTPUT_DIR / "fold_metrics.csv", index=False)

    class_counts = source_data["diagnosis"].value_counts()
    top_correlations = (
        stats.assign(abs_correlation=stats["correlation_with_malignant_label"].abs())
        .sort_values("abs_correlation", ascending=False)
        .head(5)
    )
    top_feature_summaries = (
        stats.assign(abs_correlation=stats["correlation_with_malignant_label"].abs())
        .sort_values("abs_correlation", ascending=False)
        .head(3)
    )
    summary = {
        "dataset": {
            "name": "Breast Cancer Wisconsin (Diagnostic) Data Set",
            "source": "Kaggle, uciml/breast-cancer-wisconsin-data, version 2",
            "license": "CC BY-NC-SA 4.0",
            "samples": int(len(source_data)),
            "feature_count": int(features.shape[1]),
            "class_counts": {"benign": int(class_counts["B"]), "malignant": int(class_counts["M"])},
            "positive_outcome": "malignant (diagnosis M)",
        },
        "method": {
            "validation": f"{N_SPLITS}-fold stratified cross-validation",
            "random_state": RANDOM_STATE,
            "probability_definition": "Each value is the held-out model's predicted probability of diagnosis M.",
            "binning": f"{N_BINS} equal-width bins over [0, 1]; empty bins omitted and counts shown.",
            "metrics": {
                "brier_score": "Mean squared error between p_malignant and the binary outcome; lower is better.",
                "expected_calibration_error": "Count-weighted absolute gap between bin observed rate and mean predicted probability.",
                "roc_auc": "Area under the ROC curve; discrimination metric, not a calibration metric.",
            },
        },
        "models": metrics,
        "calibration_bins": [
            {
                "model": row["model"],
                "bin_index": int(row["bin_index"]),
                "bin_lower": float(row["bin_lower"]),
                "bin_upper": float(row["bin_upper"]),
                "mean_predicted_probability": float(row["mean_predicted_probability"]),
                "observed_malignant_rate": float(row["observed_malignant_rate"]),
                "count": int(row["count"]),
            }
            for row in bins.to_dict(orient="records")
        ],
        "analysis": {
            "mean_feature_skewness": float(stats["skewness"].mean()),
            "feature_count_with_tukey_outliers": int((stats["tukey_outlier_count"] > 0).sum()),
            "top_feature_correlations": [
                {
                    "feature": row.feature,
                    "correlation_with_malignant_label": float(row.correlation_with_malignant_label),
                }
                for row in top_correlations.itertuples()
            ],
            "top_feature_descriptives": [
                {
                    "feature": row["feature"],
                    "mean": float(row["mean"]),
                    "standard_deviation": float(row["std"]),
                    "median": float(row["50%"]),
                    "iqr": float(row["iqr"]),
                    "skewness": float(row["skewness"]),
                    "tukey_outlier_count": int(row["tukey_outlier_count"]),
                    "correlation_with_malignant_label": float(row["correlation_with_malignant_label"]),
                }
                for row in top_feature_summaries.to_dict(orient="records")
            ],
        },
        "approval_status": "Dataset proposal; instructor approval not confirmed.",
    }
    with (OUTPUT_DIR / "metrics.json").open("w", encoding="utf-8") as metrics_file:
        json.dump(summary, metrics_file, indent=2, allow_nan=False)

    save_static_charts(predictions, bins, metrics, OUTPUT_DIR)
    save_animations(predictions, bins, OUTPUT_DIR)
    print(f"Analysis complete: {len(predictions)} out-of-fold predictions saved to {OUTPUT_DIR}")
    for result in metrics:
        print(
            f"{result['model']}: Brier={result['brier_score']:.4f}, "
            f"ECE={result['expected_calibration_error']:.4f}, "
            f"ROC-AUC={result['roc_auc']:.4f}"
        )
    return summary


if __name__ == "__main__":
    run_pipeline()
