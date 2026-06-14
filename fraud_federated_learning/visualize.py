from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve


PLOT_METRICS = ["recall", "f1", "pr_auc"]
OCEAN_BREEZE = {
    "mint": "#BFDFD2",
    "teal": "#51999F",
    "blue_teal": "#4198AC",
    "light_cyan": "#7BC0CD",
    "sand": "#DBC892",
    "light_orange": "#ECB66C",
    "orange": "#EA9E58",
    "coral": "#ED8D5A",
}
METHOD_STYLE = {
    "FA-FedAvg": {"color": OCEAN_BREEZE["blue_teal"], "marker": "o", "label": "FCFA"},
    "FedAvg": {"color": OCEAN_BREEZE["coral"], "marker": "s", "label": "FedAvg"},
}


def _metric_title(metric: str) -> str:
    return metric.upper() if metric != "pr_auc" else "PR-AUC"


def _set_paper_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "#FBFCFC",
        }
    )


def _annotate_points(axis, x_values, y_values) -> None:
    for x_value, y_value in zip(x_values, y_values):
        axis.annotate(
            f"{y_value:.3f}",
            (x_value, y_value),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=8,
            color="#333333",
        )


def _score_ylim(df: pd.DataFrame) -> tuple[float, float]:
    values = df[PLOT_METRICS].to_numpy().ravel()
    lower = max(0.0, float(values.min()) - 0.08)
    upper = min(1.0, float(values.max()) + 0.06)
    return lower, upper


def _paired_method_groups(df: pd.DataFrame, x_column: str, metric: str) -> pd.DataFrame:
    pivot = df.pivot(index=x_column, columns="method", values=metric).reset_index()
    if not {"FA-FedAvg", "FedAvg"}.issubset(pivot.columns):
        return pd.DataFrame()
    pivot["improvement"] = pivot["FA-FedAvg"] - pivot["FedAvg"]
    return pivot.sort_values(x_column)


def _plot_metric_panel(axis, df: pd.DataFrame, x_column: str, metric: str, x_label: str) -> None:
    paired = _paired_method_groups(df, x_column, metric)
    if paired.empty:
        return

    x_values = paired[x_column].to_numpy()
    fa_values = paired["FA-FedAvg"].to_numpy()
    fed_values = paired["FedAvg"].to_numpy()

    axis.fill_between(
        x_values,
        fa_values,
        fed_values,
        where=fa_values >= fed_values,
        interpolate=True,
        color=OCEAN_BREEZE["mint"],
        alpha=0.65,
        label="FCFA gain" if metric == PLOT_METRICS[0] else None,
    )
    axis.fill_between(
        x_values,
        fa_values,
        fed_values,
        where=fa_values < fed_values,
        interpolate=True,
        color=OCEAN_BREEZE["light_orange"],
        alpha=0.45,
        label="FedAvg advantage" if metric == PLOT_METRICS[0] else None,
    )

    for method in ["FA-FedAvg", "FedAvg"]:
        style = METHOD_STYLE[method]
        values = paired[method].to_numpy()
        axis.plot(
            x_values,
            values,
            marker=style["marker"],
            color=style["color"],
            linewidth=2.7,
            markersize=7,
            label=style["label"] if metric == PLOT_METRICS[0] else None,
        )
        _annotate_points(axis, x_values, values)

    axis.set_title(_metric_title(metric), fontweight="bold")
    axis.set_xlabel(x_label)
    axis.grid(True, axis="y", alpha=0.22)
    axis.set_xticks(x_values)


def _plot_compact_improvement_axis(axis, df: pd.DataFrame, x_column: str, x_label: str) -> None:
    diff_rows = []
    for metric in PLOT_METRICS:
        paired = _paired_method_groups(df, x_column, metric)
        if paired.empty:
            continue
        for _, row in paired.iterrows():
            diff_rows.append(
                {
                    x_column: row[x_column],
                    "metric": _metric_title(metric),
                    "improvement": row["improvement"],
                }
            )
    if not diff_rows:
        return

    diff_df = pd.DataFrame(diff_rows)
    x_values = list(sorted(diff_df[x_column].unique()))
    metric_names = [_metric_title(metric) for metric in PLOT_METRICS]
    width = 0.22
    positions = list(range(len(x_values)))
    offsets = {
        metric_names[0]: -width,
        metric_names[1]: 0,
        metric_names[2]: width,
    }
    colors = {
        metric_names[0]: OCEAN_BREEZE["blue_teal"],
        metric_names[1]: OCEAN_BREEZE["teal"],
        metric_names[2]: OCEAN_BREEZE["orange"],
    }

    for metric_name in metric_names:
        group = diff_df[diff_df["metric"] == metric_name]
        values = [
            group[group[x_column] == x_value]["improvement"].iloc[0]
            for x_value in x_values
        ]
        bar_positions = [position + offsets[metric_name] for position in positions]
        bars = axis.bar(
            bar_positions,
            values,
            width=width,
            label=metric_name,
            color=colors[metric_name],
            alpha=0.9,
        )
        for bar, value in zip(bars, values):
            va = "bottom" if value >= 0 else "top"
            offset = 0.004 if value >= 0 else -0.004
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value + offset,
                f"{value:+.3f}",
                ha="center",
                va=va,
                fontsize=7,
            )

    axis.axhline(0, color="#424242", linewidth=1.0)
    axis.set_title("FCFA - FedAvg", fontweight="bold")
    axis.set_xlabel(x_label)
    axis.set_ylabel("Score difference")
    axis.set_xticks(positions, labels=[str(value) for value in x_values])
    axis.grid(True, axis="y", alpha=0.22)
    axis.legend(frameon=False, fontsize=7, loc="best")


def plot_training_curves(history_df: pd.DataFrame, output_path: str | Path) -> None:
    if history_df.empty:
        return

    fig, axes = plt.subplots(1, len(PLOT_METRICS), figsize=(15, 4), sharex=True)

    for axis, metric in zip(axes, PLOT_METRICS):
        for method, group in history_df.groupby("method"):
            group = group.sort_values("round")
            axis.plot(group["round"], group[metric], marker="o", linewidth=1.8, label=method)
        axis.set_title(_metric_title(metric))
        axis.set_xlabel("Round")
        axis.set_ylabel(metric)
        axis.grid(True, alpha=0.25)

    axes[-1].legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_main_metric_bars(metrics_df: pd.DataFrame, output_path: str | Path) -> None:
    if metrics_df.empty:
        return

    fig, axes = plt.subplots(1, len(PLOT_METRICS), figsize=(16, 4.8), sharey=True)
    colors = ["#4C78A8" if method != "FA-FedAvg" else "#F58518" for method in metrics_df["method"]]

    for axis, metric in zip(axes, PLOT_METRICS):
        axis.bar(metrics_df["method"], metrics_df[metric], color=colors)
        axis.set_title(_metric_title(metric))
        axis.set_ylim(0, 1)
        axis.grid(axis="y", alpha=0.25)
        axis.tick_params(axis="x", rotation=35, labelsize=8)
        for index, value in enumerate(metrics_df[metric]):
            axis.text(index, value + 0.015, f"{value:.3f}", ha="center", va="bottom", fontsize=7)

    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_client_count_sweep(sweep_df: pd.DataFrame, output_path: str | Path) -> None:
    if sweep_df.empty:
        return

    _set_paper_style()
    y_min, y_max = _score_ylim(sweep_df)
    fig, axes = plt.subplots(
        1,
        len(PLOT_METRICS) + 1,
        figsize=(15.5, 4.6),
        sharex=False,
        gridspec_kw={"width_ratios": [1, 1, 1, 1.05]},
    )

    for axis, metric in zip(axes, PLOT_METRICS):
        _plot_metric_panel(axis, sweep_df, "num_clients", metric, "Number of clients")
        axis.set_ylim(y_min, y_max)

    axes[0].set_ylabel("Score")
    _plot_compact_improvement_axis(axes[-1], sweep_df, "num_clients", "Number of clients")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("Client Count Sensitivity", y=1.12, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_noniid_alpha_sweep(sweep_df: pd.DataFrame, output_path: str | Path) -> None:
    if sweep_df.empty:
        return

    _set_paper_style()
    y_min, y_max = _score_ylim(sweep_df)
    fig, axes = plt.subplots(
        1,
        len(PLOT_METRICS) + 1,
        figsize=(15.5, 4.6),
        sharex=False,
        gridspec_kw={"width_ratios": [1, 1, 1, 1.05]},
    )

    for axis, metric in zip(axes, PLOT_METRICS):
        _plot_metric_panel(axis, sweep_df, "non_iid_alpha", metric, "Dirichlet alpha")
        axis.set_ylim(y_min, y_max)

    axes[0].set_ylabel("Score")
    _plot_compact_improvement_axis(axes[-1], sweep_df, "non_iid_alpha", "Dirichlet alpha")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("Non-IID Degree Sensitivity", y=1.12, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_method_improvement(
    sweep_df: pd.DataFrame,
    x_column: str,
    x_label: str,
    output_path: str | Path,
) -> None:
    if sweep_df.empty:
        return

    _set_paper_style()
    pivot_frames = []
    for metric in PLOT_METRICS:
        pivot = sweep_df.pivot(index=x_column, columns="method", values=metric).reset_index()
        if {"FA-FedAvg", "FedAvg"}.issubset(pivot.columns):
            pivot["improvement"] = pivot["FA-FedAvg"] - pivot["FedAvg"]
            pivot["metric"] = _metric_title(metric)
            pivot_frames.append(pivot[[x_column, "metric", "improvement"]])

    if not pivot_frames:
        return

    diff_df = pd.concat(pivot_frames, ignore_index=True)
    fig, axis = plt.subplots(figsize=(8.8, 4.8))
    width = 0.22
    x_values = sorted(diff_df[x_column].unique())
    base_positions = range(len(x_values))
    metric_offsets = {
        "RECALL": -width,
        "F1": 0,
        "PR-AUC": width,
    }
    colors = {
        "RECALL": OCEAN_BREEZE["blue_teal"],
        "F1": OCEAN_BREEZE["teal"],
        "PR-AUC": OCEAN_BREEZE["orange"],
    }

    for metric, group in diff_df.groupby("metric"):
        values = [group[group[x_column] == x_value]["improvement"].iloc[0] for x_value in x_values]
        positions = [position + metric_offsets[metric] for position in base_positions]
        bars = axis.bar(positions, values, width=width, label=metric, color=colors[metric])
        for bar, value in zip(bars, values):
            va = "bottom" if value >= 0 else "top"
            offset = 0.004 if value >= 0 else -0.004
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value + offset,
                f"{value:+.3f}",
                ha="center",
                va=va,
                fontsize=8,
            )

    axis.axhline(0, color="#444444", linewidth=1.0)
    axis.set_xticks(list(base_positions), labels=[str(value) for value in x_values])
    axis.set_xlabel(x_label)
    axis.set_ylabel("FCFA minus FedAvg")
    axis.set_title("Relative Improvement of FCFA over FedAvg")
    axis.grid(True, axis="y", alpha=0.22)
    axis.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_precision_recall_curves(scores_df: pd.DataFrame, output_path: str | Path) -> None:
    if scores_df.empty:
        return

    preferred_order = [
        "FedAvg",
        "FedProx",
        "FedAvgM",
        "SCAFFOLD",
        "FA-FedAvg",
        "CIA-FedAvg",
    ]
    methods = [method for method in preferred_order if method in set(scores_df["method"])]
    methods.extend(method for method in scores_df["method"].unique() if method not in methods)

    fig, axis = plt.subplots(figsize=(8.5, 6.2))

    for method in methods:
        group = scores_df[scores_df["method"] == method]
        y_true = group["y_true"].to_numpy()
        y_score = group["y_score"].to_numpy()
        precision, recall, _ = precision_recall_curve(y_true, y_score)
        pr_auc = average_precision_score(y_true, y_score)
        linewidth = 2.6 if method == "FA-FedAvg" else 1.8
        axis.plot(recall, precision, linewidth=linewidth, label=f"{method} (AP={pr_auc:.3f})")

    positive_rate = scores_df.drop_duplicates("sample_index")["y_true"].mean()
    axis.axhline(
        positive_rate,
        linestyle="--",
        linewidth=1.2,
        color="gray",
        label=f"Positive rate={positive_rate:.4f}",
    )
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_title("Precision-Recall Curves")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    axis.grid(True, alpha=0.25)
    axis.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_confusion_matrices(metrics_df: pd.DataFrame, output_path: str | Path) -> None:
    if metrics_df.empty:
        return

    methods = metrics_df["method"].tolist()
    cols = min(3, len(methods))
    rows = (len(methods) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.8 * cols, 4.2 * rows))

    if rows == 1 and cols == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for axis, (_, row) in zip(axes, metrics_df.iterrows()):
        matrix = [[row["tn"], row["fp"]], [row["fn"], row["tp"]]]
        image = axis.imshow(matrix, cmap="Blues")
        axis.set_title(row["method"], fontsize=10)
        axis.set_xticks([0, 1], labels=["Pred 0", "Pred 1"])
        axis.set_yticks([0, 1], labels=["True 0", "True 1"])

        for i in range(2):
            for j in range(2):
                axis.text(j, i, int(matrix[i][j]), ha="center", va="center", color="black")

        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    for axis in axes[len(methods):]:
        axis.axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
