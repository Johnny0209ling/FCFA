from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import RESULTS_DIR
from visualize import (
    plot_client_count_sweep,
    plot_main_metric_bars,
    plot_method_improvement,
    plot_noniid_alpha_sweep,
    plot_precision_recall_curves,
)


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing result file: {path}")
    return pd.read_csv(path)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    metrics_df = read_csv(RESULTS_DIR / "metrics.csv")
    tuned_metrics_df = read_csv(RESULTS_DIR / "threshold_tuned_metrics.csv")
    client_sweep_df = read_csv(RESULTS_DIR / "client_count_sweep.csv")
    client_tuned_df = read_csv(RESULTS_DIR / "client_count_threshold_tuned.csv")
    noniid_sweep_df = read_csv(RESULTS_DIR / "noniid_alpha_sweep.csv")
    noniid_tuned_df = read_csv(RESULTS_DIR / "noniid_alpha_threshold_tuned.csv")
    scores_df = read_csv(RESULTS_DIR / "prediction_scores.csv")

    plot_main_metric_bars(metrics_df, RESULTS_DIR / "main_metric_bars.png")
    plot_main_metric_bars(tuned_metrics_df, RESULTS_DIR / "main_metric_bars_threshold_tuned.png")
    plot_client_count_sweep(client_sweep_df, RESULTS_DIR / "client_count_sweep.png")
    plot_client_count_sweep(
        client_tuned_df,
        RESULTS_DIR / "client_count_sweep_threshold_tuned.png",
    )
    plot_method_improvement(
        client_sweep_df,
        "num_clients",
        "Number of clients",
        RESULTS_DIR / "client_count_improvement.png",
    )
    plot_method_improvement(
        client_tuned_df,
        "num_clients",
        "Number of clients",
        RESULTS_DIR / "client_count_improvement_threshold_tuned.png",
    )
    plot_noniid_alpha_sweep(noniid_sweep_df, RESULTS_DIR / "noniid_alpha_sweep.png")
    plot_noniid_alpha_sweep(
        noniid_tuned_df,
        RESULTS_DIR / "noniid_alpha_sweep_threshold_tuned.png",
    )
    plot_method_improvement(
        noniid_sweep_df,
        "non_iid_alpha",
        "Dirichlet alpha",
        RESULTS_DIR / "noniid_alpha_improvement.png",
    )
    plot_method_improvement(
        noniid_tuned_df,
        "non_iid_alpha",
        "Dirichlet alpha",
        RESULTS_DIR / "noniid_alpha_improvement_threshold_tuned.png",
    )
    plot_precision_recall_curves(scores_df, RESULTS_DIR / "precision_recall_curves.png")

    print(f"Plot files written to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
