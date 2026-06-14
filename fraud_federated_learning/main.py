from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from config import DataConfig, RESULTS_DIR, TrainConfig
from data_utils import prepare_datasets, summarize_clients
from utils import set_seed, stable_seed


MAIN_RESULT_COLUMNS = [
    "method",
    "threshold",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "auc",
    "pr_auc",
    "tn",
    "fp",
    "fn",
    "tp",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run federated learning experiments for credit card fraud detection."
    )
    parser.add_argument("--data-path", default=None, help="Path to creditcard.csv")
    parser.add_argument("--clients", type=int, default=None, help="Number of simulated clients")
    parser.add_argument(
        "--non-iid-alpha",
        type=float,
        default=None,
        help="Dirichlet alpha for non-IID client splitting; lower means more uneven.",
    )
    parser.add_argument(
        "--mode",
        choices=["prepare", "experiment", "tune", "client_sweep", "noniid_sweep"],
        default="prepare",
        help=(
            "prepare checks data only; experiment trains all methods; tune searches CIA-FedAvg "
            "parameters; client_sweep varies client counts; noniid_sweep varies alpha."
        ),
    )
    parser.add_argument("--rounds", type=int, default=None, help="Federated training rounds")
    parser.add_argument("--local-epochs", type=int, default=None, help="Local training epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Training batch size")
    parser.add_argument(
        "--aggregation-lambda",
        type=float,
        default=None,
        help="Lambda used by fraud-aware aggregation.",
    )
    parser.add_argument(
        "--pos-weight-power",
        type=float,
        default=None,
        help="Power used to smooth positive class weight, e.g. sqrt when set to 0.5.",
    )
    parser.add_argument(
        "--max-pos-weight",
        type=float,
        default=None,
        help="Upper bound for positive class weight. Use a negative value to disable the cap.",
    )
    parser.add_argument("--fedprox-mu", type=float, default=None, help="FedProx proximal strength.")
    parser.add_argument(
        "--server-momentum",
        type=float,
        default=None,
        help="FedAvgM server momentum coefficient.",
    )
    parser.add_argument(
        "--lambda-values",
        default="0.3,0.5,0.7,0.9",
        help="Comma-separated lambda values for CIA-FedAvg sensitivity experiments.",
    )
    parser.add_argument(
        "--client-values",
        default="5,10,20",
        help="Comma-separated client counts for client_sweep mode.",
    )
    parser.add_argument(
        "--alpha-values",
        default="0.2,0.35,0.5,1.0",
        help="Comma-separated non-IID alpha values for noniid_sweep mode.",
    )
    parser.add_argument(
        "--pos-weight-power-values",
        default="0.25,0.5,0.75",
        help="Comma-separated pos_weight_power values for tune mode.",
    )
    parser.add_argument(
        "--max-pos-weight-values",
        default="10,20,50",
        help="Comma-separated max_pos_weight values for tune mode.",
    )
    parser.add_argument(
        "--skip-lambda-sweep",
        action="store_true",
        help="Skip lambda sensitivity experiments.",
    )
    return parser


def parse_lambda_values(raw_values: str) -> list[float]:
    values = [float(value.strip()) for value in raw_values.split(",") if value.strip()]
    if not values:
        raise ValueError("At least one lambda value is required.")
    for value in values:
        if value < 0 or value > 1:
            raise ValueError("Lambda values must be between 0 and 1.")
    return values


def parse_float_values(raw_values: str, name: str) -> list[float]:
    values = [float(value.strip()) for value in raw_values.split(",") if value.strip()]
    if not values:
        raise ValueError(f"At least one {name} value is required.")
    return values


def parse_int_values(raw_values: str, name: str) -> list[int]:
    values = [int(value.strip()) for value in raw_values.split(",") if value.strip()]
    if not values:
        raise ValueError(f"At least one {name} value is required.")
    return values


def print_data_summary(
    summary: dict[str, dict[str, float | int]],
    clients_df: pd.DataFrame,
    x_test_shape: tuple[int, ...],
    y_test_shape: tuple[int, ...],
) -> None:
    print("Dataset split summary")
    for split_name, values in summary.items():
        print(
            f"- {split_name}: total={values['total']}, normal={values['normal']}, "
            f"fraud={values['fraud']}, fraud_ratio={values['fraud_ratio']:.6f}"
        )

    print("\nClient Non-IID distribution")
    print(clients_df.to_string(index=False))
    print(f"\nTest shape: X={x_test_shape}, y={y_test_shape}")


def make_paper_table(metrics_df: pd.DataFrame) -> pd.DataFrame:
    paper_columns = [
        column
        for column in [
            "num_clients",
            "non_iid_alpha",
            "method",
            "lambda",
            "threshold",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "auc",
            "pr_auc",
        ]
        if column in metrics_df.columns
    ]
    paper_df = metrics_df[paper_columns].copy()
    for column in paper_columns:
        if column in {"method"}:
            continue
        paper_df[column] = paper_df[column].map(lambda value: f"{value:.4f}")
    return paper_df


def save_markdown_table(table_df: pd.DataFrame, output_path: Path) -> None:
    headers = [str(column) for column in table_df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in table_df.iterrows():
        lines.append("| " + " | ".join(str(row[column]) for column in table_df.columns) + " |")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_main_experiments(
    clients,
    x_test,
    y_test,
    rounds: int,
    local_epochs: int,
    batch_size: int,
    train_config: TrainConfig,
    aggregation_lambda: float,
    pos_weight_power: float,
    max_pos_weight: float | None,
    fedprox_mu: float,
    server_momentum: float,
    base_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    from evaluate import evaluate_scores, evaluate_scores_at_best_f1_threshold, predict_probabilities
    from federated import federated_train, train_local_baseline

    input_dim = x_test.shape[1]
    local_client = max(clients, key=lambda client: client.num_samples)
    experiments = [
        {"method": "Local", "type": "local", "weighted_loss": False, "fraud_aware": False},
        {
            "method": "FedAvg",
            "type": "federated",
            "weighted_loss": False,
            "fraud_aware": False,
            "algorithm": "fedavg",
        },
        {
            "method": "FedProx",
            "type": "federated",
            "weighted_loss": False,
            "fraud_aware": False,
            "algorithm": "fedprox",
        },
        {
            "method": "FedAvgM",
            "type": "federated",
            "weighted_loss": False,
            "fraud_aware": False,
            "algorithm": "fedavgm",
        },
        {
            "method": "SCAFFOLD",
            "type": "federated",
            "weighted_loss": False,
            "fraud_aware": False,
            "algorithm": "scaffold",
        },
        {
            "method": "FedAvg + Weighted Loss",
            "type": "federated",
            "weighted_loss": True,
            "fraud_aware": False,
            "algorithm": "fedavg",
        },
        {
            "method": "FA-FedAvg",
            "type": "federated",
            "weighted_loss": False,
            "fraud_aware": True,
            "algorithm": "fedavg",
        },
        {
            "method": "CIA-FedAvg",
            "type": "federated",
            "weighted_loss": True,
            "fraud_aware": True,
            "algorithm": "fedavg",
        },
    ]

    results = []
    tuned_results = []
    history_rows = []
    score_rows = []

    print("\nTraining main experiments")
    for experiment in experiments:
        method = experiment["method"]
        print(f"- {method}")
        set_seed(stable_seed(base_seed, method))
        if experiment["type"] == "local":
            model = train_local_baseline(
                client=local_client,
                input_dim=input_dim,
                epochs=rounds * local_epochs,
                batch_size=batch_size,
                learning_rate=train_config.learning_rate,
                weighted_loss=experiment["weighted_loss"],
                pos_weight_power=pos_weight_power,
                max_pos_weight=max_pos_weight,
            )
            history = []
        else:
            model, history = federated_train(
                clients=clients,
                input_dim=input_dim,
                rounds=rounds,
                local_epochs=local_epochs,
                batch_size=batch_size,
                learning_rate=train_config.learning_rate,
                weighted_loss=experiment["weighted_loss"],
                pos_weight_power=pos_weight_power,
                max_pos_weight=max_pos_weight,
                fraud_aware=experiment["fraud_aware"],
                aggregation_lambda=aggregation_lambda,
                algorithm=experiment.get("algorithm", "fedavg"),
                fedprox_mu=fedprox_mu,
                server_momentum=server_momentum,
                eval_data=(x_test, y_test),
                method_name=method,
            )

        y_score = predict_probabilities(model, x_test, batch_size=4096)
        score_rows.extend(
            {
                "method": method,
                "sample_index": index,
                "y_true": int(y_test[index]),
                "y_score": float(score),
            }
            for index, score in enumerate(y_score)
        )
        metrics = evaluate_scores(y_test, y_score, threshold=0.5)
        metrics["method"] = method
        results.append(metrics)

        tuned_metrics = evaluate_scores_at_best_f1_threshold(y_test, y_score)
        tuned_metrics["method"] = method
        tuned_results.append(tuned_metrics)
        history_rows.extend(history)

    metrics_df = pd.DataFrame(results)[MAIN_RESULT_COLUMNS]
    tuned_df = pd.DataFrame(tuned_results)[MAIN_RESULT_COLUMNS]
    history_df = pd.DataFrame(history_rows)
    scores_df = pd.DataFrame(score_rows)
    return metrics_df, tuned_df, history_df, scores_df


def run_lambda_sweep(
    clients,
    x_test,
    y_test,
    rounds: int,
    local_epochs: int,
    batch_size: int,
    train_config: TrainConfig,
    pos_weight_power: float,
    max_pos_weight: float | None,
    lambda_values: list[float],
    base_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    from evaluate import evaluate_scores, evaluate_scores_at_best_f1_threshold, predict_probabilities
    from federated import federated_train

    input_dim = x_test.shape[1]
    rows = []
    tuned_rows = []

    print("\nTraining lambda sensitivity experiments")
    for lambda_value in lambda_values:
        method = f"CIA-FedAvg lambda={lambda_value:g}"
        print(f"- {method}")
        set_seed(stable_seed(base_seed, method))
        model, _ = federated_train(
            clients=clients,
            input_dim=input_dim,
            rounds=rounds,
            local_epochs=local_epochs,
            batch_size=batch_size,
            learning_rate=train_config.learning_rate,
            weighted_loss=True,
            pos_weight_power=pos_weight_power,
            max_pos_weight=max_pos_weight,
            fraud_aware=True,
            aggregation_lambda=lambda_value,
        )
        y_score = predict_probabilities(model, x_test, batch_size=4096)
        metrics = evaluate_scores(y_test, y_score, threshold=0.5)
        metrics["lambda"] = lambda_value
        rows.append(metrics)

        tuned_metrics = evaluate_scores_at_best_f1_threshold(y_test, y_score)
        tuned_metrics["lambda"] = lambda_value
        tuned_rows.append(tuned_metrics)

    columns = [
        "lambda",
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "auc",
        "pr_auc",
        "tn",
        "fp",
        "fn",
        "tp",
    ]
    return pd.DataFrame(rows)[columns], pd.DataFrame(tuned_rows)[columns]


def run_cia_hparam_sweep(
    clients,
    x_test,
    y_test,
    rounds: int,
    local_epochs: int,
    batch_size: int,
    train_config: TrainConfig,
    lambda_values: list[float],
    pos_weight_power_values: list[float],
    max_pos_weight_values: list[float],
    base_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    from evaluate import evaluate_scores, evaluate_scores_at_best_f1_threshold, predict_probabilities
    from federated import federated_train

    input_dim = x_test.shape[1]
    rows = []
    tuned_rows = []

    print("\nTraining CIA-FedAvg hyperparameter sweep")
    for lambda_value in lambda_values:
        for pos_weight_power in pos_weight_power_values:
            for max_pos_weight in max_pos_weight_values:
                print(
                    "- lambda="
                    f"{lambda_value:g}, pos_weight_power={pos_weight_power:g}, "
                    f"max_pos_weight={max_pos_weight:g}"
                )
                set_seed(
                    stable_seed(
                        base_seed,
                        f"cia-{lambda_value:g}-{pos_weight_power:g}-{max_pos_weight:g}",
                    )
                )
                model, _ = federated_train(
                    clients=clients,
                    input_dim=input_dim,
                    rounds=rounds,
                    local_epochs=local_epochs,
                    batch_size=batch_size,
                    learning_rate=train_config.learning_rate,
                    weighted_loss=True,
                    pos_weight_power=pos_weight_power,
                    max_pos_weight=max_pos_weight,
                    fraud_aware=True,
                    aggregation_lambda=lambda_value,
                )
                y_score = predict_probabilities(model, x_test, batch_size=4096)

                metrics = evaluate_scores(y_test, y_score, threshold=0.5)
                metrics["lambda"] = lambda_value
                metrics["pos_weight_power"] = pos_weight_power
                metrics["max_pos_weight"] = max_pos_weight
                rows.append(metrics)

                tuned_metrics = evaluate_scores_at_best_f1_threshold(y_test, y_score)
                tuned_metrics["lambda"] = lambda_value
                tuned_metrics["pos_weight_power"] = pos_weight_power
                tuned_metrics["max_pos_weight"] = max_pos_weight
                tuned_rows.append(tuned_metrics)

    columns = [
        "lambda",
        "pos_weight_power",
        "max_pos_weight",
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "auc",
        "pr_auc",
        "tn",
        "fp",
        "fn",
        "tp",
    ]
    return pd.DataFrame(rows)[columns], pd.DataFrame(tuned_rows)[columns]


def run_fedavg_fa_comparison(
    clients,
    x_test,
    y_test,
    rounds: int,
    local_epochs: int,
    batch_size: int,
    train_config: TrainConfig,
    aggregation_lambda: float,
    base_seed: int,
    seed_prefix: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    from evaluate import evaluate_scores, evaluate_scores_at_best_f1_threshold, predict_probabilities
    from federated import federated_train

    input_dim = x_test.shape[1]
    experiments = [
        {"method": "FedAvg", "fraud_aware": False},
        {"method": "FA-FedAvg", "fraud_aware": True},
    ]
    rows = []
    tuned_rows = []

    for experiment in experiments:
        print(f"- {experiment['method']}")
        set_seed(stable_seed(base_seed, f"{seed_prefix}-{experiment['method']}"))
        model, _ = federated_train(
            clients=clients,
            input_dim=input_dim,
            rounds=rounds,
            local_epochs=local_epochs,
            batch_size=batch_size,
            learning_rate=train_config.learning_rate,
            weighted_loss=False,
            fraud_aware=experiment["fraud_aware"],
            aggregation_lambda=aggregation_lambda,
        )
        y_score = predict_probabilities(model, x_test, batch_size=4096)

        metrics = evaluate_scores(y_test, y_score, threshold=0.5)
        metrics["method"] = experiment["method"]
        rows.append(metrics)

        tuned_metrics = evaluate_scores_at_best_f1_threshold(y_test, y_score)
        tuned_metrics["method"] = experiment["method"]
        tuned_rows.append(tuned_metrics)

    return pd.DataFrame(rows)[MAIN_RESULT_COLUMNS], pd.DataFrame(tuned_rows)[MAIN_RESULT_COLUMNS]


def run_client_count_sweep(
    data_path,
    data_config: DataConfig,
    train_config: TrainConfig,
    client_values: list[int],
    non_iid_alpha: float,
    rounds: int,
    local_epochs: int,
    batch_size: int,
    aggregation_lambda: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    tuned_rows = []

    print("\nTraining client count sweep")
    for num_clients in client_values:
        print(f"\nClient count K={num_clients}")
        clients, (x_test, y_test), _ = prepare_datasets(
            data_path=data_path,
            test_size=data_config.test_size,
            random_state=data_config.random_state,
            num_clients=num_clients,
            non_iid_alpha=non_iid_alpha,
        )
        metrics_df, tuned_df = run_fedavg_fa_comparison(
            clients=clients,
            x_test=x_test,
            y_test=y_test,
            rounds=rounds,
            local_epochs=local_epochs,
            batch_size=batch_size,
            train_config=train_config,
            aggregation_lambda=aggregation_lambda,
            base_seed=data_config.random_state,
            seed_prefix=f"clients-{num_clients}-alpha-{non_iid_alpha:g}",
        )
        metrics_df.insert(0, "non_iid_alpha", non_iid_alpha)
        metrics_df.insert(0, "num_clients", num_clients)
        tuned_df.insert(0, "non_iid_alpha", non_iid_alpha)
        tuned_df.insert(0, "num_clients", num_clients)
        rows.append(metrics_df)
        tuned_rows.append(tuned_df)

    return pd.concat(rows, ignore_index=True), pd.concat(tuned_rows, ignore_index=True)


def run_noniid_alpha_sweep(
    data_path,
    data_config: DataConfig,
    train_config: TrainConfig,
    num_clients: int,
    alpha_values: list[float],
    rounds: int,
    local_epochs: int,
    batch_size: int,
    aggregation_lambda: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    tuned_rows = []

    print("\nTraining Non-IID alpha sweep")
    for non_iid_alpha in alpha_values:
        print(f"\nNon-IID alpha={non_iid_alpha:g}")
        clients, (x_test, y_test), _ = prepare_datasets(
            data_path=data_path,
            test_size=data_config.test_size,
            random_state=data_config.random_state,
            num_clients=num_clients,
            non_iid_alpha=non_iid_alpha,
        )
        metrics_df, tuned_df = run_fedavg_fa_comparison(
            clients=clients,
            x_test=x_test,
            y_test=y_test,
            rounds=rounds,
            local_epochs=local_epochs,
            batch_size=batch_size,
            train_config=train_config,
            aggregation_lambda=aggregation_lambda,
            base_seed=data_config.random_state,
            seed_prefix=f"clients-{num_clients}-alpha-{non_iid_alpha:g}",
        )
        metrics_df.insert(0, "non_iid_alpha", non_iid_alpha)
        metrics_df.insert(0, "num_clients", num_clients)
        tuned_df.insert(0, "non_iid_alpha", non_iid_alpha)
        tuned_df.insert(0, "num_clients", num_clients)
        rows.append(metrics_df)
        tuned_rows.append(tuned_df)

    return pd.concat(rows, ignore_index=True), pd.concat(tuned_rows, ignore_index=True)


def main() -> None:
    args = build_parser().parse_args()
    data_config = DataConfig()
    train_config = TrainConfig()
    set_seed(data_config.random_state)

    data_path = args.data_path or data_config.data_path
    num_clients = args.clients or data_config.num_clients
    non_iid_alpha = args.non_iid_alpha or data_config.non_iid_alpha
    rounds = args.rounds or train_config.num_rounds
    local_epochs = args.local_epochs or train_config.local_epochs
    batch_size = args.batch_size or train_config.batch_size
    aggregation_lambda = args.aggregation_lambda or train_config.aggregation_lambda
    fedprox_mu = args.fedprox_mu if args.fedprox_mu is not None else train_config.fedprox_mu
    server_momentum = (
        args.server_momentum if args.server_momentum is not None else train_config.server_momentum
    )
    pos_weight_power = (
        args.pos_weight_power if args.pos_weight_power is not None else train_config.pos_weight_power
    )
    max_pos_weight = (
        args.max_pos_weight if args.max_pos_weight is not None else train_config.max_pos_weight
    )
    if max_pos_weight is not None and max_pos_weight < 0:
        max_pos_weight = None

    try:
        lambda_values = parse_lambda_values(args.lambda_values)
        client_values = parse_int_values(args.client_values, "client")
        alpha_values = parse_float_values(args.alpha_values, "alpha")
        pos_weight_power_values = parse_float_values(
            args.pos_weight_power_values, "pos_weight_power"
        )
        max_pos_weight_values = parse_float_values(args.max_pos_weight_values, "max_pos_weight")
        clients, (x_test, y_test), summary = prepare_datasets(
            data_path=data_path,
            test_size=data_config.test_size,
            random_state=data_config.random_state,
            num_clients=num_clients,
            non_iid_alpha=non_iid_alpha,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(exc)
        sys.exit(1)

    clients_df = summarize_clients(clients)
    print_data_summary(summary, clients_df, x_test.shape, y_test.shape)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    clients_df.to_csv(RESULTS_DIR / "client_distribution.csv", index=False, encoding="utf-8-sig")

    if args.mode == "prepare":
        return

    if args.mode == "client_sweep":
        sweep_df, sweep_tuned_df = run_client_count_sweep(
            data_path=data_path,
            data_config=data_config,
            train_config=train_config,
            client_values=client_values,
            non_iid_alpha=non_iid_alpha,
            rounds=rounds,
            local_epochs=local_epochs,
            batch_size=batch_size,
            aggregation_lambda=aggregation_lambda,
        )
        sweep_df.to_csv(RESULTS_DIR / "client_count_sweep.csv", index=False, encoding="utf-8-sig")
        sweep_tuned_df.to_csv(
            RESULTS_DIR / "client_count_threshold_tuned.csv",
            index=False,
            encoding="utf-8-sig",
        )
        save_markdown_table(
            make_paper_table(sweep_df),
            RESULTS_DIR / "paper_client_count_sweep.md",
        )
        save_markdown_table(
            make_paper_table(sweep_tuned_df),
            RESULTS_DIR / "paper_client_count_threshold_tuned.md",
        )
        print("\nClient count sweep results")
        print(sweep_df.to_string(index=False))
        print("\nThreshold-tuned client count sweep results")
        print(sweep_tuned_df.to_string(index=False))
        print(f"\nClient count sweep files written to: {RESULTS_DIR}")
        return

    if args.mode == "noniid_sweep":
        sweep_df, sweep_tuned_df = run_noniid_alpha_sweep(
            data_path=data_path,
            data_config=data_config,
            train_config=train_config,
            num_clients=num_clients,
            alpha_values=alpha_values,
            rounds=rounds,
            local_epochs=local_epochs,
            batch_size=batch_size,
            aggregation_lambda=aggregation_lambda,
        )
        sweep_df.to_csv(RESULTS_DIR / "noniid_alpha_sweep.csv", index=False, encoding="utf-8-sig")
        sweep_tuned_df.to_csv(
            RESULTS_DIR / "noniid_alpha_threshold_tuned.csv",
            index=False,
            encoding="utf-8-sig",
        )
        save_markdown_table(
            make_paper_table(sweep_df),
            RESULTS_DIR / "paper_noniid_alpha_sweep.md",
        )
        save_markdown_table(
            make_paper_table(sweep_tuned_df),
            RESULTS_DIR / "paper_noniid_alpha_threshold_tuned.md",
        )
        print("\nNon-IID alpha sweep results")
        print(sweep_df.to_string(index=False))
        print("\nThreshold-tuned Non-IID alpha sweep results")
        print(sweep_tuned_df.to_string(index=False))
        print(f"\nNon-IID alpha sweep files written to: {RESULTS_DIR}")
        return

    if args.mode == "tune":
        sweep_df, sweep_tuned_df = run_cia_hparam_sweep(
            clients=clients,
            x_test=x_test,
            y_test=y_test,
            rounds=rounds,
            local_epochs=local_epochs,
            batch_size=batch_size,
            train_config=train_config,
            lambda_values=lambda_values,
            pos_weight_power_values=pos_weight_power_values,
            max_pos_weight_values=max_pos_weight_values,
            base_seed=data_config.random_state,
        )
        sweep_df.to_csv(RESULTS_DIR / "cia_hparam_sweep.csv", index=False, encoding="utf-8-sig")
        sweep_tuned_df.to_csv(
            RESULTS_DIR / "cia_hparam_threshold_tuned.csv", index=False, encoding="utf-8-sig"
        )

        top_default = sweep_df.sort_values(["f1", "pr_auc"], ascending=False).head(10)
        top_tuned = sweep_tuned_df.sort_values(["f1", "pr_auc"], ascending=False).head(10)
        top_default.to_csv(
            RESULTS_DIR / "cia_hparam_top_default.csv", index=False, encoding="utf-8-sig"
        )
        top_tuned.to_csv(
            RESULTS_DIR / "cia_hparam_top_threshold_tuned.csv",
            index=False,
            encoding="utf-8-sig",
        )
        save_markdown_table(
            make_paper_table(top_default),
            RESULTS_DIR / "paper_cia_hparam_top_default.md",
        )
        save_markdown_table(
            make_paper_table(top_tuned),
            RESULTS_DIR / "paper_cia_hparam_top_threshold_tuned.md",
        )

        print("\nTop CIA-FedAvg settings by default-threshold F1")
        print(top_default.to_string(index=False))
        print("\nTop CIA-FedAvg settings by threshold-tuned F1")
        print(top_tuned.to_string(index=False))
        print(f"\nTuning result files written to: {RESULTS_DIR}")
        return

    metrics_df, tuned_df, history_df, scores_df = run_main_experiments(
        clients=clients,
        x_test=x_test,
        y_test=y_test,
        rounds=rounds,
        local_epochs=local_epochs,
        batch_size=batch_size,
        train_config=train_config,
        aggregation_lambda=aggregation_lambda,
        pos_weight_power=pos_weight_power,
        max_pos_weight=max_pos_weight,
        fedprox_mu=fedprox_mu,
        server_momentum=server_momentum,
        base_seed=data_config.random_state,
    )

    metrics_df.to_csv(RESULTS_DIR / "metrics.csv", index=False, encoding="utf-8-sig")
    tuned_df.to_csv(RESULTS_DIR / "threshold_tuned_metrics.csv", index=False, encoding="utf-8-sig")
    scores_df.to_csv(RESULTS_DIR / "prediction_scores.csv", index=False, encoding="utf-8-sig")
    paper_table = make_paper_table(metrics_df)
    paper_table.to_csv(RESULTS_DIR / "paper_main_table.csv", index=False, encoding="utf-8-sig")
    save_markdown_table(paper_table, RESULTS_DIR / "paper_main_table.md")
    tuned_paper_table = make_paper_table(tuned_df)
    tuned_paper_table.to_csv(
        RESULTS_DIR / "paper_threshold_table.csv", index=False, encoding="utf-8-sig"
    )
    save_markdown_table(tuned_paper_table, RESULTS_DIR / "paper_threshold_table.md")

    if not history_df.empty:
        history_df.to_csv(RESULTS_DIR / "training_history.csv", index=False, encoding="utf-8-sig")
        from visualize import plot_training_curves

        plot_training_curves(history_df, RESULTS_DIR / "training_curves.png")

    from visualize import plot_confusion_matrices
    from visualize import plot_precision_recall_curves

    plot_confusion_matrices(metrics_df, RESULTS_DIR / "confusion_matrices.png")
    plot_precision_recall_curves(scores_df, RESULTS_DIR / "precision_recall_curves.png")

    if not args.skip_lambda_sweep:
        lambda_df, lambda_tuned_df = run_lambda_sweep(
            clients=clients,
            x_test=x_test,
            y_test=y_test,
            rounds=rounds,
            local_epochs=local_epochs,
            batch_size=batch_size,
            train_config=train_config,
            pos_weight_power=pos_weight_power,
            max_pos_weight=max_pos_weight,
            lambda_values=lambda_values,
            base_seed=data_config.random_state,
        )
        lambda_df.to_csv(RESULTS_DIR / "lambda_sweep.csv", index=False, encoding="utf-8-sig")
        lambda_tuned_df.to_csv(
            RESULTS_DIR / "lambda_threshold_tuned.csv", index=False, encoding="utf-8-sig"
        )
        lambda_paper = make_paper_table(lambda_df)
        lambda_paper.to_csv(RESULTS_DIR / "paper_lambda_table.csv", index=False, encoding="utf-8-sig")
        save_markdown_table(lambda_paper, RESULTS_DIR / "paper_lambda_table.md")
        lambda_tuned_paper = make_paper_table(lambda_tuned_df)
        lambda_tuned_paper.to_csv(
            RESULTS_DIR / "paper_lambda_threshold_table.csv", index=False, encoding="utf-8-sig"
        )
        save_markdown_table(lambda_tuned_paper, RESULTS_DIR / "paper_lambda_threshold_table.md")

    print("\nMain experiment results")
    print(metrics_df.to_string(index=False))
    print("\nThreshold-tuned main experiment results")
    print(tuned_df.to_string(index=False))
    print(f"\nResult files written to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
