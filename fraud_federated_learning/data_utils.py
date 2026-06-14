from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
LABEL_COLUMN = "Class"


@dataclass(frozen=True)
class ClientDataset:
    client_id: int
    x: np.ndarray
    y: np.ndarray

    @property
    def num_samples(self) -> int:
        return int(self.y.shape[0])

    @property
    def num_fraud(self) -> int:
        return int(self.y.sum())

    @property
    def num_normal(self) -> int:
        return self.num_samples - self.num_fraud

    @property
    def fraud_ratio(self) -> float:
        if self.num_samples == 0:
            return 0.0
        return self.num_fraud / self.num_samples


def load_creditcard_csv(data_path: str | Path) -> pd.DataFrame:
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(
            f"未找到数据文件：{path}\n"
            "请将 Kaggle Credit Card Fraud Detection 数据集中的 creditcard.csv "
            "放到 fraud_federated_learning/data/ 目录下。"
        )

    data = pd.read_csv(path)
    missing_columns = sorted(set(FEATURE_COLUMNS + [LABEL_COLUMN]) - set(data.columns))
    if missing_columns:
        raise ValueError(f"数据文件缺少必要字段：{missing_columns}")

    return data


def preprocess_creditcard_data(
    data: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = data[FEATURE_COLUMNS].copy()
    y = data[LABEL_COLUMN].astype(np.float32).to_numpy()

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    scaler = StandardScaler()
    x_train.loc[:, ["Time", "Amount"]] = scaler.fit_transform(x_train[["Time", "Amount"]])
    x_test.loc[:, ["Time", "Amount"]] = scaler.transform(x_test[["Time", "Amount"]])

    return (
        x_train.to_numpy(dtype=np.float32),
        x_test.to_numpy(dtype=np.float32),
        y_train.astype(np.float32),
        y_test.astype(np.float32),
    )


def split_clients_non_iid(
    x_train: np.ndarray,
    y_train: np.ndarray,
    num_clients: int = 5,
    alpha: float = 0.35,
    random_state: int = 42,
) -> list[ClientDataset]:
    """Create client datasets with different sizes and fraud ratios.

    A smaller alpha makes class allocation more uneven, which better mimics
    heterogeneous financial institutions for this course experiment.
    """
    if num_clients < 2:
        raise ValueError("num_clients 至少需要为 2。")

    rng = np.random.default_rng(random_state)
    client_indices: list[list[int]] = [[] for _ in range(num_clients)]

    for label in (0.0, 1.0):
        label_indices = np.flatnonzero(y_train == label)
        rng.shuffle(label_indices)

        proportions = rng.dirichlet(np.repeat(alpha, num_clients))
        counts = rng.multinomial(len(label_indices), proportions)

        start = 0
        for client_id, count in enumerate(counts):
            end = start + count
            client_indices[client_id].extend(label_indices[start:end].tolist())
            start = end

    clients: list[ClientDataset] = []
    for client_id, indices in enumerate(client_indices):
        indices_array = np.array(indices, dtype=np.int64)
        rng.shuffle(indices_array)
        clients.append(
            ClientDataset(
                client_id=client_id,
                x=x_train[indices_array],
                y=y_train[indices_array],
            )
        )

    return clients


def summarize_labels(y: np.ndarray) -> dict[str, float | int]:
    total = int(y.shape[0])
    fraud = int(y.sum())
    normal = total - fraud
    fraud_ratio = fraud / total if total else 0.0
    return {
        "total": total,
        "normal": normal,
        "fraud": fraud,
        "fraud_ratio": fraud_ratio,
    }


def summarize_clients(clients: list[ClientDataset]) -> pd.DataFrame:
    rows = [
        {
            "client_id": client.client_id,
            "samples": client.num_samples,
            "normal": client.num_normal,
            "fraud": client.num_fraud,
            "fraud_ratio": client.fraud_ratio,
        }
        for client in clients
    ]
    return pd.DataFrame(rows)


def prepare_datasets(
    data_path: str | Path,
    test_size: float = 0.2,
    random_state: int = 42,
    num_clients: int = 5,
    non_iid_alpha: float = 0.35,
) -> tuple[list[ClientDataset], tuple[np.ndarray, np.ndarray], dict[str, dict[str, float | int]]]:
    data = load_creditcard_csv(data_path)
    x_train, x_test, y_train, y_test = preprocess_creditcard_data(
        data=data,
        test_size=test_size,
        random_state=random_state,
    )
    clients = split_clients_non_iid(
        x_train=x_train,
        y_train=y_train,
        num_clients=num_clients,
        alpha=non_iid_alpha,
        random_state=random_state,
    )
    summary = {
        "full": summarize_labels(data[LABEL_COLUMN].to_numpy()),
        "train": summarize_labels(y_train),
        "test": summarize_labels(y_test),
    }
    return clients, (x_test, y_test), summary
