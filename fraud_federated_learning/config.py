from dataclasses import dataclass
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"


@dataclass(frozen=True)
class DataConfig:
    data_path: Path = DATA_DIR / "creditcard.csv"
    test_size: float = 0.2
    random_state: int = 42
    num_clients: int = 5
    non_iid_alpha: float = 0.35


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int = 128
    local_epochs: int = 2
    learning_rate: float = 1e-3
    num_rounds: int = 20
    aggregation_lambda: float = 0.9
    pos_weight_power: float = 0.5
    max_pos_weight: float = 50.0
    fedprox_mu: float = 0.01
    server_momentum: float = 0.9
