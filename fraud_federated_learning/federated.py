from __future__ import annotations

import copy
from collections import OrderedDict

import numpy as np
import torch
from torch import nn

from data_utils import ClientDataset
from evaluate import evaluate_model
from model import FraudMLP
from train import train_local_model


StateDict = OrderedDict[str, torch.Tensor]


def aggregate_states(
    local_states: list[StateDict],
    weights: np.ndarray,
) -> StateDict:
    global_state = copy.deepcopy(local_states[0])

    for key in global_state:
        stacked = torch.stack(
            [local_states[i][key].float() * float(weights[i]) for i in range(len(local_states))]
        )
        global_state[key] = stacked.sum(dim=0)

    return global_state


def zero_like_state(state: StateDict) -> StateDict:
    return OrderedDict((key, torch.zeros_like(value).float()) for key, value in state.items())


def clone_state(state: StateDict) -> StateDict:
    return OrderedDict((key, value.detach().clone().float()) for key, value in state.items())


def state_delta(new_state: StateDict, old_state: StateDict) -> StateDict:
    return OrderedDict((key, new_state[key].float() - old_state[key].float()) for key in old_state)


def add_state(base_state: StateDict, update_state: StateDict) -> StateDict:
    return OrderedDict((key, base_state[key].float() + update_state[key].float()) for key in base_state)


def scale_state(state: StateDict, factor: float) -> StateDict:
    return OrderedDict((key, value.float() * factor) for key, value in state.items())


def compute_fedavg_weights(clients: list[ClientDataset]) -> np.ndarray:
    num_samples = np.array([client.num_samples for client in clients], dtype=np.float64)
    return num_samples / num_samples.sum()


def compute_fraud_aware_weights(
    clients: list[ClientDataset],
    lambda_: float = 0.7,
    epsilon: float = 1e-6,
) -> np.ndarray:
    num_samples = np.array([client.num_samples for client in clients], dtype=np.float64)
    num_fraud = np.array([client.num_fraud for client in clients], dtype=np.float64)

    sample_weight = num_samples / num_samples.sum()
    fraud_weight = (num_fraud + epsilon) / (num_fraud.sum() + epsilon * len(clients))
    weights = lambda_ * sample_weight + (1.0 - lambda_) * fraud_weight
    return weights / weights.sum()


def federated_train(
    clients: list[ClientDataset],
    input_dim: int,
    rounds: int,
    local_epochs: int,
    batch_size: int,
    learning_rate: float,
    weighted_loss: bool = False,
    pos_weight_power: float = 1.0,
    max_pos_weight: float | None = None,
    fraud_aware: bool = False,
    aggregation_lambda: float = 0.7,
    algorithm: str = "fedavg",
    fedprox_mu: float = 0.01,
    server_momentum: float = 0.9,
    device: str = "cpu",
    eval_data: tuple[np.ndarray, np.ndarray] | None = None,
    method_name: str | None = None,
) -> tuple[nn.Module, list[dict[str, float | int | str]]]:
    global_model = FraudMLP(input_dim=input_dim).to(device)
    history: list[dict[str, float | int | str]] = []
    algorithm = algorithm.lower()
    if algorithm not in {"fedavg", "fedprox", "fedavgm", "scaffold"}:
        raise ValueError(f"Unsupported federated algorithm: {algorithm}")

    base_state = clone_state(global_model.cpu().state_dict())
    server_velocity = zero_like_state(base_state)
    c_global = zero_like_state(base_state)
    c_clients = [zero_like_state(base_state) for _ in clients]
    global_model.to(device)

    for round_idx in range(1, rounds + 1):
        global_state_before = clone_state(global_model.cpu().state_dict())
        global_model.to(device)
        local_states = []
        control_updates = []
        local_steps = []
        for client_idx, client in enumerate(clients):
            local_model = copy.deepcopy(global_model)
            local_model, steps = train_local_model(
                model=local_model,
                client=client,
                epochs=local_epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                weighted_loss=weighted_loss,
                pos_weight_power=pos_weight_power,
                max_pos_weight=max_pos_weight,
                prox_mu=fedprox_mu if algorithm == "fedprox" else 0.0,
                global_state=global_state_before if algorithm == "fedprox" else None,
                scaffold_c_global=c_global if algorithm == "scaffold" else None,
                scaffold_c_client=c_clients[client_idx] if algorithm == "scaffold" else None,
                optimizer_name="sgd" if algorithm == "scaffold" else "adam",
                device=device,
            )
            local_state = clone_state(local_model.cpu().state_dict())
            local_states.append(local_state)
            local_steps.append(max(steps, 1))

            if algorithm == "scaffold":
                client_control_new = OrderedDict()
                for key in c_global:
                    client_control_new[key] = (
                        c_clients[client_idx][key]
                        - c_global[key]
                        + (global_state_before[key] - local_state[key]) / (learning_rate * local_steps[-1])
                    )
                control_updates.append(state_delta(client_control_new, c_clients[client_idx]))
                c_clients[client_idx] = client_control_new

        if fraud_aware:
            weights = compute_fraud_aware_weights(clients, lambda_=aggregation_lambda)
        else:
            weights = compute_fedavg_weights(clients)

        aggregated_state = aggregate_states(local_states, weights)

        if algorithm == "fedavgm":
            aggregated_delta = state_delta(aggregated_state, global_state_before)
            server_velocity = add_state(scale_state(server_velocity, server_momentum), aggregated_delta)
            next_state = add_state(global_state_before, server_velocity)
        else:
            next_state = aggregated_state

        if algorithm == "scaffold" and control_updates:
            control_delta = aggregate_states(control_updates, weights)
            c_global = add_state(c_global, control_delta)

        global_model.load_state_dict(next_state)
        global_model.to(device)

        if eval_data is not None:
            x_eval, y_eval = eval_data
            metrics = evaluate_model(global_model, x_eval, y_eval, batch_size=4096, device=device)
            metrics["round"] = round_idx
            metrics["method"] = method_name or "Federated"
            metrics["aggregation_lambda"] = aggregation_lambda if fraud_aware else np.nan
            metrics["algorithm"] = algorithm
            history.append(metrics)

    return global_model, history


def train_local_baseline(
    client: ClientDataset,
    input_dim: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weighted_loss: bool = False,
    pos_weight_power: float = 1.0,
    max_pos_weight: float | None = None,
    device: str = "cpu",
) -> nn.Module:
    model = FraudMLP(input_dim=input_dim).to(device)
    model, _ = train_local_model(
        model=model,
        client=client,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weighted_loss=weighted_loss,
        pos_weight_power=pos_weight_power,
        max_pos_weight=max_pos_weight,
        device=device,
    )
    return model
