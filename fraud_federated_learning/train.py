from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data_utils import ClientDataset


def make_loader(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool = True,
) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(x).float(), torch.from_numpy(y).float())
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def build_loss(
    client: ClientDataset,
    weighted_loss: bool,
    pos_weight_power: float = 1.0,
    max_pos_weight: float | None = None,
    device: str = "cpu",
) -> nn.Module:
    if not weighted_loss:
        return nn.BCEWithLogitsLoss()

    raw_pos_weight = client.num_normal / max(client.num_fraud, 1)
    pos_weight_value = raw_pos_weight ** pos_weight_power
    if max_pos_weight is not None:
        pos_weight_value = min(pos_weight_value, max_pos_weight)
    pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32, device=device)
    return nn.BCEWithLogitsLoss(pos_weight=pos_weight)


def train_local_model(
    model: nn.Module,
    client: ClientDataset,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weighted_loss: bool = False,
    pos_weight_power: float = 1.0,
    max_pos_weight: float | None = None,
    prox_mu: float = 0.0,
    global_state: dict[str, torch.Tensor] | None = None,
    scaffold_c_global: dict[str, torch.Tensor] | None = None,
    scaffold_c_client: dict[str, torch.Tensor] | None = None,
    optimizer_name: str = "adam",
    device: str = "cpu",
) -> tuple[nn.Module, int]:
    model.to(device)
    model.train()

    loader = make_loader(client.x, client.y, batch_size=batch_size, shuffle=True)
    criterion = build_loss(
        client,
        weighted_loss=weighted_loss,
        pos_weight_power=pos_weight_power,
        max_pos_weight=max_pos_weight,
        device=device,
    )
    if optimizer_name == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    global_state_device = None
    if global_state is not None:
        global_state_device = {key: value.detach().to(device) for key, value in global_state.items()}

    steps = 0

    for _ in range(epochs):
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            if prox_mu > 0 and global_state_device is not None:
                prox_term = torch.zeros((), device=device)
                for name, parameter in model.named_parameters():
                    prox_term = prox_term + torch.sum((parameter - global_state_device[name]) ** 2)
                loss = loss + 0.5 * prox_mu * prox_term

            loss.backward()
            if scaffold_c_global is not None and scaffold_c_client is not None:
                for name, parameter in model.named_parameters():
                    if parameter.grad is not None:
                        correction = (
                            scaffold_c_global[name].to(device) - scaffold_c_client[name].to(device)
                        )
                        parameter.grad = parameter.grad + correction
            optimizer.step()
            steps += 1

    return model, steps


def train_local_model_only(
    model: nn.Module,
    client: ClientDataset,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weighted_loss: bool = False,
    pos_weight_power: float = 1.0,
    max_pos_weight: float | None = None,
    device: str = "cpu",
) -> nn.Module:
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
