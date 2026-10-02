"""B-Pref ``gen_net`` ensemble, reimplemented here and not imported from BPref.

Three ``Linear → LeakyReLU`` blocks of width 256, then ``Linear → Tanh``.
LeakyReLU uses the PyTorch default negative slope 0.01. The scalar reward is
the mean of the three members' per-step outputs.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from replica_test1p.spec import HIDDEN, N_BLOCKS


def build_gen_net(in_features: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    width = in_features
    for _ in range(N_BLOCKS):
        layers.append(nn.Linear(width, HIDDEN))
        layers.append(nn.LeakyReLU())
        width = HIDDEN
    layers.append(nn.Linear(width, 1))
    layers.append(nn.Tanh())
    return nn.Sequential(*layers)


def models_from_state_dicts(
    state_dicts: list[dict[str, torch.Tensor]],
    device: torch.device,
) -> list[nn.Sequential]:
    if len(state_dicts) != 3:
        raise ValueError("primary gauge is a 3-member ensemble")
    in_features = int(state_dicts[0]["0.weight"].shape[1])
    models: list[nn.Sequential] = []
    for state in state_dicts:
        if int(state["0.weight"].shape[1]) != in_features:
            raise ValueError("ensemble members disagree on input dimension")
        net = build_gen_net(in_features)
        net.load_state_dict({key: value.detach().cpu().float() for key, value in state.items()})
        net.to(device)
        net.eval()
        for parameter in net.parameters():
            parameter.requires_grad_(True)
        models.append(net)
    return models


def parameter_list(models: list[nn.Module]) -> list[torch.nn.Parameter]:
    """Member 0, then 1, then 2, each in ``parameters()`` order."""
    return [parameter for model in models for parameter in model.parameters()]


def ensemble_mean(models: list[nn.Module], inputs: torch.Tensor) -> torch.Tensor:
    """Per-step mean reward. ``inputs`` is (..., in_features), result is (...)."""
    total = None
    for model in models:
        output = model(inputs).squeeze(-1)
        total = output if total is None else total + output
    if total is None:
        raise ValueError("empty ensemble")
    return total / float(len(models))
