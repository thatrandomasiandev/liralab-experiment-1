"""Implicit Q-learning.

Published numbers are the ones Appendix B of Kostrikov, Nair, and Levine
(arXiv 2110.06169) states. Discount, batch size, and Adam betas are not in
that appendix. Discount 0.99 is ``configs/mujoco_config.py`` in
https://github.com/ikostrikov/implicit_q_learning (opened). Batch size 256 and
``max_steps=int(1e6)`` are the defaults in that repo's ``train_offline.py``.
Appendix C also says the finetuning runs first train offline for 1M gradient steps.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

PAPER_LR = 3e-4
PAPER_HIDDEN = (256, 256)
PAPER_POLYAK = 0.005
PAPER_ADVANTAGE_CLIP = 100.0
CODE_DISCOUNT = 0.99
CODE_BATCH_SIZE = 256
CODE_MAX_STEPS = 1_000_000


@dataclass(frozen=True)
class IQLHyperparameters:
    """One domain's published expectile and inverse temperature, plus shared Appendix B settings."""

    family: str
    expectile: float
    temperature: float
    lr: float = PAPER_LR
    hidden: tuple[int, ...] = PAPER_HIDDEN
    polyak: float = PAPER_POLYAK
    advantage_clip: float = PAPER_ADVANTAGE_CLIP
    discount: float = CODE_DISCOUNT
    dropout: float | None = None


def hyperparameters_for(family: str) -> IQLHyperparameters:
    """Appendix B: locomotion τ=0.7, β=3; Ant Maze τ=0.9, β=10.

    Kitchen and Adroit use τ=0.7, β=0.5 and policy dropout 0.1. Those tasks are
    not in the Tier 2 set.
    """
    if family == "locomotion":
        return IQLHyperparameters("locomotion", expectile=0.7, temperature=3.0)
    if family == "antmaze":
        return IQLHyperparameters("antmaze", expectile=0.9, temperature=10.0)
    raise ValueError(f"no Appendix B block for family {family}")


def trajectory_returns(rewards: np.ndarray, terminals: np.ndarray) -> np.ndarray:
    """Sum rewards through each terminal flag. A trailing fragment is kept."""
    values = np.asarray(rewards, dtype=np.float64).reshape(-1)
    done = np.asarray(terminals, dtype=np.float64).reshape(-1)
    if values.shape[0] != done.shape[0]:
        raise ValueError("rewards and terminals must share length")
    returns: list[float] = []
    total = 0.0
    for reward, flag in zip(values, done):
        total += float(reward)
        if flag > 0.0:
            returns.append(total)
            total = 0.0
    if values.size and done[-1] <= 0.0:
        returns.append(total)
    return np.asarray(returns, dtype=np.float64)


def standardize_locomotion_rewards(rewards: np.ndarray, terminals: np.ndarray) -> np.ndarray:
    """Appendix B: divide by the best trajectory return minus the worst."""
    returns = trajectory_returns(rewards, terminals)
    if returns.size < 2:
        return np.asarray(rewards, dtype=np.float64).reshape(-1).copy()
    span = float(returns.max() - returns.min())
    if span == 0.0:
        return np.asarray(rewards, dtype=np.float64).reshape(-1).copy()
    return np.asarray(rewards, dtype=np.float64).reshape(-1) / span


def shift_antmaze_rewards(rewards: np.ndarray) -> np.ndarray:
    """Appendix B: subtract 1 from Ant Maze rewards."""
    return np.asarray(rewards, dtype=np.float64).reshape(-1) - 1.0


def prepare_rewards(family: str, rewards: np.ndarray, terminals: np.ndarray) -> np.ndarray:
    if family == "locomotion":
        return standardize_locomotion_rewards(rewards, terminals)
    if family == "antmaze":
        return shift_antmaze_rewards(rewards)
    raise ValueError(f"no reward prep for family {family}")


def _mlp(in_dim: int, hidden: tuple[int, ...], out_dim: int, dropout: float | None) -> nn.Sequential:
    layers: list[nn.Module] = []
    width = int(in_dim)
    for unit in hidden:
        layers.append(nn.Linear(width, int(unit)))
        layers.append(nn.ReLU())
        if dropout is not None:
            layers.append(nn.Dropout(float(dropout)))
        width = int(unit)
    layers.append(nn.Linear(width, int(out_dim)))
    return nn.Sequential(*layers).double()


class GaussianPolicy(nn.Module):
    """Diagonal Gaussian with a state-independent standard deviation. Appendix B."""

    def __init__(self, obs_dim: int, action_dim: int, hidden: tuple[int, ...], dropout: float | None):
        super().__init__()
        self.mean = _mlp(obs_dim, hidden, action_dim, dropout)
        # Appendix B does not state the initial scale. Zero log-std is std 1.
        self.log_std = nn.Parameter(torch.zeros(action_dim, dtype=torch.float64))

    def log_prob(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        mean = self.mean(obs)
        std = self.log_std.exp().expand_as(mean)
        var = std.square()
        return -0.5 * (((action - mean).square() / var) + 2.0 * self.log_std + np.log(2.0 * np.pi)).sum(-1)


class IQLAgent(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hyper: IQLHyperparameters):
        super().__init__()
        self.hyper = hyper
        self.value = _mlp(obs_dim, hyper.hidden, 1, None)
        self.q1 = _mlp(obs_dim + action_dim, hyper.hidden, 1, None)
        self.q2 = _mlp(obs_dim + action_dim, hyper.hidden, 1, None)
        self.q1_target = _mlp(obs_dim + action_dim, hyper.hidden, 1, None)
        self.q2_target = _mlp(obs_dim + action_dim, hyper.hidden, 1, None)
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())
        self.policy = GaussianPolicy(obs_dim, action_dim, hyper.hidden, hyper.dropout)


def _expectile(diff: torch.Tensor, tau: float) -> torch.Tensor:
    """``|τ − 1(u < 0)| u²`` with ``u = Q − V``. Appendix, expectile definition."""
    weight = torch.where(diff < 0, 1.0 - tau, torch.full_like(diff, tau))
    return (weight * diff.square()).mean()


@dataclass(frozen=True)
class IQLTrainResult:
    steps: int
    value_loss: float
    q_loss: float
    actor_loss: float
    agent: IQLAgent


def train_iql(
    observations: np.ndarray,
    actions: np.ndarray,
    next_observations: np.ndarray,
    rewards: np.ndarray,
    terminals: np.ndarray,
    hyper: IQLHyperparameters,
    *,
    seed: int,
    steps: int,
    batch_size: int = CODE_BATCH_SIZE,
    device: str = "cpu",
) -> IQLTrainResult:
    """Fit Eq. (5), Eq. (6), and Eq. (7). One step updates V, both Qs, the target, then the actor.

    Section 4.3 allows concurrent policy extraction. The actor learning rate follows
    a cosine schedule over ``steps``. Appendix B does not state the cosine floor;
    PyTorch's ``CosineAnnealingLR`` default floor of 0 is used. Batch indices are a
    subset without replacement. Appendix B does not state the sampler.
    """
    obs = np.asarray(observations, dtype=np.float64)
    act = np.asarray(actions, dtype=np.float64)
    nxt = np.asarray(next_observations, dtype=np.float64)
    rew = np.asarray(rewards, dtype=np.float64).reshape(-1)
    done = np.asarray(terminals, dtype=np.float64).reshape(-1)
    n = int(rew.shape[0])
    if min(obs.shape[0], act.shape[0], nxt.shape[0], done.shape[0]) != n:
        raise ValueError("IQL arrays must share the transition axis")
    torch.manual_seed(int(seed))
    agent = IQLAgent(obs.shape[-1], act.shape[-1], hyper).to(device)
    q_params = list(agent.q1.parameters()) + list(agent.q2.parameters())
    opt_v = torch.optim.Adam(agent.value.parameters(), lr=hyper.lr)
    opt_q = torch.optim.Adam(q_params, lr=hyper.lr)
    opt_pi = torch.optim.Adam(agent.policy.parameters(), lr=hyper.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt_pi, T_max=max(int(steps), 1))
    generator = np.random.Generator(np.random.PCG64(int(seed)))
    batch = min(int(batch_size), n)
    last_v = last_q = last_pi = 0.0
    for _ in range(int(steps)):
        choice = generator.choice(n, size=batch, replace=False)
        s = torch.as_tensor(obs[choice], device=device)
        a = torch.as_tensor(act[choice], device=device)
        sp = torch.as_tensor(nxt[choice], device=device)
        r = torch.as_tensor(rew[choice], device=device)
        d = torch.as_tensor(done[choice], device=device)
        sa = torch.cat([s, a], dim=-1)
        with torch.no_grad():
            q_min = torch.minimum(agent.q1_target(sa), agent.q2_target(sa)).squeeze(-1)
        diff = q_min - agent.value(s).squeeze(-1)
        loss_v = _expectile(diff, hyper.expectile)
        opt_v.zero_grad()
        loss_v.backward()
        opt_v.step()
        with torch.no_grad():
            target = r + hyper.discount * (1.0 - d) * agent.value(sp).squeeze(-1)
        loss_q = (agent.q1(sa).squeeze(-1) - target).square().mean()
        loss_q = loss_q + (agent.q2(sa).squeeze(-1) - target).square().mean()
        opt_q.zero_grad()
        loss_q.backward()
        opt_q.step()
        with torch.no_grad():
            for online, target_net in ((agent.q1, agent.q1_target), (agent.q2, agent.q2_target)):
                for dest, src in zip(target_net.parameters(), online.parameters()):
                    dest.mul_(1.0 - hyper.polyak).add_(src, alpha=hyper.polyak)
            q_pi = torch.minimum(agent.q1_target(sa), agent.q2_target(sa)).squeeze(-1)
            advantage = hyper.temperature * (q_pi - agent.value(s).squeeze(-1))
            weight = torch.exp(advantage).clamp(max=hyper.advantage_clip)
        log_prob = agent.policy.log_prob(s, a)
        loss_pi = -(weight * log_prob).mean()
        opt_pi.zero_grad()
        loss_pi.backward()
        opt_pi.step()
        schedule.step()
        last_v = float(loss_v.detach())
        last_q = float(loss_q.detach())
        last_pi = float(loss_pi.detach())
    return IQLTrainResult(int(steps), last_v, last_q, last_pi, agent)
