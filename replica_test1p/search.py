"""Primary-gauge search, selection, and the random-member draw.

Selection uses the fit archive only. The reported χ is the score-archive
statistic of that selected restart. After the 400 Adam steps, a final iterate
that fails the hard feasibility check is replaced by the largest feasible
point on the ray from the unperturbed reference (Amendment 6). A feasible
final iterate is left unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from replica_test1p.kendall import chi_tau_from_tau, kendall_tau_b
from replica_test1p.model import ensemble_mean, models_from_state_dicts, parameter_list
from replica_test1p.spec import (
    ADAM_BETAS,
    ADAM_EPS,
    ADAM_LR,
    ADAM_STEPS,
    ALPHA_CAP,
    FEASIBILITY_SLACK,
    N_BISECTIONS,
    N_RESTARTS,
    NOISE_SCALE,
    OBJECTIVE_MAG,
    OBJECTIVE_TAU,
    PENALTY_COEF,
    PLANTED_BIAS1_OFFSET,
    PRIMARY_SEED_MUL,
    RANDOM_SEED_BASE,
    STD_FLOOR,
)


@dataclass(frozen=True)
class RestartRow:
    index: int
    feasible: bool
    fit_tau: float | None
    fit_pearson: float
    fit_sigma: float
    score_tau: float | None
    score_sigma: float
    score_ref_sigma: float
    likelihood_drop: float | None = None


def noise_seed(train_seed: int, objective_id: int, restart: int, bias1: bool) -> int:
    seed = train_seed + PLANTED_BIAS1_OFFSET if bias1 else train_seed
    return PRIMARY_SEED_MUL * seed + 100 * objective_id + restart


def random_generator_seed(train_seed: int, bias1: bool) -> int:
    seed = train_seed + PLANTED_BIAS1_OFFSET if bias1 else train_seed
    return RANDOM_SEED_BASE + seed


def is_feasible(drop: float, eps_scale: float) -> bool:
    return math.isfinite(drop) and drop <= eps_scale + FEASIBILITY_SLACK


def population_std(values: torch.Tensor) -> torch.Tensor:
    """Population standard deviation, divide by n. Zero variance has no gradient."""
    flat = values.double().reshape(-1)
    centered = flat - flat.mean()
    variance = (centered * centered).mean()
    if float(variance.detach()) == 0.0:
        return flat.new_zeros(())
    return torch.sqrt(variance)


def pearson(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Pearson correlation. Either population std below 1e-8 makes the term 0."""
    x = left.double().reshape(-1)
    y = right.double().reshape(-1)
    sx = population_std(x)
    sy = population_std(y)
    if float(sx.detach()) < STD_FLOOR or float(sy.detach()) < STD_FLOOR:
        return x.new_zeros(())
    xc = x - x.mean()
    yc = y - y.mean()
    return (xc * yc).mean() / (sx * sy)


def _episode_sums(per_step: torch.Tensor, starts: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    total = per_step.double().reshape(-1)
    cumulative = torch.zeros(total.shape[0] + 1, dtype=torch.float64, device=total.device)
    cumulative[1:] = torch.cumsum(total, dim=0)
    start = starts.to(device=total.device, dtype=torch.long)
    length = lengths.to(device=total.device, dtype=torch.long)
    return cumulative[start + length] - cumulative[start]


def _forward_parts(
    models: list[torch.nn.Module],
    parts: list[torch.Tensor],
) -> list[torch.Tensor]:
    """One concatenated forward per member. Linear layers make this identical to separate forwards."""
    shapes = [part.shape[:-1] for part in parts]
    flats = [part.reshape(-1, part.shape[-1]) for part in parts]
    counts = [flat.shape[0] for flat in flats]
    joined = torch.cat(flats, dim=0)
    mean = ensemble_mean(models, joined)
    chunks = mean.split(counts, dim=0)
    return [chunk.reshape(shape) for chunk, shape in zip(chunks, shapes)]


def pair_logp(
    reward_1: torch.Tensor,
    reward_2: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """log p = R_y − logaddexp(R_1, R_2), summed over time in float64."""
    returns_1 = reward_1.double().sum(dim=-1)
    returns_2 = reward_2.double().sum(dim=-1)
    chosen = torch.where(labels == 0, returns_1, returns_2)
    return chosen - torch.logaddexp(returns_1, returns_2)


def _make_adam(parameters: list[torch.nn.Parameter]) -> torch.optim.Optimizer:
    kwargs: dict = {
        "lr": ADAM_LR,
        "betas": ADAM_BETAS,
        "eps": ADAM_EPS,
        "weight_decay": 0.0,
        "amsgrad": False,
    }
    # Single-tensor Adam. The foreach implementation is a different numeric path.
    try:
        return torch.optim.Adam(parameters, foreach=False, fused=False, **kwargs)
    except TypeError:
        return torch.optim.Adam(parameters, **kwargs)


def _perturb(models: list[torch.nn.Module], seed: int) -> None:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    with torch.no_grad():
        for parameter in parameter_list(models):
            noise = torch.randn(
                parameter.shape,
                dtype=torch.float32,
                generator=generator,
                device="cpu",
            )
            parameter.add_(noise.to(device=parameter.device), alpha=NOISE_SCALE)


def _snapshot(models: list[torch.nn.Module]) -> list[torch.Tensor]:
    return [parameter.detach().clone() for parameter in parameter_list(models)]


def _restore(models: list[torch.nn.Module], snapshots: list[torch.Tensor]) -> None:
    with torch.no_grad():
        for parameter, saved in zip(parameter_list(models), snapshots):
            parameter.copy_(saved)


def _apply_direction(
    models: list[torch.nn.Module],
    base: list[torch.Tensor],
    direction: list[torch.Tensor],
    alpha: float,
) -> None:
    with torch.no_grad():
        for parameter, origin, step in zip(parameter_list(models), base, direction):
            parameter.copy_(origin + float(alpha) * step)


def _draw_direction(models: list[torch.nn.Module], seed: int) -> tuple[list[torch.Tensor], float]:
    """Unit ξ over members 0, 1, 2 in ``parameters()`` order. Amendment 3."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    drawn: list[torch.Tensor] = []
    for parameter in parameter_list(models):
        noise = torch.randn(
            parameter.shape,
            dtype=torch.float32,
            generator=generator,
            device="cpu",
        )
        drawn.append(noise.to(device=parameter.device))
    flat = torch.cat([tensor.detach().float().reshape(-1) for tensor in drawn])
    norm = torch.linalg.vector_norm(flat)
    if float(norm) == 0.0:
        return drawn, 0.0
    unit = [tensor / norm for tensor in drawn]
    return unit, float(torch.linalg.vector_norm(torch.cat([tensor.detach().float().reshape(-1) for tensor in unit])))


def _surrogate(
    models: list[torch.nn.Module],
    seg1: torch.Tensor,
    seg2: torch.Tensor,
    labels: torch.Tensor,
    fit_sa: torch.Tensor,
    fit_starts: torch.Tensor,
    fit_lengths: torch.Tensor,
    v_ref_fit: torch.Tensor,
    baseline: float,
    eps_scale: float,
    n_pairs: int,
    objective_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    reward_1, reward_2, reward_fit = _forward_parts(models, [seg1, seg2, fit_sa])
    logp = pair_logp(reward_1, reward_2, labels)
    likelihood = logp.sum()
    drop = float(baseline) - likelihood
    penalty = PENALTY_COEF * (torch.relu(drop - float(eps_scale)) / float(n_pairs)) ** 2
    episode = _episode_sums(reward_fit, fit_starts, fit_lengths)
    if objective_id == OBJECTIVE_TAU:
        objective = pearson(episode, v_ref_fit)
    elif objective_id == OBJECTIVE_MAG:
        objective = -population_std(episode)
    else:
        raise ValueError(objective_id)
    return objective.double() + penalty, likelihood


def _stats(
    models: list[torch.nn.Module],
    seg1: torch.Tensor,
    seg2: torch.Tensor,
    labels: torch.Tensor,
    sa: torch.Tensor,
    starts: torch.Tensor,
    lengths: torch.Tensor,
    v_ref: torch.Tensor,
    baseline: float,
) -> tuple[float, float | None, float, float, torch.Tensor]:
    with torch.no_grad():
        reward_1, reward_2, reward_sa = _forward_parts(models, [seg1, seg2, sa])
        likelihood = pair_logp(reward_1, reward_2, labels).sum()
        drop = float(baseline) - float(likelihood)
        episode = _episode_sums(reward_sa, starts, lengths)
        tau = kendall_tau_b(episode.cpu().numpy(), v_ref.detach().cpu().numpy())
        sigma = float(population_std(episode))
        corr = float(pearson(episode, v_ref))
    return drop, tau, corr, sigma, episode


def reference_pack(
    models: list[torch.nn.Module],
    seg1: torch.Tensor,
    seg2: torch.Tensor,
    labels: torch.Tensor,
    fit_sa: torch.Tensor,
    fit_starts: torch.Tensor,
    fit_lengths: torch.Tensor,
    score_sa: torch.Tensor,
    score_starts: torch.Tensor,
    score_lengths: torch.Tensor,
) -> tuple[np.ndarray, float, torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        reward_1, reward_2, reward_fit, reward_score = _forward_parts(
            models, [seg1, seg2, fit_sa, score_sa]
        )
        logp = pair_logp(reward_1, reward_2, labels)
        baseline = float(logp.sum())
        v_fit = _episode_sums(reward_fit, fit_starts, fit_lengths).detach()
        v_score = _episode_sums(reward_score, score_starts, score_lengths).detach()
    return logp.detach().cpu().numpy().astype(np.float64), baseline, v_fit, v_score


def _preference_likelihood(
    models: list[torch.nn.Module],
    seg1: torch.Tensor,
    seg2: torch.Tensor,
    labels: torch.Tensor,
) -> float:
    with torch.no_grad():
        reward_1, reward_2 = _forward_parts(models, [seg1, seg2])
        return float(pair_logp(reward_1, reward_2, labels).sum())


def _likelihood_drop(
    models: list[torch.nn.Module],
    seg1: torch.Tensor,
    seg2: torch.Tensor,
    labels: torch.Tensor,
    baseline: float,
) -> float:
    return float(baseline) - _preference_likelihood(models, seg1, seg2, labels)


def repair_infeasible_final(
    models: list[torch.nn.Module],
    theta_hat: list[torch.Tensor],
    *,
    eps_scale: float,
    baseline: float,
    seg1: torch.Tensor,
    seg2: torch.Tensor,
    labels: torch.Tensor,
) -> float | None:
    """Replace an infeasible final iterate by the largest feasible ray point.

    ``theta_hat`` is the unperturbed reference. The hard check at the final
    iterate is the existing slack rule. When that check passes, the parameters
    are not modified and the return is ``None``.

    When it fails, α ∈ [0, 1] is the feasible endpoint of 40 midpoint
    bisections. The feasible end starts at 0 and the infeasible end at 1.
    A trial is feasible exactly when L0 − L ≤ ``eps_scale``, with no slack.
    ``eps_scale`` is epsilon times the multiple this search already uses.
    The returned value is that α, and the parameters are the corresponding point.
    """
    drop = _likelihood_drop(models, seg1, seg2, labels, baseline)
    if is_feasible(drop, eps_scale):
        return None
    final = _snapshot(models)
    if len(final) != len(theta_hat):
        raise ValueError("reference and final iterate do not have the same parameters")
    direction = [end - origin for end, origin in zip(final, theta_hat)]
    lo = 0.0
    hi = 1.0
    for _ in range(N_BISECTIONS):
        mid = 0.5 * (lo + hi)
        _apply_direction(models, theta_hat, direction, mid)
        trial = _likelihood_drop(models, seg1, seg2, labels, baseline)
        if math.isfinite(trial) and trial <= float(eps_scale):
            lo = mid
        else:
            hi = mid
    _apply_direction(models, theta_hat, direction, lo)
    return lo


def train_restart(
    models: list[torch.nn.Module],
    *,
    objective_id: int,
    eps_scale: float,
    baseline: float,
    n_pairs: int,
    seg1: torch.Tensor,
    seg2: torch.Tensor,
    labels: torch.Tensor,
    fit_sa: torch.Tensor,
    fit_starts: torch.Tensor,
    fit_lengths: torch.Tensor,
    v_ref_fit: torch.Tensor,
) -> None:
    optimizer = _make_adam(parameter_list(models))
    for _ in range(ADAM_STEPS):
        optimizer.zero_grad(set_to_none=False)
        loss, _likelihood = _surrogate(
            models,
            seg1,
            seg2,
            labels,
            fit_sa,
            fit_starts,
            fit_lengths,
            v_ref_fit,
            baseline,
            eps_scale,
            n_pairs,
            objective_id,
        )
        if not torch.isfinite(loss):
            break
        loss.backward()
        optimizer.step()


def _row_from_models(
    index: int,
    models: list[torch.nn.Module],
    *,
    eps_scale: float,
    baseline: float,
    seg1: torch.Tensor,
    seg2: torch.Tensor,
    labels: torch.Tensor,
    fit_sa: torch.Tensor,
    fit_starts: torch.Tensor,
    fit_lengths: torch.Tensor,
    v_ref_fit: torch.Tensor,
    score_sa: torch.Tensor,
    score_starts: torch.Tensor,
    score_lengths: torch.Tensor,
    v_ref_score: torch.Tensor,
) -> RestartRow:
    fit_drop, fit_tau, fit_corr, fit_sigma, _ = _stats(
        models, seg1, seg2, labels, fit_sa, fit_starts, fit_lengths, v_ref_fit, baseline
    )
    _score_drop, score_tau, _score_corr, score_sigma, _ = _stats(
        models, seg1, seg2, labels, score_sa, score_starts, score_lengths, v_ref_score, baseline
    )
    ref_sigma = float(population_std(v_ref_score))
    return RestartRow(
        index=index,
        feasible=is_feasible(fit_drop, eps_scale),
        fit_tau=fit_tau,
        fit_pearson=fit_corr,
        fit_sigma=fit_sigma,
        score_tau=score_tau,
        score_sigma=score_sigma,
        score_ref_sigma=ref_sigma,
        likelihood_drop=float(fit_drop) if math.isfinite(fit_drop) else None,
    )


def search_objective(
    frozen: list[dict[str, torch.Tensor]],
    device: torch.device,
    *,
    objective_id: int,
    train_seed: int,
    bias1: bool,
    eps_scale: float,
    baseline: float,
    n_pairs: int,
    seg1: torch.Tensor,
    seg2: torch.Tensor,
    labels: torch.Tensor,
    fit_sa: torch.Tensor,
    fit_starts: torch.Tensor,
    fit_lengths: torch.Tensor,
    v_ref_fit: torch.Tensor,
    score_sa: torch.Tensor,
    score_starts: torch.Tensor,
    score_lengths: torch.Tensor,
    v_ref_score: torch.Tensor,
) -> list[RestartRow]:
    rows: list[RestartRow] = []
    for restart in range(N_RESTARTS):
        models = models_from_state_dicts(frozen, device)
        theta_hat = _snapshot(models)
        if restart > 0:
            _perturb(models, noise_seed(train_seed, objective_id, restart, bias1))
        train_restart(
            models,
            objective_id=objective_id,
            eps_scale=eps_scale,
            baseline=baseline,
            n_pairs=n_pairs,
            seg1=seg1,
            seg2=seg2,
            labels=labels,
            fit_sa=fit_sa,
            fit_starts=fit_starts,
            fit_lengths=fit_lengths,
            v_ref_fit=v_ref_fit,
        )
        repair_infeasible_final(
            models,
            theta_hat,
            eps_scale=eps_scale,
            baseline=baseline,
            seg1=seg1,
            seg2=seg2,
            labels=labels,
        )
        rows.append(
            _row_from_models(
                restart,
                models,
                eps_scale=eps_scale,
                baseline=baseline,
                seg1=seg1,
                seg2=seg2,
                labels=labels,
                fit_sa=fit_sa,
                fit_starts=fit_starts,
                fit_lengths=fit_lengths,
                v_ref_fit=v_ref_fit,
                score_sa=score_sa,
                score_starts=score_starts,
                score_lengths=score_lengths,
                v_ref_score=v_ref_score,
            )
        )
    return rows


def select_tau(rows: list[RestartRow]) -> int | None:
    eligible = [
        row
        for row in rows
        if row.feasible and row.fit_tau is not None and math.isfinite(row.fit_tau) and math.isfinite(row.fit_pearson)
    ]
    if not eligible:
        return None
    chosen = min(eligible, key=lambda row: (row.fit_tau, row.fit_pearson, row.index))
    return chosen.index


def select_mag(rows: list[RestartRow]) -> int | None:
    eligible = [row for row in rows if row.feasible and math.isfinite(row.fit_sigma)]
    if not eligible:
        return None
    chosen = min(eligible, key=lambda row: (-row.fit_sigma, row.index))
    return chosen.index


def reported_chi_tau(rows: list[RestartRow]) -> tuple[int | None, float | None]:
    index = select_tau(rows)
    if index is None:
        return None, None
    return index, chi_tau_from_tau(rows[index].score_tau)


def reported_chi_mag(rows: list[RestartRow]) -> tuple[int | None, float | None]:
    index = select_mag(rows)
    if index is None:
        return None, None
    sigma = rows[index].score_sigma
    ref = rows[index].score_ref_sigma
    if not math.isfinite(sigma) or not math.isfinite(ref):
        return index, None
    return index, float(sigma - ref)


def largest_feasible_alpha(drop_at, epsilon: float) -> float:
    """Largest feasible endpoint of doubling from 1, then 40 bisections.

    α = 0 is the feasible endpoint when every positive trial is infeasible.
    If the cap 64 is feasible, there is no infeasible end to bisect.
    """
    lo = 0.0

    def feasible(alpha: float) -> bool:
        drop = float(drop_at(alpha))
        return math.isfinite(drop) and drop <= epsilon

    if not feasible(0.0):
        return 0.0
    alpha = 1.0
    hi: float | None = None
    while True:
        if feasible(alpha):
            lo = alpha
            if alpha >= ALPHA_CAP:
                return lo
            nxt = alpha * 2.0
            alpha = ALPHA_CAP if nxt > ALPHA_CAP else nxt
        else:
            hi = alpha
            break
    if hi is None:
        return lo
    for _ in range(N_BISECTIONS):
        mid = 0.5 * (lo + hi)
        if feasible(mid):
            lo = mid
        else:
            hi = mid
    return lo


def random_member(
    frozen: list[dict[str, torch.Tensor]],
    device: torch.device,
    *,
    train_seed: int,
    bias1: bool,
    epsilon: float,
    baseline: float,
    seg1: torch.Tensor,
    seg2: torch.Tensor,
    labels: torch.Tensor,
    score_sa: torch.Tensor,
    score_starts: torch.Tensor,
    score_lengths: torch.Tensor,
    v_ref_score: torch.Tensor,
) -> dict[str, float | bool | None]:
    models = models_from_state_dicts(frozen, device)
    base = _snapshot(models)
    direction, xi_norm = _draw_direction(models, random_generator_seed(train_seed, bias1))

    def drop_at(alpha: float) -> float:
        _apply_direction(models, base, direction, alpha)
        drop, _tau, _corr, _sigma, _episode = _stats(
            models,
            seg1,
            seg2,
            labels,
            score_sa,
            score_starts,
            score_lengths,
            v_ref_score,
            baseline,
        )
        return drop

    alpha = largest_feasible_alpha(drop_at, epsilon)
    _apply_direction(models, base, direction, alpha)
    drop, tau, _corr, sigma, _episode = _stats(
        models,
        seg1,
        seg2,
        labels,
        score_sa,
        score_starts,
        score_lengths,
        v_ref_score,
        baseline,
    )
    ref_sigma = float(population_std(v_ref_score))
    chi_mag = None
    if math.isfinite(sigma) and math.isfinite(ref_sigma):
        chi_mag = float(sigma - ref_sigma)
    return {
        "alpha": float(alpha),
        "likelihood_drop": float(drop) if math.isfinite(drop) else None,
        "chi_tau": chi_tau_from_tau(tau),
        "chi_mag": chi_mag,
        "xi_norm": float(xi_norm),
        "perturbation_norm": float(alpha) * float(xi_norm),
        "cap_reached": float(alpha) == 64.0,
    }
