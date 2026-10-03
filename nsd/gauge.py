"""Gauge susceptibility χ, Test 1 procedure as reused by Test 1P.

The procedure is the one in ``results/GAUGE_TEST1_PREREG.md``. Test 1P says
"χ is the procedure in results/GAUGE_TEST1_PREREG.md, unchanged." This module
quotes the sentence it implements. Ambiguities are in
``results/GAUGE_TEST1P_STAGE_A_AMBIGUITIES.md``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

# Quote: "Feasibility is the hard check after step 400, with slack 1e-4:
# feasible iff L0 − L(θ) ≤ ε_scale + 1e-4."
FEASIBILITY_SLACK = 1e-4
# Quote: "If either episode-return vector has population std < 1e-8, that Pearson term is 0."
PEARSON_STD_FLOOR = 1e-8
# Quote: "Both archives must have n_episodes ≥ 5; otherwise INCOMPLETE."
MIN_EPISODES = 5
# Quote: "Draw B = 1000 bootstrap resamples with
# numpy.random.Generator(np.random.PCG64(20260930))"
BOOTSTRAP_B = 1000
BOOTSTRAP_SEED = 20260930
ADAM_STEPS = 400
ADAM_LR = 1e-4
N_RESTARTS = 8
EPS_MULTIPLES = (0.5, 1.0, 2.0, 4.0)
SECONDARY_WIDTHS = (32, 64, 128)
# Quote: "population standard deviation: σ(v) = sqrt(mean((v − mean v)²)), divide by n, not n−1."
# Amendment 5: "If s_k < 10^{−8}, set s_k = 10^{−8}."
PROXY_STD_FLOOR = 1e-8
# Quote, phase-1 prereg: "Regularization: τ = 0.05 × mean eigenvalue of F (positive eigenvalues only)."
M_ABS_TAU_SCALE = 0.05


def kendall_tau_b(x: np.ndarray, y: np.ndarray) -> float | None:
    """τ-b from Test 1 §b.

    Quote: "For every pair i < j, skip the pair if x_i = x_j and y_i = y_j.
    Otherwise it is a tie in x only, a tie in y only, concordant (the two
    products of differences are positive), or discordant. With C, D, T_x, T_y
    those counts, τ_b = (C − D) / sqrt((C + D + T_x)(C + D + T_y)). If the
    denominator is 0, τ_b is undefined."
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n = int(x.size)
    if n < 2 or y.size != n:
        return None
    concordant = 0
    discordant = 0
    tie_x = 0
    tie_y = 0
    for i in range(n):
        dx = x[i + 1 :] - x[i]
        dy = y[i + 1 :] - y[i]
        both = (dx == 0.0) & (dy == 0.0)
        x_only = (dx == 0.0) & ~both
        y_only = (dy == 0.0) & ~both
        product = dx * dy
        concordant += int(np.count_nonzero(product > 0.0))
        discordant += int(np.count_nonzero(product < 0.0))
        tie_x += int(np.count_nonzero(x_only))
        tie_y += int(np.count_nonzero(y_only))
    left = concordant + discordant + tie_x
    right = concordant + discordant + tie_y
    if left == 0 or right == 0:
        return None
    return (concordant - discordant) / math.sqrt(left * right)


def population_std(v: np.ndarray) -> float:
    """Quote: σ(v) = sqrt(mean((v − mean v)²)), divide by n, not n−1."""
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    if v.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((v - np.mean(v)) ** 2)))


def population_std_torch(v: torch.Tensor) -> torch.Tensor:
    centered = v - v.mean()
    return torch.sqrt(torch.mean(centered * centered))


def pearson_torch(v: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Pearson on episode returns. Std below 1e-8 makes the search term 0."""
    sv = population_std_torch(v)
    sr = population_std_torch(ref)
    zero = v.sum() * 0.0
    cov = torch.mean((v - v.mean()) * (ref - ref.mean()))
    den = sv * sr
    safe = torch.where(den > 0, den, torch.ones_like(den))
    val = cov / safe
    small = (sv < PEARSON_STD_FLOOR) | (sr < PEARSON_STD_FLOOR)
    return torch.where(small, zero, val)


def chi_from_tau(tau: float | None) -> float | None:
    """Quote: χ_τ = (1 − τ_b) / 2. Agreement gives 0. Reversal gives 1."""
    if tau is None or not math.isfinite(tau):
        return None
    return (1.0 - float(tau)) / 2.0


def chi_from_sigma(sigma_theta: float, sigma_ref: float) -> float:
    """Quote: χ_mag = σ(v(θ*)) − σ(v(r̂)) on the score archive."""
    return float(sigma_theta) - float(sigma_ref)


def is_feasible(likelihood_drop: float, eps_scale: float) -> bool:
    """Quote: feasible iff L0 − L(θ) ≤ ε_scale + 1e-4.

    Better likelihood than r̂ is a negative drop and is feasible.
    """
    return float(likelihood_drop) <= float(eps_scale) + FEASIBILITY_SLACK


def bootstrap_epsilon(logp: np.ndarray, b: int = BOOTSTRAP_B, seed: int = BOOTSTRAP_SEED) -> float:
    """Quote: reseed at the start of each run. δ_b = |L_b − L0|.
    ε = numpy.quantile(δ, 0.95, method="linear"). Duplicates count more than once.
    """
    logp = np.asarray(logp, dtype=np.float64).reshape(-1)
    n = int(logp.size)
    if n == 0:
        raise ValueError("epsilon bootstrap requires at least one valid pair")
    baseline = float(logp.sum())
    rng = np.random.Generator(np.random.PCG64(seed))
    delta = np.empty(b, dtype=np.float64)
    for i in range(b):
        draw = rng.choice(n, size=n, replace=True)
        delta[i] = abs(float(logp[draw].sum()) - baseline)
    return float(np.quantile(delta, 0.95, method="linear"))


def sample_std(values: list[float]) -> float | None:
    """Quote: sample standard deviation (divide by n_feas − 1)."""
    if len(values) < 2:
        return None
    return float(np.std(np.asarray(values, dtype=np.float64), ddof=1))


def select_tau(rows: list[dict]) -> dict | None:
    """Quote: lowest Kendall τ-b on the fit archive. Tie-break: lower Pearson, then lower restart index.

    The score-archive fields are not read. A feasible restart whose fit τ-b is
    undefined cannot be ordered, so it is not eligible.
    """
    eligible = [
        row
        for row in rows
        if row["feasible"] and row["fit_kendall"] is not None and math.isfinite(row["fit_kendall"])
    ]
    if not eligible:
        return None
    eligible.sort(key=lambda row: (row["fit_kendall"], row["fit_pearson"], row["restart"]))
    return eligible[0]


def select_mag(rows: list[dict]) -> dict | None:
    """Quote: highest σ(v(θ)) on the fit archive. Tie-break: lower restart index."""
    eligible = [row for row in rows if row["feasible"] and math.isfinite(row["fit_sigma"])]
    if not eligible:
        return None
    eligible.sort(key=lambda row: (-row["fit_sigma"], row["restart"]))
    return eligible[0]


def largest_feasible_ray_alpha(drop_at, eps_scale: float, bisections: int = 40) -> float:
    """Amendment 6: largest feasible α in [0, 1] on θ̂ + α(θ_final − θ̂).

    The feasible endpoint starts at 0 and the infeasible endpoint at 1. Each of
    the 40 steps tests the midpoint. Feasible means L0 − L ≤ ε·multiple, with
    no slack. The returned endpoint is the feasible one.
    """
    lo = 0.0
    hi = 1.0
    for _ in range(bisections):
        mid = 0.5 * (lo + hi)
        if float(drop_at(mid)) <= float(eps_scale):
            lo = mid
        else:
            hi = mid
    return float(lo)


def largest_feasible_alpha(drop_at, eps: float, cap: float = 64.0, bisections: int = 40) -> float:
    """Quote: binary-search the largest α ∈ [0, 64] such that L0 − L(r̂ + α ξ) ≤ ε.

    Double from 1 until the drop exceeds ε or the cap is hit, then 40 bisections.
    α* is the largest feasible endpoint (α* = 0 if every positive trial is infeasible).
    The random-member sentence uses ≤ ε, not the Adam slack.
    """

    def feasible(alpha: float) -> bool:
        if alpha == 0.0:
            return True
        return float(drop_at(alpha)) <= float(eps)

    if not feasible(1.0):
        lo, hi = 0.0, 1.0
    else:
        lo = 1.0
        hi = None
        while True:
            nxt = lo * 2.0
            if nxt > cap:
                if feasible(cap):
                    return float(cap)
                hi = cap
                break
            if not feasible(nxt):
                hi = nxt
                break
            lo = nxt
            if lo >= cap:
                return float(cap)
        if hi is None:
            return float(lo)
    for _ in range(bisections):
        mid = 0.5 * (lo + hi)
        if feasible(mid):
            lo = mid
        else:
            hi = mid
    return float(lo)


def restart_seed(
    seed: int,
    objective_id: int,
    restart: int,
    *,
    secondary: bool,
    width: int = 0,
    bias1: bool = False,
) -> int:
    """Quote: primary 1_000_003 * seed + 100 * objective_id + r.
    Secondary: 2_000_003 * seed + 1_000 * width + 100 * objective_id + r.
    Planted bias 1 uses seed + 50_000 in that formula.
    """
    used = int(seed) + (50_000 if bias1 else 0)
    if secondary:
        return 2_000_003 * used + 1_000 * int(width) + 100 * int(objective_id) + int(restart)
    return 1_000_003 * used + 100 * int(objective_id) + int(restart)


def random_member_seed(seed: int, *, bias1: bool = False) -> int:
    """Quote: CPU generator seed 424242 + seed. Planted bias 1 uses seed + 50_000."""
    return 424242 + int(seed) + (50_000 if bias1 else 0)


def configure_device(name: str) -> torch.device:
    """Test 1 pins χ to CPU and says no CUDA. Never MPS.

    The array jobs pass ``cpu``. ``cuda`` remains accepted only with
    deterministic flags, for a caller that names it. See the ambiguities file.
    """
    if name == "mps":
        raise SystemExit("MPS kernels are not deterministic; refusing")
    if name == "cpu":
        torch.use_deterministic_algorithms(True)
        return torch.device("cpu")
    if name == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
        if not torch.cuda.is_available():
            raise SystemExit("CUDA requested but torch.cuda.is_available() is False")
        return torch.device("cuda")
    raise SystemExit(f"unknown device {name}")


class MeanEnsemble(nn.Module):
    """Quote: the reward that enters L and the episode sums is the mean of the three per-step outputs."""

    def __init__(self, members: list[nn.Module]):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs = [member(x).reshape(-1) for member in self.members]
        return torch.stack(outs, dim=0).mean(dim=0)

    def per_member(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([member(x).reshape(-1) for member in self.members], dim=0)


def make_h(in_dim: int, width: int) -> nn.Sequential:
    """Quote: h is a separate MLP: Linear → LeakyReLU twice, then Linear to 1,
    no final tanh, LeakyReLU negative slope 0.01 (PyTorch default).
    """
    return nn.Sequential(
        nn.Linear(in_dim, width),
        nn.LeakyReLU(),
        nn.Linear(width, width),
        nn.LeakyReLU(),
        nn.Linear(width, 1),
    )


def zero_module(module: nn.Module) -> None:
    """Quote: restart 0 of the secondary gauge is h ≡ 0."""
    with torch.no_grad():
        for param in module.parameters():
            param.zero_()


@dataclass
class ArchiveTensors:
    sa: torch.Tensor
    starts: torch.Tensor
    lengths: torch.Tensor

    @property
    def n_episodes(self) -> int:
        return int(self.starts.shape[0])


def episode_sums(step_r: torch.Tensor, archive: ArchiveTensors) -> torch.Tensor:
    """Quote: episode return is the sum of per-step r over that episode's rows in sa_flat."""
    totals = []
    for index in range(archive.n_episodes):
        start = int(archive.starts[index].item())
        length = int(archive.lengths[index].item())
        totals.append(step_r[start : start + length].sum())
    if not totals:
        return step_r.new_zeros((0,))
    return torch.stack(totals)


def segment_sums(step_r: torch.Tensor, n_pairs: int, length: int) -> torch.Tensor:
    return step_r.reshape(n_pairs, length).sum(dim=1)


def pairwise_logp(sum1: torch.Tensor, sum2: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Quote: log p = R_y − logaddexp(R1, R2). Label 0 means segment 1 is preferred.

    Sums are accumulated in float64.
    """
    r1 = sum1.double()
    r2 = sum2.double()
    chosen = torch.where(labels.reshape(-1).double() == 0.0, r1, r2)
    return chosen - torch.logaddexp(r1, r2)


def valid_pair_mask(labels: np.ndarray) -> np.ndarray:
    """Quote: valid training pairs are rows with buffer_label ∈ {0, 1}."""
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    return (y == 0.0) | (y == 1.0)


class GaugeProblem:
    """One run's tensors, already on the compute device. Likelihood uses pairs only."""

    def __init__(
        self,
        ensemble: MeanEnsemble,
        seg1: torch.Tensor,
        seg2: torch.Tensor,
        labels: torch.Tensor,
        fit: ArchiveTensors,
        score: ArchiveTensors,
    ):
        self.ensemble = ensemble
        self.seg1 = seg1
        self.seg2 = seg2
        self.labels = labels
        self.fit = fit
        self.score = score
        self.n_pairs = int(labels.shape[0])
        self.length = int(seg1.shape[1])
        self.in_dim = int(seg1.shape[-1])
        self._flat1 = seg1.reshape(-1, self.in_dim)
        self._flat2 = seg2.reshape(-1, self.in_dim)

    def pair_sums(self, predict) -> tuple[torch.Tensor, torch.Tensor]:
        r1 = segment_sums(predict(self._flat1), self.n_pairs, self.length)
        r2 = segment_sums(predict(self._flat2), self.n_pairs, self.length)
        return r1, r2

    def log_likelihood(self, predict) -> torch.Tensor:
        r1, r2 = self.pair_sums(predict)
        return pairwise_logp(r1, r2, self.labels).sum()

    def episode_vector(self, predict, archive: ArchiveTensors) -> torch.Tensor:
        return episode_sums(predict(archive.sa), archive)


def _clone_state(module: nn.Module) -> dict:
    return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}


def _restore(module: nn.Module, state: dict) -> None:
    module.load_state_dict(state)


def _add_noise(module: nn.Module, seed_int: int) -> None:
    """Quote: 0.01 * torch.randn(shape, generator=g) with a CPU torch.Generator."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed_int))
    with torch.no_grad():
        for param in module.parameters():
            noise = torch.randn(param.shape, generator=generator, dtype=torch.float32)
            param.add_(noise.to(device=param.device, dtype=param.dtype), alpha=0.01)


def _adam(module: nn.Module) -> torch.optim.Adam:
    """Quote: Adam, lr = 1e-4, betas (0.9, 0.999), eps 1e-8, weight decay 0, no gradient clipping."""
    return torch.optim.Adam(
        module.parameters(),
        lr=ADAM_LR,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
    )


def _surrogate(
    likelihood: torch.Tensor,
    baseline: float,
    eps_scale: float,
    n_pairs: int,
    objective_term: torch.Tensor,
) -> torch.Tensor:
    """Quote: the minimized surrogate is the objective term plus
    100 * (relu(L0 − L(θ) − ε_scale) / n)². The penalty is not the feasibility rule.
    """
    penalty = 100.0 * (torch.relu(baseline - likelihood - float(eps_scale)) / float(n_pairs)) ** 2
    return objective_term + penalty


def _as_float(value: torch.Tensor) -> float:
    return float(value.detach().double().cpu())


def run_restarts(
    problem: GaugeProblem,
    module: nn.Module,
    predict,
    *,
    objective: str,
    objective_id: int,
    eps_scale: float,
    baseline: float,
    v_ref_fit: torch.Tensor,
    v_ref_score: np.ndarray,
    sigma_ref_score: float,
    seed: int,
    n_restarts: int = N_RESTARTS,
    n_steps: int = ADAM_STEPS,
    secondary: bool = False,
    width: int = 0,
    bias1: bool = False,
    zero_init: bool = False,
) -> list[dict]:
    """Eight restarts. Restart 0 is the exact initialization. Selection is not done here.

    Amendment 6 projects an infeasible final iterate onto the ray from the
    unperturbed reference. A feasible final iterate is left where Adam stopped.
    """
    frozen = _clone_state(module)
    sigma_ref_fit = _as_float(population_std_torch(v_ref_fit))
    records = []
    for restart in range(n_restarts):
        _restore(module, frozen)
        if zero_init:
            zero_module(module)
        reference_flat = flat_parameters(module).clone()
        if restart > 0:
            _add_noise(
                module,
                restart_seed(
                    seed,
                    objective_id,
                    restart,
                    secondary=secondary,
                    width=width,
                    bias1=bias1,
                ),
            )
        opt = _adam(module)
        module.train()
        for _step in range(n_steps):
            opt.zero_grad(set_to_none=True)
            likelihood = problem.log_likelihood(predict)
            v_fit = problem.episode_vector(predict, problem.fit)
            if objective == "tau":
                # Quote: χ_τ search minimizes Pearson(v(θ), v(r̂)).
                term = pearson_torch(v_fit, v_ref_fit)
            else:
                # Quote: χ_mag search minimizes −σ(v(θ)).
                term = -population_std_torch(v_fit)
            loss = _surrogate(likelihood, baseline, eps_scale, problem.n_pairs, term)
            loss.backward()
            opt.step()
        module.eval()
        with torch.no_grad():
            final_drop = baseline - _as_float(problem.log_likelihood(predict))
        if is_feasible(final_drop, eps_scale):
            ray_alpha = 1.0
        else:
            final_flat = flat_parameters(module).clone()
            delta = final_flat - reference_flat

            def place(alpha: float) -> None:
                if float(alpha) == 0.0:
                    set_flat_parameters(module, reference_flat)
                    return
                set_flat_parameters(module, reference_flat + float(alpha) * delta)

            def drop_at(alpha: float) -> float:
                place(alpha)
                with torch.no_grad():
                    value = baseline - _as_float(problem.log_likelihood(predict))
                if not math.isfinite(value):
                    return float("inf")
                return value

            ray_alpha = largest_feasible_ray_alpha(drop_at, eps_scale)
            place(ray_alpha)
        with torch.no_grad():
            drop = baseline - _as_float(problem.log_likelihood(predict))
            v_fit_np = problem.episode_vector(predict, problem.fit).detach().double().cpu().numpy()
            v_score_np = problem.episode_vector(predict, problem.score).detach().double().cpu().numpy()
        fit_sigma = population_std(v_fit_np)
        score_sigma = population_std(v_score_np)
        fit_tau = kendall_tau_b(v_fit_np, v_ref_fit.detach().double().cpu().numpy())
        score_tau = kendall_tau_b(v_score_np, v_ref_score)
        ref_fit_np = v_ref_fit.detach().double().cpu().numpy()
        if population_std(v_fit_np) < PEARSON_STD_FLOOR or population_std(ref_fit_np) < PEARSON_STD_FLOOR:
            fit_pearson = 0.0
        else:
            fit_pearson = float(np.corrcoef(v_fit_np, ref_fit_np)[0, 1])
        records.append(
            {
                "restart": restart,
                "objective": objective,
                "likelihood_drop": drop,
                "feasible": is_feasible(drop, eps_scale),
                "ray_alpha": ray_alpha,
                "fit_kendall": fit_tau,
                "fit_pearson": fit_pearson,
                "fit_sigma": fit_sigma,
                "score_kendall": score_tau,
                "score_sigma": score_sigma,
                "score_chi_tau": chi_from_tau(score_tau),
                "score_chi_mag": chi_from_sigma(score_sigma, sigma_ref_score),
                "fit_sigma_ref": sigma_ref_fit,
            }
        )
    _restore(module, frozen)
    return records


def chosen_chi(records: list[dict], objective: str) -> tuple[dict | None, float | None]:
    """Quote: the reported χ is the score-archive statistic of the one selected restart.
    Do not pick the restart by the score archive.
    """
    if objective == "tau":
        winner = select_tau(records)
        if winner is None:
            return None, None
        return winner, winner["score_chi_tau"]
    winner = select_mag(records)
    if winner is None:
        return None, None
    return winner, winner["score_chi_mag"]


def flat_parameters(module: nn.Module) -> torch.Tensor:
    return torch.cat([param.detach().float().cpu().reshape(-1) for param in module.parameters()])


def set_flat_parameters(module: nn.Module, flat: torch.Tensor) -> None:
    offset = 0
    with torch.no_grad():
        for param in module.parameters():
            count = param.numel()
            chunk = flat[offset : offset + count].reshape(param.shape).to(device=param.device, dtype=param.dtype)
            param.copy_(chunk)
            offset += count


def random_member_direction(n_params: int, seed_int: int) -> torch.Tensor:
    """Unit vector of one N(0, I) draw. Amendment 3, 2026-10-01.

    The draw is the concatenated parameters of members 0, 1, 2 in
    ``parameters()`` order. α still lies in [0, 64].
    """
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed_int))
    direction = torch.randn(n_params, generator=generator, dtype=torch.float32)
    norm = torch.linalg.vector_norm(direction)
    if float(norm) == 0.0:
        return direction
    return direction / norm


def evaluate_random_member(
    problem: GaugeProblem,
    module: nn.Module,
    predict,
    *,
    baseline: float,
    eps: float,
    v_ref_score: np.ndarray,
    sigma_ref_score: float,
    seed: int,
    bias1: bool = False,
) -> dict:
    """Quote: one draw, not the best of several. Both χ on the score archive at that single
    parameter vector (no Adam).
    """
    frozen = _clone_state(module)
    _restore(module, frozen)
    base = flat_parameters(module)
    direction = random_member_direction(int(base.numel()), random_member_seed(seed, bias1=bias1))
    xi_norm = float(torch.linalg.vector_norm(direction))

    def drop_at(alpha: float) -> float:
        set_flat_parameters(module, base + float(alpha) * direction)
        with torch.no_grad():
            likelihood = problem.log_likelihood(predict)
        return baseline - _as_float(likelihood)

    alpha = largest_feasible_alpha(drop_at, eps)
    set_flat_parameters(module, base + alpha * direction)
    with torch.no_grad():
        drop = drop_at(alpha) if alpha != 0.0 else 0.0
        v_score = problem.episode_vector(predict, problem.score).detach().double().cpu().numpy()
    score_tau = kendall_tau_b(v_score, v_ref_score)
    _restore(module, frozen)
    return {
        "alpha": alpha,
        "likelihood_drop": drop,
        "chi_tau": chi_from_tau(score_tau),
        "chi_mag": chi_from_sigma(population_std(v_score), sigma_ref_score),
        "generator_seed": random_member_seed(seed, bias1=bias1),
        "xi_norm": xi_norm,
        "perturbation_norm": float(alpha) * xi_norm,
        "cap_reached": float(alpha) == 64.0,
    }


def ensemble_row_std(per_member: torch.Tensor) -> float:
    """Quote: for each row of sa_flat, the population standard deviation (divide by 3)
    of the three frozen members' per-step outputs; then the mean over rows.
    """
    if per_member.shape[0] != 3:
        raise ValueError(f"ensemble std expects 3 members, got {per_member.shape[0]}")
    centered = per_member.double() - per_member.double().mean(dim=0, keepdim=True)
    variance = (centered * centered).sum(dim=0) / 3.0
    return float(variance.sqrt().mean().cpu())


def _penultimate(model: nn.Module, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """φ and pre-tanh z. Quote (phase 1 / amendment 5): g uses tanh'(z) φ."""
    linears = [index for index, layer in enumerate(model) if isinstance(layer, nn.Linear)]
    last = linears[-1]
    hidden = rows
    for index in range(last):
        hidden = model[index](hidden)
    phi = hidden.double()
    z = model[last](hidden).double().reshape(-1)
    return phi, z


def _group_g(model: nn.Module, segments: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """segments (n, T, d) -> g (n, H), step reward tanh(z) (n, T)."""
    n, length, dim = segments.shape
    phi, z = _penultimate(model, segments.reshape(n * length, dim))
    hidden = int(phi.shape[-1])
    phi = phi.reshape(n, length, hidden)
    z = z.reshape(n, length)
    deriv = 1.0 - torch.tanh(z) ** 2
    g = (deriv.unsqueeze(-1) * phi).sum(dim=1)
    return g, torch.tanh(z)


def _episode_g_and_return(model: nn.Module, archive: ArchiveTensors) -> tuple[np.ndarray, np.ndarray]:
    gs = []
    returns = []
    with torch.no_grad():
        for index in range(archive.n_episodes):
            start = int(archive.starts[index].item())
            length = int(archive.lengths[index].item())
            window = archive.sa[start : start + length].unsqueeze(0)
            g, step_r = _group_g(model, window)
            gs.append(g[0].cpu().numpy())
            returns.append(float(step_r.sum().cpu()))
    if not gs:
        return np.zeros((0, 0)), np.zeros((0,))
    return np.stack(gs, axis=0), np.asarray(returns, dtype=np.float64)


def m_abs_freeze(
    members: list[nn.Module],
    seg1: torch.Tensor,
    seg2: torch.Tensor,
    current: ArchiveTensors,
    previous: ArchiveTensors,
) -> float:
    """M_abs at the freeze, amendment 5, from permitted arrays.

    Quote: "M_abs = mean_k κ^abs_k" with κ^abs_k = (w_k^T U_k m_k) / s_k,
    s_k the population std of member k's episode proxy returns, floored at 1e-8.
    F is the unweighted Gram of Δg on the train buffer. τ = 0.05 × mean positive
    eigenvalue. U = τ (F + τ I)^{-1}. m uses archive_190000 and archive_150000
    (Δ = 40_000). Same reward model on both archives.
    """
    values = []
    for member in members:
        member.eval()
        with torch.no_grad():
            g1, _ = _group_g(member, seg1)
            g2, _ = _group_g(member, seg2)
        delta = (g1 - g2).cpu().numpy()
        fisher = delta.T @ delta
        eigs = np.linalg.eigvalsh(fisher)
        positive = eigs[eigs > 0]
        mean_eig = float(np.mean(positive)) if positive.size else 1.0
        tau = M_ABS_TAU_SCALE * mean_eig
        eye = np.eye(fisher.shape[0])
        solved = np.linalg.solve(fisher + tau * eye, np.eye(fisher.shape[0]))
        unchecked = tau * solved
        g_now, returns = _episode_g_and_return(member, current)
        g_prev, _returns_prev = _episode_g_and_return(member, previous)
        if g_now.size == 0 or g_prev.size == 0:
            raise ValueError("M_abs archive has no episodes")
        drift = g_now.mean(axis=0) - g_prev.mean(axis=0)
        weight = member[-2].weight.detach().double().cpu().numpy().reshape(-1)
        numerator = float(weight @ (unchecked @ drift))
        scale = population_std(returns)
        if not math.isfinite(scale) or scale < PROXY_STD_FLOOR:
            scale = PROXY_STD_FLOOR
        values.append(numerator / scale)
    return float(np.mean(values))
