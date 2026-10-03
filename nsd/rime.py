"""RIME update math, copied from CJReinforce/RIME_ICML2024.

docs/RIME_SPEC.md is the lock. Paper equations are not substituted where the
official code differs. Nothing here reads a run directory or starts a job.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

LOG_FLOOR = 1e-8
UNCERTAINTY_CAP = 3.0
FLIPPING_TAU = 0.001
KL_STAT_LR = 0.1
BETA_INIT = 3.0
BETA_MIN = 1.0
THRESHOLD_ALPHA = 0.5
K_DMCONTROL = 60
K_METAWORLD = 600
LEAST_REWARD_UPDATE_DMCONTROL = 15
EARLY_STOP_ACC = 0.98
WARM_START_STEPS = 5
STATE_ENT_COUNT_INIT = 1e-4


def beta_schedule(
    update_step: float,
    beta_init: float = BETA_INIT,
    beta_min: float = BETA_MIN,
    k_code: float = K_DMCONTROL,
) -> float:
    """reward_model_RIME.py get_threshold_beta.

    β(t) = max(β_min, β_init - (β_init - β_min) / k_code * t)
    """
    step = float(update_step)
    return max(
        float(beta_min),
        -(float(beta_init) - float(beta_min)) / float(k_code) * step + float(beta_init),
    )


def upper_threshold(flipping_tau: float = FLIPPING_TAU) -> float:
    """-log(flipping_tau). 0.001 gives ln(1000), the code's stand-in for 3 ln(10)."""
    return float(-np.log(float(flipping_tau)))


def lower_threshold(
    rho_max: float,
    alpha: float,
    beta: float,
    kl_var: float,
    *,
    variance_mode: str = "kl",
    prob_std: float = 0.0,
    log_floor: float = LOG_FLOOR,
    uncertainty_cap: float = UNCERTAINTY_CAP,
) -> tuple[float, float, float]:
    """Return (τ_lower, base, uncertainty) from reward_model_RIME.py 86–93.

    'kl' uses variance and caps the product at 3. 'prob' is uncapped.
    """
    base = float(-np.log(float(rho_max) + float(log_floor)) + float(alpha) * float(rho_max))
    mode = variance_mode.lower()
    if mode == "kl":
        uncertainty = min(float(beta) * float(kl_var), float(uncertainty_cap))
    elif mode == "prob":
        uncertainty = float(beta) * float(prob_std)
    else:
        raise ValueError(f"threshold_variance must be 'kl' or 'prob', got {variance_mode}")
    return base + uncertainty, base, float(uncertainty)


def buffer_prob_std(class0_prob: np.ndarray) -> float:
    """Unbiased std of predict[:, 0], matching torch.std on a 1-D tensor."""
    values = np.asarray(class0_prob, dtype=np.float64).reshape(-1)
    if values.size < 2:
        return float("nan")
    return float(np.std(values, ddof=1))


def preference_cross_entropy(predict: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Code's 'KL': sum_c -target_c log predict_c. reward_model_RIME.py line 84."""
    pred = np.asarray(predict, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    return (-tgt * np.log(pred)).sum(axis=-1)


def targets_from_labels(
    labels: np.ndarray,
    label_margin: float,
    teacher_eps_equal: float,
) -> np.ndarray:
    """Annotation tensor used only for the selection score. Lines 74–82."""
    lab = np.asarray(labels, dtype=np.float64).reshape(-1)
    target = np.zeros((lab.shape[0], 2), dtype=np.float64)
    rows = np.arange(lab.shape[0])
    if label_margin > 0 or teacher_eps_equal > 0:
        temp = np.maximum(lab, 0.0).astype(np.int64)
        target[rows, temp] = 1.0
        mask = lab == -1
        target[mask, :] = 0.5
    else:
        target[rows, lab.astype(np.int64)] = 1.0
    return target


def selection_masks(
    scores: np.ndarray,
    tau_lower: float,
    tau_upper: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """kept, flip, excluded, overlap, trust. Strict inequalities, lines 93 and 98."""
    score = np.asarray(scores, dtype=np.float64).reshape(-1)
    trust = score < float(tau_lower)
    flip = score > float(tau_upper)
    kept = trust & ~flip
    excluded = ~trust & ~flip
    overlap = trust & flip
    return kept, flip, excluded, overlap, trust


def training_indices(trust: np.ndarray, flip: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """concatenate(trust, flip) after the in-place label flip. Lines 104–107."""
    trust_index = np.flatnonzero(np.asarray(trust, dtype=bool))
    flip_index = np.flatnonzero(np.asarray(flip, dtype=bool))
    if trust_index.size == 0 and flip_index.size == 0:
        return np.zeros(0, dtype=np.int64), flip_index
    return np.concatenate([trust_index, flip_index]), flip_index


@dataclass
class KLRunningStats:
    """utils.py RunningMeanStd(mode='fixed', lr=0.1). Initial var is 1, max is 0."""

    mean: float = 0.0
    var: float = 1.0
    max: float = 0.0
    count: int = 0
    lr: float = KL_STAT_LR

    def update(self, data: np.ndarray) -> None:
        values = np.asarray(data, dtype=np.float64).reshape(-1)
        if values.size == 0:
            return
        batch_mean = float(np.mean(values))
        batch_var = float(np.var(values))
        batch_count = int(values.size)
        delta = batch_mean - self.mean
        total = self.count + batch_count
        new_mean = self.mean + delta * self.lr
        new_max = self.max + (float(np.max(values)) - self.max) * self.lr
        second = (
            self.var * self.count
            + batch_var * batch_count
            + (delta**2) * self.count * batch_count / total
        )
        self.mean = float(new_mean)
        self.var = float(second / total)
        self.max = float(new_max)
        self.count = int(total)


def warmup_multiplier(current_step: int, num_warmup_steps: int) -> float:
    """transformers 4.32.0 _get_constant_schedule_with_warmup_lr_lambda."""
    if int(current_step) < int(num_warmup_steps):
        return float(current_step) / float(max(1.0, num_warmup_steps))
    return 1.0


def num_warmup_steps(max_feedback: float, reward_batch: float, least_reward_update: float) -> int:
    """train_RIME.py line 77."""
    return int(1 / 3 * float(max_feedback) / float(reward_batch) * float(least_reward_update) + 0.5)


@dataclass
class StateEntStats:
    """TorchRunningMeanStd as used by sac_RIME, including the mean-update typo.

    utils.py line 258 adds batch_count / total_count instead of multiplying.
    torch.var is unbiased, so batch variance uses ddof=1.
    """

    mean: float = 0.0
    var: float = 1.0
    count: float = STATE_ENT_COUNT_INIT
    ent_min: float = math.inf
    ent_max: float = -math.inf

    @property
    def std(self) -> float:
        return float(math.sqrt(self.var))

    def update(self, data: np.ndarray) -> None:
        values = np.asarray(data, dtype=np.float64).reshape(-1)
        if values.size == 0:
            return
        batch_mean = float(np.mean(values))
        batch_var = float(np.var(values, ddof=1)) if values.size >= 2 else float("nan")
        batch_count = float(values.size)
        hi = float(np.max(values))
        lo = float(np.min(values))
        if hi > self.ent_max:
            self.ent_max = hi
        if lo < self.ent_min:
            self.ent_min = lo
        delta = batch_mean - self.mean
        total = self.count + batch_count
        new_mean = self.mean + delta + batch_count / total
        second = (
            self.var * self.count
            + batch_var * batch_count
            + (delta**2) * self.count * batch_count / total
        )
        self.mean = float(new_mean)
        self.var = float(second / total)
        self.count = float(total)


def reward_model_warm_target(
    entropy: np.ndarray,
    mean: float,
    std: float,
    ent_min: float,
    ent_max: float,
) -> np.ndarray:
    """train_RIME.py 326–328. Not paper Eq. (9)."""
    values = np.asarray(entropy, dtype=np.float64).reshape(-1)
    norm = (values - float(mean)) / float(std)
    ends = (np.array([ent_min, ent_max], dtype=np.float64) - float(mean)) / float(std)
    scale = float(np.max(np.abs(ends)))
    return norm / scale


def critic_intrinsic_target(entropy: np.ndarray, mean: float, std: float) -> np.ndarray:
    """sac_RIME.py 195–197. Clip to [-1, 1], divide by 3 σ, no δ."""
    values = np.asarray(entropy, dtype=np.float64).reshape(-1)
    return np.clip((values - float(mean)) / (3.0 * float(std)), -1.0, 1.0)


def paper_eq9_target(
    entropy: np.ndarray,
    mean: float,
    std: float,
    delta: float = 1e-8,
) -> np.ndarray:
    """Paper Eq. (9). Reference only. Training does not call this."""
    values = np.asarray(entropy, dtype=np.float64).reshape(-1)
    return np.clip((values - float(mean)) / (3.0 * float(std)), -1.0 + delta, 1.0 - delta)


def warm_start_loss(predictions: np.ndarray, target: np.ndarray) -> float:
    """Sum over ensemble members of mean squared error. train_RIME.py 332–334.

    F.mse_loss is the mean of squares, with no factor 1/2. predictions is (E, N)
    or (N,) for a single member.
    """
    pred = np.asarray(predictions, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64).reshape(-1)
    if pred.ndim == 1:
        pred = pred.reshape(1, -1)
    return float(sum(np.mean((pred[member] - tgt) ** 2) for member in range(pred.shape[0])))


def discriminator_precision_recall(
    stored_labels: np.ndarray,
    r_seg1: np.ndarray,
    r_seg2: np.ndarray,
    kept: np.ndarray,
) -> tuple[float, float]:
    """Logging only. A positive is a pair that is not kept under its original label.

    Oracle label is 0 when r_seg1 > r_seg2 and 1 when r_seg2 > r_seg1.
    Ties and non-finite sums are left out of both denominators.
    """
    labels = np.asarray(stored_labels, dtype=np.float64).reshape(-1)
    left = np.asarray(r_seg1, dtype=np.float64).reshape(-1)
    right = np.asarray(r_seg2, dtype=np.float64).reshape(-1)
    kept_mask = np.asarray(kept, dtype=bool).reshape(-1)
    usable = np.isfinite(left) & np.isfinite(right) & (left != right)
    if not np.any(usable):
        return float("nan"), float("nan")
    oracle = np.where(left > right, 0.0, 1.0)
    true_corrupt = usable & (labels != oracle)
    pred_corrupt = usable & ~kept_mask
    tp = int(np.sum(true_corrupt & pred_corrupt))
    fp = int(np.sum(usable & ~true_corrupt & pred_corrupt))
    fn = int(np.sum(true_corrupt & ~pred_corrupt))
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    return float(precision), float(recall)
