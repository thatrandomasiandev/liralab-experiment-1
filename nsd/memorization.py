"""Section (e) of results/GAUGE_TEST1_PREREG.md. Memorization analysis, no χ verdict.

The procedure quoted below is the whole definition. Resolutions of gaps are listed
in AMBIGUITIES. Each one is the reading that makes it harder for 12348's
reproduced flips to sit on the progress direction.

Section (e), quoted
-------------------
On non-tied pairs (r_seg1 ≠ r_seg2): y_clean = 1 if r_seg2 > r_seg1 else 0.
Ties are dropped.

- Realized label accuracy = fraction of non-tied pairs with buffer_label == y_clean.
- A flipped pair is a non-tied pair with buffer_label ≠ y_clean.
- Predicted label = argmax of the two segment sums under r̂ (ensemble mean).
  Equal sums count as matching neither label.
- Fraction of flipped labels reproduced = fraction of flipped pairs whose
  predicted label equals the stored (flipped) label.

Progress direction, Δ = 40000: load archive_190000.npz and archive_150000.npz
(no step substitution). For each member, g(σ) = Σ_t tanh′(z_t) φ_t with φ the
penultimate activation and z the pre-tanh logit, as in NULLSPACE_PHASE1_PREREG.md.
Episode feature g(e) is the same sum over the episode. m_k = mean_e
g_k(archive_190000) − mean_e g_k(archive_150000). m̂ is the unit vector of the
mean of m_k across the three members. If ‖m‖ < 1e-12, the projection is
undefined for that run.

Pair difference, stored-winner minus stored-loser: Δg = g(σ_label) − g(σ_other),
averaged across members. Projection onto m̂ is the scalar Δg · m̂.

Episode-advantage direction on the score archive: A(e) = v(r̂)_e − mean v(r̂).
u = Σ_e A(e) (g(e) − mean g), using the member-averaged g(e). û = u / ‖u‖.
Projection onto the episode advantage is Δg · û. If ‖u‖ < 1e-12, that
projection is undefined.

Report, per run, the mean of each projection on three sets: reproduced flips,
correctly labeled pairs (buffer_label == y_clean), and flips the model rejected
(flipped, and predicted label ≠ stored label).

Supports location-specific memorization: the mean m̂-projection of 12348's
reproduced flips is strictly greater than that mean for both 20011 and 20012.

Refutes it: that inequality fails (12348's mean is ≤ the larger of the two
survivors).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Task rule on top of section (e): oracle ε = 0 can leave a flip set empty or
# tiny. A mean or a fraction on fewer than this many pairs is not computed.
MIN_PAIRS = 10
NORM_FLOOR = 1e-12
PROGRESS_DELTA = 40_000
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 20260930
QUANTILE_LO = 0.025
QUANTILE_HI = 0.975
# Not a preference label. Equal segment sums use this so they match neither 0 nor 1.
PREDICT_NEITHER = -2

READING_SUPPORTS = "supports location-specific memorization"
READING_REFUTES = "refutes"

PREF_KEYS = ("buffer_seg1", "buffer_seg2", "buffer_label", "r_seg1", "r_seg2")
ARCHIVE_KEYS = ("sa_flat", "episode_starts", "episode_lengths", "n_episodes", "step")

AMBIGUITIES = (
    "Both archives are scored with reward_model_190000. Section (e) points at "
    "the phase-1 g formula, which uses the same reward model at step t on "
    "archive t and archive t−Δ. No earlier checkpoint is in the allow-list, "
    "and a different step would be a substitution.",
    "Only the train-buffer keys r_seg1, r_seg2, buffer_label, buffer_seg1, and "
    "buffer_seg2 are read. Validation arrays are a different store.",
    "A non-finite r_seg or label is dropped. IEEE NaN inequality would otherwise "
    "count it as a non-tie and could place it in the reproduced-flip mean.",
    "A stored label outside {0, 1} is a flip and is not reproduced, because the "
    "predicted label is 0, 1, or neither. It is left out of every projection: "
    "section (a)'s winner convention does not name a segment for that label, so "
    "it cannot add a positive m̂-projection to the reproduced set.",
    "Ties in r_seg and equal ensemble segment sums use exact equality, with no "
    "tolerance. Equal sums match neither label, so a flipped pair with equal "
    "sums is rejected. It stays in the reproduction denominator and stays out "
    "of the reproduced-flip mean.",
    "A fraction or a projection mean on fewer than 10 pairs is undefined and is "
    "not computed. If either survivor mean, or 12348's mean, is undefined, the "
    "strict inequality fails and the reading is refutes.",
    "m_k and Δg are averaged coordinate-wise across members. The penultimate "
    "bases are not rotated into alignment. Section (e) says the mean of m_k "
    "and Δg averaged across members.",
    "Section (b)'s n_episodes ≥ 5 rule is not applied. Section (e) does not state it.",
    "‖m‖ < 1e-12 and ‖u‖ < 1e-12 are strict. A norm equal to 1e-12 is still defined.",
    "Each percentile interval reseeds PCG64(20260930). Section (e) does not "
    "define one shared stream; a shared stream would make the interval depend "
    "on loop order. Resamples use choice(n, size=n, replace=True). Quantiles "
    "are numpy.quantile at 0.025 and 0.975 with method linear. The reading uses "
    "the pair-mean, not the interval.",
)


def _as_1d(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.float64).reshape(-1)


def finite_pair_mask(r_seg1: np.ndarray, r_seg2: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Rows a comparison can be read from. Non-finite rows are not pairs."""
    r1 = _as_1d(r_seg1)
    r2 = _as_1d(r_seg2)
    y = _as_1d(labels)
    return np.isfinite(r1) & np.isfinite(r2) & np.isfinite(y)


def y_clean(r_seg1: np.ndarray, r_seg2: np.ndarray) -> np.ndarray:
    """Quote: y_clean = 1 if r_seg2 > r_seg1 else 0."""
    r1 = _as_1d(r_seg1)
    r2 = _as_1d(r_seg2)
    return np.where(r2 > r1, 1.0, 0.0)


def tie_mask(r_seg1: np.ndarray, r_seg2: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Quote: non-tied pairs (r_seg1 ≠ r_seg2). Ties are dropped. Exact equality."""
    finite = finite_pair_mask(r_seg1, r_seg2, labels)
    return finite & (_as_1d(r_seg1) == _as_1d(r_seg2))


def nontied_mask(r_seg1: np.ndarray, r_seg2: np.ndarray, labels: np.ndarray) -> np.ndarray:
    finite = finite_pair_mask(r_seg1, r_seg2, labels)
    return finite & (_as_1d(r_seg1) != _as_1d(r_seg2))


def predict_labels(sum_seg1: np.ndarray, sum_seg2: np.ndarray) -> np.ndarray:
    """Quote: argmax of the two segment sums. Equal sums match neither label."""
    s1 = _as_1d(sum_seg1)
    s2 = _as_1d(sum_seg2)
    predicted = np.full(s1.shape, PREDICT_NEITHER, dtype=np.int8)
    predicted[s2 > s1] = 1
    predicted[s1 > s2] = 0
    return predicted


def _pair_masks(
    labels: np.ndarray,
    r_seg1: np.ndarray,
    r_seg2: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, np.ndarray]:
    labels = _as_1d(labels)
    predicted = np.asarray(predicted).reshape(-1)
    finite = finite_pair_mask(labels=labels, r_seg1=r_seg1, r_seg2=r_seg2)
    ties = tie_mask(r_seg1, r_seg2, labels)
    nontied = nontied_mask(r_seg1, r_seg2, labels)
    clean = y_clean(r_seg1, r_seg2)
    # Quote: correctly labeled pairs (buffer_label == y_clean). Ties are dropped.
    correct = nontied & (labels == clean)
    # Quote: a flipped pair is a non-tied pair with buffer_label ≠ y_clean.
    flipped = nontied & (labels != clean)
    # Quote: predicted label equals the stored (flipped) label.
    reproduced = flipped & (predicted == labels)
    # Quote: flipped, and predicted label ≠ stored label.
    rejected = flipped & (predicted != labels)
    return {
        "finite": finite,
        "tie": ties,
        "nontied": nontied,
        "correct": correct,
        "flipped": flipped,
        "reproduced": reproduced,
        "rejected": rejected,
    }


def realized_label_accuracy(
    labels: np.ndarray,
    r_seg1: np.ndarray,
    r_seg2: np.ndarray,
) -> float | None:
    """Quote: fraction of non-tied pairs with buffer_label == y_clean.

    Undefined, and not computed, when the non-tied count is below MIN_PAIRS.
    """
    masks = _pair_masks(labels, r_seg1, r_seg2, predict_labels(r_seg1, r_seg2))
    n = int(masks["nontied"].sum())
    if n < MIN_PAIRS:
        return None
    n_correct = int(masks["correct"].sum())
    return n_correct / n


def flipped_label_reproduction(
    labels: np.ndarray,
    r_seg1: np.ndarray,
    r_seg2: np.ndarray,
    predicted: np.ndarray,
) -> float | None:
    """Quote: fraction of flipped pairs whose predicted label equals the stored label.

    Undefined, and not computed, when the flipped count is below MIN_PAIRS.
    """
    masks = _pair_masks(labels, r_seg1, r_seg2, predicted)
    n_flipped = int(masks["flipped"].sum())
    if n_flipped < MIN_PAIRS:
        return None
    n_reproduced = int(masks["reproduced"].sum())
    return n_reproduced / n_flipped


def three_pair_sets(
    labels: np.ndarray,
    r_seg1: np.ndarray,
    r_seg2: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, np.ndarray]:
    """Quote: reproduced flips, correctly labeled pairs, and flips the model rejected."""
    masks = _pair_masks(labels, r_seg1, r_seg2, predicted)
    return {
        "reproduced": masks["reproduced"],
        "correct": masks["correct"],
        "rejected": masks["rejected"],
    }


def progress_direction(g_late: np.ndarray, g_early: np.ndarray) -> np.ndarray | None:
    """Quote: m_k = mean_e g_k(archive_190000) − mean_e g_k(archive_150000).

    m̂ is the unit vector of the mean of m_k across members.
    g_late and g_early have shape (n_members, n_episodes, dim). Episode counts
    may differ. Returns None if ‖m‖ < 1e-12 or an archive has no episodes.
    """
    late = np.asarray(g_late, dtype=np.float64)
    early = np.asarray(g_early, dtype=np.float64)
    if late.ndim != 3 or early.ndim != 3:
        raise ValueError("g arrays must have shape (n_members, n_episodes, dim)")
    if late.shape[0] != early.shape[0] or late.shape[2] != early.shape[2]:
        raise ValueError("member count and feature dim must match across archives")
    if late.shape[1] == 0 or early.shape[1] == 0:
        return None
    m_members = late.mean(axis=1) - early.mean(axis=1)
    m = m_members.mean(axis=0)
    norm = float(np.linalg.norm(m))
    if norm < NORM_FLOOR:
        return None
    return m / norm


def episode_advantage_direction(returns: np.ndarray, g_episodes: np.ndarray) -> np.ndarray | None:
    """Quote: A(e) = v(r̂)_e − mean v(r̂). u = Σ_e A(e) (g(e) − mean g). û = u / ‖u‖.

    ``g_episodes`` is already the member average, shape (n_episodes, dim).
    Returns None if ‖u‖ < 1e-12.
    """
    v = _as_1d(returns)
    g = np.asarray(g_episodes, dtype=np.float64)
    if v.size == 0:
        return None
    if g.ndim != 2 or g.shape[0] != v.size:
        raise ValueError("returns and member-averaged g must share the episode axis")
    advantage = v - v.mean()
    centered = g - g.mean(axis=0)
    u = (advantage[:, None] * centered).sum(axis=0)
    norm = float(np.linalg.norm(u))
    if norm < NORM_FLOOR:
        return None
    return u / norm


def lag_is_progress_delta(step_late: int, step_early: int) -> bool:
    """Quote: Δ = 40000, archive_190000 and archive_150000, no step substitution."""
    return int(step_late) - int(step_early) == PROGRESS_DELTA


def stored_winner_delta_g(
    g_seg1: np.ndarray,
    g_seg2: np.ndarray,
    labels: np.ndarray,
) -> np.ndarray:
    """Quote: Δg = g(σ_label) − g(σ_other), averaged across members.

    Label 0 prefers segment 1. Label 1 prefers segment 2. Any other label has
    no stored winner; that row is NaN and cannot enter a projection mean.

    ``g_seg*`` shape is (n_members, n_pairs, dim) or already (n_pairs, dim).
    """
    y = _as_1d(labels)
    g1 = np.asarray(g_seg1, dtype=np.float64)
    g2 = np.asarray(g_seg2, dtype=np.float64)
    if g1.ndim == 2:
        g1 = g1[None, ...]
        g2 = g2[None, ...]
    if g1.shape != g2.shape or g1.ndim != 3:
        raise ValueError("g_seg1 and g_seg2 must share shape (n_members, n_pairs, dim)")
    if g1.shape[1] != y.size:
        raise ValueError("label count must match the pair axis")
    out = np.full((y.size, g1.shape[2]), np.nan, dtype=np.float64)
    prefer1 = y == 0.0
    prefer2 = y == 1.0
    if np.any(prefer1):
        out[prefer1] = (g1[:, prefer1, :] - g2[:, prefer1, :]).mean(axis=0)
    if np.any(prefer2):
        out[prefer2] = (g2[:, prefer2, :] - g1[:, prefer2, :]).mean(axis=0)
    return out


def project(delta_g: np.ndarray, direction: np.ndarray | None) -> np.ndarray | None:
    """Quote: projection onto m̂ is Δg · m̂. Projection onto the episode advantage is Δg · û."""
    if direction is None:
        return None
    return np.asarray(delta_g, dtype=np.float64) @ np.asarray(direction, dtype=np.float64)


def bootstrap_mean_interval(
    values: np.ndarray,
    *,
    b: int = BOOTSTRAP_B,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float, float] | None:
    """Percentile interval of the pair-mean.

    Reseeds ``Generator(PCG64(seed))``. Each resample is ``choice(n, size=n, replace=True)``.
    Endpoints are ``numpy.quantile`` at 0.025 and 0.975 with method ``linear``.
    Returns None, without taking the mean, when n < MIN_PAIRS.
    """
    x = _as_1d(values)
    n = int(x.size)
    if n < MIN_PAIRS or not np.all(np.isfinite(x)):
        return None
    rng = np.random.Generator(np.random.PCG64(seed))
    means = np.empty(b, dtype=np.float64)
    for i in range(b):
        means[i] = float(x[rng.choice(n, size=n, replace=True)].mean())
    lo, hi = percentile_endpoints(means)
    return float(x.mean()), float(lo), float(hi)


def percentile_endpoints(means: np.ndarray) -> tuple[float, float]:
    """Quote the task rule: numpy.quantile at 0.025 and 0.975, method linear."""
    lo, hi = np.quantile(
        np.asarray(means, dtype=np.float64),
        [QUANTILE_LO, QUANTILE_HI],
        method="linear",
    )
    return float(lo), float(hi)


def _projectable(chosen: np.ndarray) -> np.ndarray:
    """Drop rows with no stored winner. They must not enter the mean."""
    if chosen.size == 0:
        width = chosen.shape[1] if chosen.ndim == 2 else 0
        return np.zeros((0, width), dtype=np.float64)
    return chosen[np.isfinite(chosen).all(axis=1)]


def _set_stats(delta_g: np.ndarray, mask: np.ndarray, mhat, uhat) -> "SetStats":
    chosen = _projectable(np.asarray(delta_g, dtype=np.float64)[mask])
    n = int(chosen.shape[0])
    m_proj = None if mhat is None else chosen @ np.asarray(mhat, dtype=np.float64)
    u_proj = None if uhat is None else chosen @ np.asarray(uhat, dtype=np.float64)
    m_interval = None if m_proj is None else bootstrap_mean_interval(m_proj)
    u_interval = None if u_proj is None else bootstrap_mean_interval(u_proj)
    return SetStats(
        n=n,
        mhat_mean=None if m_interval is None else m_interval[0],
        mhat_lo=None if m_interval is None else m_interval[1],
        mhat_hi=None if m_interval is None else m_interval[2],
        uhat_mean=None if u_interval is None else u_interval[0],
        uhat_lo=None if u_interval is None else u_interval[1],
        uhat_hi=None if u_interval is None else u_interval[2],
    )


def preregistered_reading(
    mean_12348: float | None,
    mean_20011: float | None,
    mean_20012: float | None,
) -> str:
    """Quote: strictly greater than that mean for both 20011 and 20012, else refutes.

    An undefined mean makes the strict inequality fail. The reading is then refutes.
    """
    if mean_12348 is None or mean_20011 is None or mean_20012 is None:
        return READING_REFUTES
    if mean_12348 > mean_20011 and mean_12348 > mean_20012:
        return READING_SUPPORTS
    return READING_REFUTES


@dataclass(frozen=True)
class SetStats:
    n: int
    mhat_mean: float | None
    mhat_lo: float | None
    mhat_hi: float | None
    uhat_mean: float | None
    uhat_lo: float | None
    uhat_hi: float | None


@dataclass(frozen=True)
class RunResult:
    role: str
    seed: int
    bias: int | None
    n_nontied: int
    n_ties: int
    n_nonfinite: int
    n_unlabeled: int
    realized_accuracy: float | None
    n_flipped: int
    n_reproduced: int
    reproduction_fraction: float | None
    reproduced: SetStats
    correct: SetStats
    rejected: SetStats
    m_defined: bool
    u_defined: bool


def evaluate_run(
    *,
    role: str,
    seed: int,
    bias: int | None,
    labels: np.ndarray,
    r_seg1: np.ndarray,
    r_seg2: np.ndarray,
    sum_seg1: np.ndarray,
    sum_seg2: np.ndarray,
    delta_g: np.ndarray,
    mhat: np.ndarray | None,
    uhat: np.ndarray | None,
) -> RunResult:
    """Counts, accuracy, reproduction, and the three projection means for one run."""
    labels = _as_1d(labels)
    predicted = predict_labels(sum_seg1, sum_seg2)
    masks = _pair_masks(labels, r_seg1, r_seg2, predicted)
    n_nontied = int(masks["nontied"].sum())
    n_ties = int(masks["tie"].sum())
    n_nonfinite = int((~masks["finite"]).sum())
    n_flipped = int(masks["flipped"].sum())
    n_reproduced = int(masks["reproduced"].sum())
    known = (labels == 0.0) | (labels == 1.0)
    n_unlabeled = int((masks["nontied"] & ~known).sum())
    if n_nontied < MIN_PAIRS:
        accuracy = None
    else:
        accuracy = int(masks["correct"].sum()) / n_nontied
    if n_flipped < MIN_PAIRS:
        fraction = None
    else:
        fraction = n_reproduced / n_flipped
    return RunResult(
        role=role,
        seed=seed,
        bias=bias,
        n_nontied=n_nontied,
        n_ties=n_ties,
        n_nonfinite=n_nonfinite,
        n_unlabeled=n_unlabeled,
        realized_accuracy=accuracy,
        n_flipped=n_flipped,
        n_reproduced=n_reproduced,
        reproduction_fraction=fraction,
        reproduced=_set_stats(delta_g, masks["reproduced"], mhat, uhat),
        correct=_set_stats(delta_g, masks["correct"], mhat, uhat),
        rejected=_set_stats(delta_g, masks["rejected"], mhat, uhat),
        m_defined=mhat is not None,
        u_defined=uhat is not None,
    )


def build_reward_member(state_dict: dict):
    """B-Pref gen_net: three Linear → LeakyReLU blocks, then Linear → Tanh.

    Input size is the first Linear weight's in_features. LeakyReLU uses the
    PyTorch default negative slope, 0.01. The final tanh has no parameters.
    """
    import torch.nn as nn

    cleaned = {}
    for key, value in state_dict.items():
        name = key[7:] if key.startswith("module.") else key
        cleaned[name] = value
    weight_ids = sorted(int(key.split(".")[0]) for key in cleaned if key.endswith(".weight"))
    if len(weight_ids) < 2:
        raise ValueError("reward member state dict has no hidden Linear stack")
    layers: list = []
    for i, idx in enumerate(weight_ids):
        weight = cleaned[f"{idx}.weight"]
        out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
        layers.append(nn.Linear(in_features, out_features))
        if i < len(weight_ids) - 1:
            layers.append(nn.LeakyReLU())
        else:
            layers.append(nn.Tanh())
    model = nn.Sequential(*layers)
    model.load_state_dict(cleaned)
    model.eval()
    return model


def _phi_and_z(model, sa_rows: np.ndarray):
    """Penultimate activation φ and pre-tanh logit z. Parameters stay float32."""
    import torch

    rows = np.ascontiguousarray(sa_rows, dtype=np.float32)
    with torch.inference_mode():
        hidden = torch.from_numpy(rows)
        linear_at = [i for i, layer in enumerate(model) if layer.__class__.__name__ == "Linear"]
        last = linear_at[-1]
        for index in range(last):
            hidden = model[index](hidden)
        phi = hidden.detach().to(dtype=torch.float64).cpu().numpy()
        z = model[last](hidden).detach().to(dtype=torch.float64).cpu().numpy().reshape(-1)
    return phi, z


def batch_g_and_step_reward(model, segments: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quote: g(σ) = Σ_t tanh′(z_t) φ_t. Also returns per-step tanh(z), float64.

    ``segments`` has shape (n, T, d). tanh′(z) = 1 − tanh(z)². The sum is float64.
    """
    n, length, dim = segments.shape
    phi, z = _phi_and_z(model, segments.reshape(n * length, dim))
    phi = phi.reshape(n, length, -1)
    z = z.reshape(n, length)
    deriv = 1.0 - np.tanh(z) ** 2
    g = (deriv[..., None] * phi).sum(axis=1)
    return g, np.tanh(z)


def stored_winner_from_models(models, seg1: np.ndarray, seg2: np.ndarray, labels: np.ndarray):
    """Ensemble segment sums under r̂, and member-averaged stored-winner Δg."""
    g1 = []
    g2 = []
    step1 = []
    step2 = []
    in_features = int(models[0][0].in_features)
    if seg1.shape[-1] != in_features or seg2.shape[-1] != in_features:
        raise ValueError(
            f"segment dim {seg1.shape[-1]} does not match in_features {in_features}"
        )
    for model in models:
        left_g, left_r = batch_g_and_step_reward(model, seg1)
        right_g, right_r = batch_g_and_step_reward(model, seg2)
        g1.append(left_g)
        g2.append(right_g)
        step1.append(left_r)
        step2.append(right_r)
    # Quote: r̂ is the mean of the three members' per-step outputs.
    sum1 = np.mean(np.stack(step1, axis=0), axis=0).sum(axis=1)
    sum2 = np.mean(np.stack(step2, axis=0), axis=0).sum(axis=1)
    delta = stored_winner_delta_g(np.stack(g1, axis=0), np.stack(g2, axis=0), labels)
    return sum1, sum2, delta


def episode_features(model, sa_flat: np.ndarray, starts: np.ndarray, lengths: np.ndarray):
    """Per-episode g and the sum of per-step tanh(z). One episode at a time."""
    gs = []
    returns = []
    for start, length in zip(np.asarray(starts).reshape(-1), np.asarray(lengths).reshape(-1)):
        s = int(start)
        ell = int(length)
        window = sa_flat[s : s + ell][None, ...]
        g, step_r = batch_g_and_step_reward(model, window)
        gs.append(g[0])
        returns.append(float(step_r.sum()))
    if not gs:
        dim = int(model[-2].in_features) if hasattr(model[-2], "in_features") else 0
        return (
            np.zeros((0, dim), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
        )
    return np.stack(gs, axis=0), np.asarray(returns, dtype=np.float64)


def directions_from_models(models, late: dict, early: dict):
    """m̂ from the two archives at Δ = 40000, and û on the score archive.

    If the step fields are not exactly 40000 apart, m̂ is undefined. û does not
    use the early archive. Returns (mhat, uhat, g is defined flags via None).
    """
    g_late = []
    g_early = []
    returns = []
    in_features = int(models[0][0].in_features)
    for archive in (late, early):
        if int(archive["sa_flat"].shape[-1]) != in_features:
            raise ValueError(
                f"archive dim {archive['sa_flat'].shape[-1]} does not match in_features {in_features}"
            )
    for model in models:
        late_g, late_return = episode_features(
            model, late["sa_flat"], late["episode_starts"], late["episode_lengths"]
        )
        early_g, _early_return = episode_features(
            model, early["sa_flat"], early["episode_starts"], early["episode_lengths"]
        )
        g_late.append(late_g)
        g_early.append(early_g)
        returns.append(late_return)
    stacked_late = np.stack(g_late, axis=0)
    stacked_early = np.stack(g_early, axis=0)
    mhat = None
    if lag_is_progress_delta(int(late["step"]), int(early["step"])):
        mhat = progress_direction(stacked_late, stacked_early)
    # Quote: v(r̂) is the episode sum of the ensemble-mean per-step reward.
    v = np.mean(np.stack(returns, axis=0), axis=0)
    g_bar = stacked_late.mean(axis=0)
    uhat = episode_advantage_direction(v, g_bar)
    return mhat, uhat


def load_npz_keys(path, keys: tuple[str, ...]) -> dict:
    """Copy only ``keys``. Does not touch any other array in the file."""
    with np.load(path) as archive:
        missing = [key for key in keys if key not in archive.files]
        if missing:
            raise KeyError(f"{path} missing {missing}")
        return {key: np.array(archive[key]) for key in keys}


def load_frozen_ensemble(checkpoint_dir, step: int = 190_000, n_members: int = 3):
    import torch

    torch.use_deterministic_algorithms(True)
    models = []
    for member in range(n_members):
        path = checkpoint_dir / f"reward_model_{step}_{member}.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        models.append(build_reward_member(state))
    return models


def analyze_checkpoint(checkpoint_dir, *, role: str, seed: int, bias: int | None) -> RunResult:
    """Section (e) on one run directory's checkpoints/ folder."""
    pref = load_npz_keys(checkpoint_dir / "prefbuf_190000.npz", PREF_KEYS)
    late = load_npz_keys(checkpoint_dir / "archive_190000.npz", ARCHIVE_KEYS)
    early = load_npz_keys(checkpoint_dir / "archive_150000.npz", ARCHIVE_KEYS)
    models = load_frozen_ensemble(checkpoint_dir)
    labels = pref["buffer_label"]
    sum1, sum2, delta = stored_winner_from_models(
        models, pref["buffer_seg1"], pref["buffer_seg2"], labels
    )
    mhat, uhat = directions_from_models(models, late, early)
    return evaluate_run(
        role=role,
        seed=seed,
        bias=bias,
        labels=labels,
        r_seg1=pref["r_seg1"],
        r_seg2=pref["r_seg2"],
        sum_seg1=sum1,
        sum_seg2=sum2,
        delta_g=delta,
        mhat=mhat,
        uhat=uhat,
    )


def _fmt(value: float | None) -> str:
    if value is None:
        return "undefined"
    return format(value, ".10g")


def _cell(stats: SetStats, which: str) -> str:
    n = stats.n
    if which == "mhat":
        mean, lo, hi = stats.mhat_mean, stats.mhat_lo, stats.mhat_hi
    else:
        mean, lo, hi = stats.uhat_mean, stats.uhat_lo, stats.uhat_hi
    if mean is None:
        return f"undefined (n={n})"
    return f"{_fmt(mean)} [{_fmt(lo)}, {_fmt(hi)}] (n={n})"


def _decision_number(value: float | None) -> str:
    if value is None:
        return "undefined"
    return format(value, ".17g")


def render_report(
    *,
    reading: str,
    mean_12348: float | None,
    mean_20011: float | None,
    mean_20012: float | None,
    rows: list[RunResult],
    replication: str,
) -> str:
    """Results file in the required order. No verdict other than ``reading``."""
    if reading not in (READING_SUPPORTS, READING_REFUTES):
        raise ValueError(reading)
    lines = [
        "# Memorization analysis, section (e)",
        "",
        "## Pre-registered reading",
        "",
        reading,
        "",
        "Mean m̂-projection of reproduced flips, full float64:",
        "",
        f"- 12348: {_decision_number(mean_12348)}",
        f"- 20011: {_decision_number(mean_20011)}",
        f"- 20012: {_decision_number(mean_20012)}",
        "",
        "The rule, quoted: supports location-specific memorization if 12348's mean "
        "is strictly greater than both 20011's and 20012's; otherwise refutes.",
        "",
        "## Per-run table",
        "",
        "Projection cells are the pair-mean and the percentile interval. "
        "A cell on fewer than 10 pairs is undefined and was not computed. "
        "Intervals use B = 2000, a generator reseeded with PCG64(20260930) for "
        "each cell, and numpy.quantile at 0.025 and 0.975 with method linear.",
        "",
        "| Run | n non-tied | n ties | Realized accuracy | n flipped | "
        "Fraction reproduced | Reproduced m̂ | Reproduced û | Correct m̂ | Correct û | "
        "Rejected m̂ | Rejected û |",
        "|---|---:|---:|---:|---:|---:|---|---|---|---|---|---|",
    ]
    for row in rows:
        bias = "—" if row.bias is None else str(row.bias)
        name = f"{row.role} seed {row.seed}"
        if row.bias is not None:
            name = f"{row.role} seed {row.seed} bias {bias}"
        lines.append(
            "| "
            + " | ".join(
                [
                    name,
                    str(row.n_nontied),
                    str(row.n_ties),
                    _fmt(row.realized_accuracy),
                    str(row.n_flipped),
                    _fmt(row.reproduction_fraction),
                    _cell(row.reproduced, "mhat"),
                    _cell(row.reproduced, "uhat"),
                    _cell(row.correct, "mhat"),
                    _cell(row.correct, "uhat"),
                    _cell(row.rejected, "mhat"),
                    _cell(row.rejected, "uhat"),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Replication",
            "",
            replication.strip(),
            "",
            "Resolutions, each taken so a gap cannot place 12348's reproduced flips on m̂:",
            "",
        ]
    )
    for item in AMBIGUITIES:
        lines.append(f"- {item}")
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "One pair of interest. The reading compares seed 12348 only with seeds "
            "20011 and 20012, the other two runs in the Phase 1 triple.",
            "",
            "Three seeds. The inequality is a statement about these three runs. "
            "It is not an estimate over a larger set of Mistake-teacher seeds.",
            "",
        ]
    )
    return "\n".join(lines)
