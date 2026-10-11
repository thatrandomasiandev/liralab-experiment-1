"""kNN plug-in density ratio locked by phase-2 Amendment 2.

Loftsgaarden and Quesenberry (Ann. Math. Statist. 36:1049–1051, 1965, eq. 3.2)
estimate a density by ((k-1)/n) divided by the volume of the ball that reaches
the k-th neighbor. A common k cancels (k-1) and the volume constant, leaving

    rho(z) = (n_D / n_pi) * (R_D(z) / R_pi(z)) ** d

with R the Euclidean distance to the k-th neighbor after the buffer
standardization defined in the amendment. W, k, and the embedding are module
constants. The phase-3 method imports this module unchanged.
"""
from __future__ import annotations

import numpy as np

STATE_DIM = 24
ACTION_DIM = 6
SEGMENT_LENGTH = 50
POLAR_WINDOW_EPISODES = 20
POLAR_KNN_K = 10
STD_FLOOR = 1e-8
DISTANCE_FLOOR = 1e-8


def _as_2d(points: np.ndarray) -> np.ndarray:
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"embeddings must be rank 2, got {array.shape}")
    return array


def fit_standardizer(buffer: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Population z-score fit on buffer embeddings. Low-std coordinates drop."""
    values = _as_2d(buffer)
    if values.shape[0] == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty, np.zeros(values.shape[1], dtype=bool)
    mean = values.mean(axis=0)
    std = values.std(axis=0, ddof=0)
    keep = std >= STD_FLOOR
    return mean, std, keep


def apply_standardizer(
    points: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    keep: np.ndarray,
) -> np.ndarray:
    values = _as_2d(points)
    if values.shape[0] == 0:
        return np.zeros((0, int(np.sum(keep))), dtype=np.float64)
    kept_mean = mean[keep]
    kept_std = std[keep]
    return (values[:, keep] - kept_mean) / kept_std


def segment_means(segments: np.ndarray, state_dim: int = STATE_DIM) -> np.ndarray | None:
    """Mean state of each segment. None when the width or length is not locked."""
    array = np.asarray(segments, dtype=np.float64)
    if array.ndim != 3:
        return None
    if array.shape[-1] != state_dim + ACTION_DIM or array.shape[1] != SEGMENT_LENGTH:
        return None
    return array[..., :state_dim].mean(axis=1)


def policy_segment_means(
    sa_flat: np.ndarray,
    episode_starts: np.ndarray,
    episode_lengths: np.ndarray,
    *,
    state_dim: int = STATE_DIM,
    segment_length: int = SEGMENT_LENGTH,
    window_episodes: int = POLAR_WINDOW_EPISODES,
) -> np.ndarray | None:
    """Segment means of the last ``window_episodes`` archived episodes."""
    flat = np.asarray(sa_flat, dtype=np.float64)
    starts = np.asarray(episode_starts, dtype=np.int64).reshape(-1)
    lengths = np.asarray(episode_lengths, dtype=np.int64).reshape(-1)
    if flat.ndim != 2 or flat.shape[1] != state_dim + ACTION_DIM:
        return None
    if starts.shape[0] != lengths.shape[0]:
        return None
    n_episodes = int(starts.shape[0])
    if n_episodes == 0:
        return np.zeros((0, state_dim), dtype=np.float64)
    begin = max(0, n_episodes - int(window_episodes))
    means: list[np.ndarray] = []
    for index in range(begin, n_episodes):
        start = int(starts[index])
        length = int(lengths[index])
        if length < 0 or start < 0 or start + length > flat.shape[0]:
            return None
        n_segments = length // int(segment_length)
        for block in range(n_segments):
            left = start + block * int(segment_length)
            right = left + int(segment_length)
            means.append(flat[left:right, :state_dim].mean(axis=0))
    if not means:
        return np.zeros((0, state_dim), dtype=np.float64)
    return np.stack(means, axis=0)


def _kth_distances(
    query: np.ndarray,
    reference: np.ndarray,
    k: int,
    exclude: np.ndarray | None,
) -> np.ndarray:
    n_query = int(query.shape[0])
    out = np.full(n_query, np.nan, dtype=np.float64)
    n_ref = int(reference.shape[0])
    if n_query == 0 or n_ref == 0 or k < 1:
        return out
    dist = np.linalg.norm(query[:, None, :] - reference[None, :, :], axis=-1)
    available = np.full(n_query, n_ref, dtype=np.int64)
    if exclude is not None:
        rows = np.arange(n_query)
        valid = exclude >= 0
        dist[rows[valid], exclude[valid]] = np.inf
        available[valid] -= 1
    enough = available >= k
    if not np.any(enough):
        return out
    part = np.partition(dist, k - 1, axis=1)[:, k - 1]
    finite = enough & np.isfinite(part)
    out[finite] = part[finite]
    return out


def knn_density_ratio(
    query: np.ndarray,
    policy: np.ndarray,
    buffer: np.ndarray,
    *,
    knn_k: int = POLAR_KNN_K,
    exclude_buffer_index: np.ndarray | None = None,
) -> np.ndarray:
    """Plug-in ratio p_policy / p_buffer at each query row.

    ``exclude_buffer_index[i]`` is the buffer row removed for query i, or -1
    when the query is not a buffer member. Leave-one-out uses n_D = n_buffer - 1.
    """
    query = _as_2d(query)
    policy = _as_2d(policy)
    buffer = _as_2d(buffer)
    if query.shape[1] != policy.shape[1] or query.shape[1] != buffer.shape[1]:
        raise ValueError("query, policy, and buffer embeddings differ in width")
    n_query = int(query.shape[0])
    rho = np.full(n_query, np.nan, dtype=np.float64)
    d = int(query.shape[1])
    if d == 0 or n_query == 0:
        return rho
    n_policy = int(policy.shape[0])
    n_buffer = int(buffer.shape[0])
    if exclude_buffer_index is None:
        n_denom = np.full(n_query, n_buffer, dtype=np.float64)
        exclude = None
    else:
        exclude = np.asarray(exclude_buffer_index, dtype=np.int64).reshape(-1)
        if exclude.shape[0] != n_query:
            raise ValueError("exclude_buffer_index length must match the query")
        n_denom = np.where(exclude >= 0, n_buffer - 1, n_buffer).astype(np.float64)
    r_policy = _kth_distances(query, policy, knn_k, None)
    r_buffer = _kth_distances(query, buffer, knn_k, exclude)
    usable = (
        np.isfinite(r_policy)
        & np.isfinite(r_buffer)
        & (n_denom > 0)
        & (n_policy > 0)
    )
    if not np.any(usable):
        return rho
    r_policy = np.maximum(r_policy, DISTANCE_FLOOR)
    r_buffer = np.maximum(r_buffer, DISTANCE_FLOOR)
    ratio = (n_denom[usable] / float(n_policy)) * (r_buffer[usable] / r_policy[usable]) ** d
    rho[usable] = ratio
    return rho


def _prepare(
    seg1: np.ndarray,
    seg2: np.ndarray,
    sa_flat: np.ndarray,
    episode_starts: np.ndarray,
    episode_lengths: np.ndarray,
):
    left = segment_means(seg1)
    right = segment_means(seg2)
    policy = policy_segment_means(sa_flat, episode_starts, episode_lengths)
    if left is None or right is None or policy is None or left.shape[0] != right.shape[0]:
        return None
    buffer = np.concatenate([left, right], axis=0)
    mean, std, keep = fit_standardizer(buffer)
    if int(np.sum(keep)) == 0:
        return None
    return (
        apply_standardizer(left, mean, std, keep),
        apply_standardizer(right, mean, std, keep),
        apply_standardizer(policy, mean, std, keep),
        apply_standardizer(buffer, mean, std, keep),
    )


def pair_density_ratio(
    seg1: np.ndarray,
    seg2: np.ndarray,
    sa_flat: np.ndarray,
    episode_starts: np.ndarray,
    episode_lengths: np.ndarray,
    *,
    knn_k: int = POLAR_KNN_K,
) -> np.ndarray:
    """Geometric mean of the two segment ratios. Non-finite if either side is."""
    n_pairs = int(np.asarray(seg1).shape[0])
    prepared = _prepare(seg1, seg2, sa_flat, episode_starts, episode_lengths)
    if prepared is None:
        return np.full(n_pairs, np.nan, dtype=np.float64)
    left, right, policy, buffer = prepared
    n_buffer_segments = int(buffer.shape[0])
    exclude_left = np.arange(n_pairs, dtype=np.int64)
    exclude_right = np.arange(n_pairs, dtype=np.int64) + n_pairs
    # Buffer rows are [seg1_0, ..., seg1_{n-1}, seg2_0, ..., seg2_{n-1}].
    if n_buffer_segments != 2 * n_pairs:
        return np.full(n_pairs, np.nan, dtype=np.float64)
    rho_left = knn_density_ratio(
        left, policy, buffer, knn_k=knn_k, exclude_buffer_index=exclude_left
    )
    rho_right = knn_density_ratio(
        right, policy, buffer, knn_k=knn_k, exclude_buffer_index=exclude_right
    )
    rho = np.full(n_pairs, np.nan, dtype=np.float64)
    usable = np.isfinite(rho_left) & np.isfinite(rho_right) & (rho_left > 0) & (rho_right > 0)
    rho[usable] = np.exp(0.5 * (np.log(rho_left[usable]) + np.log(rho_right[usable])))
    return rho


def pair_sparsity(
    seg1: np.ndarray,
    seg2: np.ndarray,
    sa_flat: np.ndarray,
    episode_starts: np.ndarray,
    episode_lengths: np.ndarray,
    *,
    knn_k: int = POLAR_KNN_K,
) -> np.ndarray:
    """Distance to the k-th nearest other buffer pair in the same embedding."""
    n_pairs = int(np.asarray(seg1).shape[0])
    prepared = _prepare(seg1, seg2, sa_flat, episode_starts, episode_lengths)
    if prepared is None:
        return np.full(n_pairs, np.nan, dtype=np.float64)
    left, right, _policy, _buffer = prepared
    pairs = np.concatenate([left, right], axis=1)
    return _kth_distances(pairs, pairs, knn_k, np.arange(n_pairs, dtype=np.int64))
