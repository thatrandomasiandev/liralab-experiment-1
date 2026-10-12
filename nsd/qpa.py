"""QPA query window and hybrid replay split.

Source read: https://github.com/AIR-DI/QPA commit
20297eb0b25952a099cf5cc2bcb785dc2b225a50
(``reward_model.py`` FIFO on ``max_size``, ``agent/sac.py``
``update_onpolicy_sample``).

Hu et al., ICLR 2024, Section 5.2 set the hybrid ratio at 0.5.
Section 6 and Table 4 set the policy-aligned buffer at N = 10 on the
tasks that are not Drawer-open, Door-unlock, or Door-open.
Temporal cropping (``data_aug_ratio``) is not in this module.
"""

from __future__ import annotations


def hybrid_batch_sizes(batch_size: int, omega: float) -> tuple[int, int]:
    """``(n_replay, n_aligned)`` as ``int(batch * (1 - ω))``, ``int(batch * ω)``.

    This is the split in upstream ``update_onpolicy_sample``. The two
    integers need not sum to ``batch_size`` when the product is not an integer.
    """
    width = int(batch_size)
    if width < 0:
        raise ValueError(f"batch_size must be non-negative, got {batch_size}")
    ratio = float(omega)
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"omega must lie in [0, 1], got {omega}")
    n_aligned = int(width * ratio)
    n_replay = int(width * (1.0 - ratio))
    return n_replay, n_aligned


def onpolicy_window(idx: int, n_episodes: int, episode_len: int) -> tuple[int, int]:
    """Half-open index range of the last ``n_episodes`` episodes ending at ``idx``.

    Upstream ``ReplayBuffer.sample_onpolicy`` draws
    ``randint(idx - size * max_episode_len, idx)`` and does not clamp.
    A buffer shorter than that span would pass a negative low index.
    The low end here is clamped at 0.
    """
    high = int(idx)
    if high < 0:
        raise ValueError(f"idx must be non-negative, got {idx}")
    span = int(n_episodes) * int(episode_len)
    if span < 0:
        raise ValueError("n_episodes and episode_len must be non-negative")
    low = high - span
    if low < 0:
        low = 0
    return low, high


def completed_episodes_retained(n_completed: int, capacity: int) -> int:
    """Completed episodes kept by the FIFO in ``RewardModel.add_data``.

    On the done step, ``len(inputs)`` equals the number of completed
    episodes, and the buffer drops the oldest episode when that length
    exceeds ``max_size``. The empty tail is appended after the drop.
    """
    done = int(n_completed)
    cap = int(capacity)
    if done < 0 or cap < 1:
        raise ValueError(f"n_completed={n_completed}, capacity={capacity}")
    return min(done, cap)
