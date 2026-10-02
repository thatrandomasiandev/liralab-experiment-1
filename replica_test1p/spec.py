"""Constants fixed by the Test 1 and Test 1P pre-registrations.

This replica runs only the primary gauge at 1×ε. Secondary widths, other
ε multiples, ensemble standard deviation, and M_abs are out of scope.
"""

from __future__ import annotations

BOOTSTRAP_B = 1000
BOOTSTRAP_SEED = 20260930
QUANTILE = 0.95

N_RESTARTS = 8
ADAM_STEPS = 400
ADAM_LR = 1e-4
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1e-8

PENALTY_COEF = 100.0
FEASIBILITY_SLACK = 1e-4
NOISE_SCALE = 0.01
STD_FLOOR = 1e-8

PRIMARY_SEED_MUL = 1_000_003
PLANTED_BIAS1_OFFSET = 50_000
RANDOM_SEED_BASE = 424242
ALPHA_CAP = 64.0
N_BISECTIONS = 40

MIN_EPISODES = 5
HIDDEN = 256
N_BLOCKS = 3

OBJECTIVE_TAU = 0
OBJECTIVE_MAG = 1

INPUT_FILENAMES = (
    "reward_model_190000_0.pt",
    "reward_model_190000_1.pt",
    "reward_model_190000_2.pt",
    "prefbuf_190000.npz",
    "archive_170000.npz",
    "archive_190000.npz",
)

H1_SEEDS = frozenset({21081, 21082, 21083})
