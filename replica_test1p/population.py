"""Row order of the Test 1P Population table, expanded to one task per run."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Task:
    index: int
    pool: str
    experiment: str
    seed: int
    bias1: bool


def _build() -> tuple[Task, ...]:
    # Table order. Within a row, seeds are expanded in the order written.
    # The planted row names bias 0 before bias 1, then the seed list.
    rows: tuple[tuple[str, str, tuple[int, ...]], ...] = (
        (
            "Primary",
            "PEBBLE_nullspace_stoc_mistake_m0.2_fb1000",
            tuple(range(21051, 21061)),
        ),
        (
            "Secondary",
            "PEBBLE_nullspace_phase1_m0.2",
            (12348, 20011, 20012),
        ),
        (
            "Report-only",
            "PEBBLE_nullspace_stoc_btmatched_acc0.8_fb1000",
            tuple(range(21061, 21071)),
        ),
        (
            "Report-only",
            "PEBBLE_nullspace_stoc_beta0.25_fb1000",
            tuple(range(21071, 21081)),
        ),
        (
            "Control",
            "PEBBLE_nullspace_oracle_m0.0",
            (12345, 20001, 20002),
        ),
        (
            "Control",
            "PEBBLE_nullspace_planted_m0.2_bias0",
            (30001, 30002, 30003),
        ),
        (
            "Control",
            "PEBBLE_nullspace_planted_m0.2_bias1",
            (30001, 30002, 30003),
        ),
    )
    tasks: list[Task] = []
    for pool, experiment, seeds in rows:
        for seed in seeds:
            tasks.append(
                Task(
                    index=len(tasks),
                    pool=pool,
                    experiment=experiment,
                    seed=int(seed),
                    bias1=experiment.endswith("_bias1"),
                )
            )
    if len(tasks) != 42:
        raise RuntimeError(f"Test 1P population expanded to {len(tasks)} rows")
    return tuple(tasks)


POPULATION: tuple[Task, ...] = _build()

# Amendment 7. A separate ten-task population. Not appended to the 42 task ids.
S1_EXPERIMENT = "PEBBLE_nullspace_baserate_m0.2_fb1000"
S1_SEEDS = tuple(range(21031, 21041))


def _build_s1() -> tuple[Task, ...]:
    tasks = [
        Task(
            index=index,
            pool="s1",
            experiment=S1_EXPERIMENT,
            seed=seed,
            bias1=S1_EXPERIMENT.endswith("_bias1"),
        )
        for index, seed in enumerate(S1_SEEDS)
    ]
    if len(tasks) != 10:
        raise RuntimeError(f"Test 1P S1 population expanded to {len(tasks)} rows")
    if [task.seed for task in tasks] != list(S1_SEEDS):
        raise RuntimeError("Test 1P S1 seeds are not 21031 through 21040")
    return tuple(tasks)


S1_POPULATION: tuple[Task, ...] = _build_s1()


def _tasks(population: str | None) -> tuple[Task, ...]:
    if population is None:
        return POPULATION
    if population == "s1":
        return S1_POPULATION
    raise ValueError(population)


def task_by_id(task_id: int, population: str | None = None) -> Task:
    table = _tasks(population)
    if task_id < 0 or task_id >= len(table):
        raise IndexError(task_id)
    return table[task_id]
