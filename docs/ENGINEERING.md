# Engineering plan — null-space drift foundation

**Status:** committed before implementation (Phase B plan).  
**Date:** 2026-09-28.  
**Goal:** one library, demonstrated correctness, provenance, and guards so every paper number survives hostile scrutiny.

---

## 1. Architecture

```
nsd/                    # single source of truth for math
  bt.py                 # BT likelihood, fit_bt_exact, teachers
  kappa.py              # F, U, κ / κ_abs / κ_gated / ρ / τ_EB / κ_cal
  stats.py              # bootstrap, Wilson, Fisher exact, Holm, AUROC
  provenance.py         # results/registry JSON records
  toy/                  # env, policies, queries, closed-loop runner
    env.py
    policies.py
    queries.py
    runner.py           # ProcessPoolExecutor; thread caps in workers
    configs/            # YAML/dataclass configs for C2–C6 studies

tools/                  # seed guard, job generator, prereg lint, macros
tests/                  # reference / differential / property / fire / golden
results/registry/       # provenance JSON
results/theory/legacy/  # unmodified pre-migration scripts (regenerate old numbers)
paper/generated/        # numbers.tex from macros
```

**Data flow**

1. Toy configs → `nsd.toy.runner` → imports `nsd.bt` / `nsd.kappa` / `nsd.stats` → registry + figures.  
2. Walker dumps → `results/probe_nullspace_drift.py` → imports `nsd.kappa` (primary columns byte-stable) → CSV/JSON → registry.  
3. Paper → `tools/export_macros.py` → `paper/generated/numbers.tex` only (no bare result literals).

No estimator, metric, fit, test, or teacher may be copy-pasted into a script after this foundation.

---

## 2. Module map (responsibilities)

| Module | Owns | Must not |
|--------|------|----------|
| `nsd.bt` | SUM-NLL + Gaussian prior MLE (`fit_bt_exact`, Newton→L-BFGS, ‖∇‖<1e-8, raise on fail); Laplace; Mistake / BT / Equal / `bt_matched` teachers | silent truncation; mean+fixed-ridge as default |
| `nsd.kappa` | One F/U/κ family for toy **and** Walker | per-script κ clones |
| `nsd.stats` | Bootstrap (percentile + BCa), Wilson, Fisher exact, Holm, AUROC+CI | ad-hoc CI code in sims |
| `nsd.provenance` | SHA-256 inputs/outputs, commit, seeds, command; refuse dirty deps | hand-typed numbers |
| `nsd.toy` | Config-driven closed loop; parallel seeds | per-study duplicated loops |
| `tools/*` | Seed YAML guard, job render, prereg timeline lint, LaTeX macros | hand-edited divergent jobs |

Legacy: `fit_bt_mle_truncated_legacy` remains for golden pre-C6 reproduction only.

---

## 3. Testing strategy (five kinds)

1. **Reference** — `fit_bt_exact` vs sklearn LogisticRegression to 1e-5; bootstrap vs `scipy.stats.bootstrap`; Wilson vs closed form / statsmodels.  
2. **Differential** — fast κ family vs slow element-wise references on many small random cases.  
3. **Property (hypothesis)** — eigenvalues of U ∈ [0,1]; scale invariances where claimed; independent ensemble members; matched-teacher accuracy → target.  
4. **Can-it-fire** — collapse rule, every pass rule, κ variants, seed guard, prereg linter: fire on planted positives, silent on planted negatives; **no PASS on all-zero / constant input**.  
5. **Golden** — legacy path reproduces `c6_original_baselines`; exact path reproduces C6 audit numbers; probe primary smoke CSV SHA-256 unchanged after library switch.

`make check` = ruff + mypy(nsd) + pytest + seed guard + prereg lint + paper-number check.

---

## 4. Provenance model

`nsd.provenance.record(name, inputs, outputs, seeds, command)` writes `results/registry/<name>_<utc>.json` with SHA-256 of every path, `git rev-parse HEAD`, and seeds. Refuses if any dependency path has uncommitted modifications (`git status --porcelain`). Paper macros read only registry records.

---

## 5. Parallel execution model

`ProcessPoolExecutor` over seeds. Each worker sets `OMP_NUM_THREADS=VECLIB_MAXIMUM_THREADS=OPENBLAS_NUM_THREADS=1` **before** importing NumPy. Serial vs parallel must be bit-identical for fixed seeds. Report speedup on C6 R3 selection config (high-d windowed vs fixed_cross grid).

---

## 6. Adding a new experiment

1. Write / amend a dated prereg (never edit a committed prereg in place).  
2. Register seeds in `results/seed_registry.yaml`; regenerate `SEED_REGISTRY.md`.  
3. Add a toy config or Walker job YAML; render jobs via `tools/make_job.py`.  
4. Implement only by importing `nsd.*`.  
5. Add can-it-fire + golden/regression tests.  
6. Run; `provenance.record`; export macros if paper-facing.  
7. `make check` on a clean tree before commit.

---

## 7. Bug-class table (what each piece kills)

| Bug class (already hit this project) | Guard |
|--------------------------------------|-------|
| Copy-pasted math with divergent settings (C6: under-converged SGD, MAX_FIT=400, mean+ridge) | Single `nsd.bt.fit_bt_exact`; no silent truncation; raise on non-converge |
| Estimator bug nobody checked (mixed ensemble feature spaces) | Differential tests vs slow reference; one `nsd.kappa` |
| Pass rule that cannot fail (H1 mono PASS on all-zero drift) | Can-it-fire / can-it-fail tests |
| Seed collision by memory (held-out 21021–23) | YAML registry + `tools/check_seeds.py` on every job |
| Hand-copied jobs / absurd walltimes | `tools/make_job.py` from one template |
| Hand-typed / untracked paper numbers (43 vs 44) | Registry + macros + bare-literal lint |
| Prereg integrity by care alone | `tools/check_prereg.py` (commit time ≺ jobs/analyses/run starts) |
| Replica reads outside its allowlist | `tools/replica_sandbox.py`. The replica's working directory is a fresh directory outside the repo that contains only allowlisted files |

---

## 8. Probe sacredness

Primary probe columns are pre-registered. After switching to `nsd.kappa`, regenerate smoke primary CSV and require SHA-256 match to the golden committed smoke artifact. Corrections → new columns + dated amendment only.

---

## 9. Implementation order (this Phase B)

1. Commit this plan alone.  
2. Scaffold `nsd` + `pyproject.toml` + `requirements-dev.txt` + `Makefile`.  
3. Port `fit_bt_exact` / legacy / teachers / κ / stats / provenance.  
4. `git mv` tests into `tests/`; expand five test kinds.  
5. Guards: seed YAML, job generator, prereg lint, macros; commit cited summaries + scripts.  
6. Snapshot sims → `results/theory/legacy/`; migrate to configs.  
7. Wire probe to `nsd.kappa`; verify smoke hash.  
8. README “How to reproduce”; finalize this doc to match reality.  
9. Gate: `make check` clean; goldens pass or documented findings; smoke hash unchanged.

---

## 10. Independent replica launches

A replica allowlist that lives only in the launch instruction does not hold. Future replica launches use `tools/replica_sandbox.py`. Copy the allowlisted files into a fresh directory outside the repo, set the replica's working directory to that sandbox, and do not give the replica a path into the repo. The tool refuses a destination inside the repo and writes a SHA-256 manifest of every copied file. A file that is not on the allowlist is absent from the sandbox. This is mandatory. A launch whose tools can open a path outside that directory has left the guard. The sandbox makes non-allowlisted files absent from the working tree. It does not by itself confine a process that can read the rest of the disk.

The sandbox removes forbidden files from the replica's working tree but does not confine a subagent, whose tools can still read the rest of the disk (shown by the F-STOC rerun, e01ad86). For any replica whose blindness a verdict depends on, the replicator must be a separate top-level session whose workspace root is the sandbox directory, launched by Josh rather than spawned by the analysis agent. Its returned object is committed before comparison, as now.
