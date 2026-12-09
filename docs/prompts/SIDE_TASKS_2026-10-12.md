# Side tasks while the P5 gate runs — 2026-10-12

Two prompts. Run each in its own fresh session and its own worktree. Neither may touch `exp1-flap-replay` or any file the running replay writes.

Rules for both:
- Never run `ssh`, `scp`, `sbatch` or any CARC job. Write scripts for Josh to run.
- Never open a phase-2 outcome file.
- Never edit `results/flap_replay/PLAN.md`.
- One logical step per commit, with a one-sentence message.
- Follow `.cursor/rules/`.

---

## Side task A — CARC array for replay families (b) and (c)

Before starting the session:
`git worktree add ../exp1-replay-carc -b flap-replay-carc flap-replay`

```
Prepare everything Josh needs to run the remaining FLAP offline-replay families on CARC CPU nodes, so he can submit the moment the P5 gate passes. Do not run anything on CARC.

READ
- results/flap_replay/PLAN.md (locked at 260c4ef; do not edit) and results/flap_replay/STATUS.md
- tools/flap_replay.py: its CLI, its outputs, and how it writes one JSON per seed only after the seed returns
- tests/test_flap_replay.py
- tools/make_job.py and carc/jobs/specs/*.yaml (house job style)
- tools/planb_stage_a_copy.sh and tools/phase2_audit_listing.sh (house copy and listing style)
- results/PHASE2_PREREG.md §6 (how a shipped archive carries SHIPPED_COMMIT)
- carc/README.md
- docs/ENGINEERING.md

BUILD
1. Inventory. Build results/flap_replay/carc_inventory.txt from local BPref/exp: one line per run, with family (b) = the stoc btmatched, beta0.25 and ε=0 oracle runs, and family (c) = the Plan B control and RIME runs. Each line gives the experiment tag and seed. Exclude family (a); it stays on the laptop.
2. Names-only check. Write tools/flap_replay_carc_listing.sh on the pattern of phase2_audit_listing.sh: stat only, names and sizes, no contents. It confirms that every inventory run has the files the driver needs on CARC under /project2/biyik_1165/jjt_373/LIRALab-Experiment-1. Josh runs it and pastes the output.
3. Ship. Write tools/ship_flap_replay.sh. It builds an archive of exactly the code the driver imports, at the current flap-replay commit, with a SHIPPED_COMMIT file following the phase-2 provenance pattern, and prints the scp and extract commands for Josh. No outcome or result files go in the archive.
4. Array job. Create carc/jobs/specs/flap_replay_array.yaml and render it with tools/make_job.py.
   - CPU partition, not gpu. Confirm the partition name from carc/README.md or CARC docs and quote the source.
   - One array task per inventory line; --cpus-per-task equals the driver's --threads.
   - A time limit from the measured per-seed laptop time in STATUS.md, times 2.
   - Each task writes its JSON to results/flap_replay/runs/ on CARC under the driver's normal filename.
   - Each task refuses to overwrite an existing JSON.
   - Each task records hostname, CPU model, thread count, and Python/NumPy/Torch versions inside the JSON. Add that field to the driver behind a keyword if it doesn't exist, test it, and confirm that existing laptop JSONs still validate.
5. Cross-platform check. Add one array task that reruns seed 21051 (already done on the laptop) to a separate filename. Write tools/compare_replay_platforms.py, which reports the max absolute difference on every numeric field between the laptop and CARC JSONs for that seed. Pre-state in results/flap_replay/CARC_PLAN.md that a difference which flips any pass-rule comparison is reported as platform-sensitive.
6. Copy back. Write tools/flap_replay_carc_copy.sh on the pattern of planb_stage_a_copy.sh. It pulls only results/flap_replay/runs/*.json for inventory seeds plus the 21051 platform-check file. It verifies every name against the inventory and refuses anything else.
7. Runbook. Write results/flap_replay/CARC_RUNBOOK.md listing Josh's exact commands in order: listing, ship, submit, monitor, copy back, commit, compare.

TESTS
- Inventory parsing.
- The overwrite refusal.
- The platform field.
- The copy script's name filter, on a synthetic listing.

Report with three headings: Ready, Not evidence yet, To claim a finding.
```

---

## Side task B — Paper v3 skeleton around FLAP

Before starting the session:
`git worktree add ../exp1-paper-v3 -b paper-v3 main`

```
Build the skeleton of the FLAP paper as paper/main_v3.tex. Do not edit paper/main_v2.tex or its ledger. Use paper/neurips_2026.sty. Every result that does not yet exist is a PENDING macro. Write no numbers except values that already have a committed source, and each of those needs a row in the new ledger.

READ
- paper/main_v2.tex and results/review/PAPER_CLAIMS_LEDGER.md (house style; which existing claims are reusable)
- results/review/lit/FLAP_NOVELTY_2026-10.md (the positioning sentence and the five reviewer citations)
- paper/theory/flap_theory.tex (results, the "What fails" section, the Bernstein bound)
- docs/FLAP_SPEC.md
- docs/prompts/FLAP_AGENT_PROMPTS_2026-10-11.md (method paragraph, tiers)
- results/PHASE2_PREREG.md and its amendments (what phase 2 will and won't claim)
- results/PLANB_RIME_RESULTS.md
- results/STOC_TEACHER_RESULTS.md
- results/GAUGE_TEST1P_RESULTS.md
- .cursor/rules/

STRUCTURE (section titles may change; content may not be invented)
1. Introduction. The phenomenon: equal held-out accuracy, opposite outcomes (M1). Flips, not accuracy, drive the damage (Plan B M16/M17, the teacher contrast L2). The claim: in-sample filters and ensembles can miss memorized flips, and FLAP hedges against them at every query. The contributions list stays in sync with the theory note.
2. Related work. Robust PbRL (RIME, MCP, TREND, R3M, TriTrust); pessimism in RLHF (Zhu, Zhan, Mandal); ensembles and overoptimization (Coste, Eisenstein, Gao); influence for reward models (Min). Use the positioning sentence from the novelty file verbatim in meaning.
3. Setting and diagnosis. Phase 2 and the Amendment 2 blind-spot gate, written with \PENDING placeholders and with both the GO and NO-GO readings drafted in comments.
4. Method. FLAP with the bernstein_cs bound as primary, the O(d²) precompute, the K-fold flip posteriors, and post-freeze use. One algorithm box.
5. Theory. Only results the note proves, each with its assumption in the statement. Conjectures are labeled. Include the coverage caveat for z=1.64.
6. Experiments. Tiers 1–3, comparators (ZHU, SANDWICH, ENSLCB, RIME, QPA+RIME), metrics (IQM with CIs, CVaR20, best-of-n gold curve), all as PENDING tables and figure placeholders, plus the offline replay as a PENDING subsection.
7. Limitations. Scripted teachers; the isotropic-noise regime where FLAP shouldn't help; the last-layer linearization; DPO out of scope; consensus bias; collapse too rare to test.
8. Appendix. Gauge/Test 1P as a negative result (one page, from the ledger); pre-registration and replication protocol; determinism.

DELIVERABLES
- paper/main_v3.tex, plus paper/generated/numbers_v3.tex for macros, with every PENDING macro defined as a visible placeholder.
- results/review/PAPER_V3_CLAIMS_LEDGER.md with one row per sentence that makes a claim: status PROVED, CONFIRMATORY-MEASURED, REPORT-ONLY or PENDING, plus file and key.
- Compile with latexmk. Check every page of the PDF visually and leave zero overlapping text, figures or tables. Fix any overflow before committing.
- Apply the avoid-ai-writing rule to all prose.

Report with three headings: Ready, Not evidence yet, To claim a finding.
```
