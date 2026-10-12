# FLAP offline replay

Label: EXPLORATORY.

The pass rule is false. The Q1 clause is false. The Q2 clause is true. FLAP_B is bernstein_cs. Averaged over the Stoc Mistake runs, the mean Spearman is 0.0319509 for bernstein_cs, 0.458638 for rhat, and 0.434514 for zhu. The keys are q1.stoc_mean_spearman.bernstein_cs, q1.stoc_mean_spearman.rhat, and q1.stoc_mean_spearman.zhu. Seeds without a finite run mean: [].

On seed 21053 the predicted pattern is true (q2.pattern.21053.holds). On seed 21055 it is true (q2.pattern.21055.holds). The peak and last archive steps are 210000 to 490000 for 21053 and 210000 to 490000 for 21055.

Ledger M2, copied from the phase-1 sanity-gate registry into this summary, marks the gate "FAIL". The collapse step on 20011 is 194000. The collapse step on 12348 is "none". The collapse step on 20012 is "none". Those three seeds are outside the Stoc Mistake average. 12348 is not treated as the collapsed seed of the phase-1 rerun.

Q6 is not part of the pass rule. The coverage bar stored with the summary is 0.95. Pooled coverage is 1.0 for bernstein_cs, 0.992967 for normal_z, 0.99846 for zhu, 0.90071 for sandwich, and 0.693917 for enslcb. Eligibility is true, true, true, false, and false. The keys are q6.pooled and q6.eligible.

Phase-1 run-mean Spearmans, outside the pass average: seed 12348 bernstein_cs -0.444314 (q1.phase1_per_seed_mean_spearman.12348.bernstein_cs); seed 20011 bernstein_cs -0.392005 (q1.phase1_per_seed_mean_spearman.20011.bernstein_cs); seed 20012 bernstein_cs 0.0630514 (q1.phase1_per_seed_mean_spearman.20012.bernstein_cs).

Q3 on the Stoc Mistake freeze archive, Spearman of mean penalty with last-20 true return: bernstein_cs 0.272727, zhu 0.345455, sandwich -0.127273, enslcb -0.00606061. Keys: q3.stoc_mistake.<method>.spearman.

Q5 marks the penalty as evaluated on new states for 13 of 13 scored runs with post-freeze archives (q5.n_runs_new_states).

A null on uniform Mistake noise together with a GO on Amendment 2 is a contradiction to report. A null together with a NO-GO is the expected regime limit, not a refutation. Amendment 2 has not been scored. This caveat waits on that verdict.

Amendment 2 has not been scored here. The verdict field is null.

The pass rule fails, so this replay stops. Families that were not started: ["btmatched", "beta025", "oracle", "planb_control", "planb_rime"]. P7, P8, and P10 compute does not start.

On-disk Stoc Mistake seed count: 10.
