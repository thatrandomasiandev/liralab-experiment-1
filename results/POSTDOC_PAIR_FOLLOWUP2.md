# Answer to Ruiqi — three follow-ups (Exp1)

## Draft reply (send this)

Agreed. The useful question is why two RMs with nearly the same pairwise accuracy can push RL opposite ways, not whether Mistake noise can hurt PEBBLE in general. I stayed on the existing ε=0.2 runs (12348, 20011, 20012) and packaged the three checks you asked for into one analysis (`exp1_ruiqi_three_asks.py` / `ruiqi_three_asks_summary.json`).

On timing, I used training-log rolling 40-episode proxy–true correlation against true-return collapse (roll20 mean &lt; 100 after 150k). Fail 12348 first goes negative around 123k and spends about 78% of post-100k windows negative; true return only collapses near 229k (about 106k steps later). Block corr over [100k, 190k] is ~0.12 for fail versus ~0.67 and ~0.54 for the survivors; after freeze those become ~−0.47 versus ~0.96 and ~0.98. So the bad ranking is sitting in the on-policy stream before the policy dies. I also ran offline rollouts at every saved checkpoint (N=30). Those did not flip fail’s episode Pearson negative before collapse, and freeze sign is unstable across probes, so I’m treating logs as the timing evidence and offline checkpoint Pearson as secondary.

On freeze-time predictors across the three ε=0.2 seeds, held-out at freeze is 0.597 / 0.598 / 0.638 for final returns ~43 / ~646 / ~864, so it still barely separates fail from 20011. Pre-freeze episode correlation over [150k, 190k] tracks final return better in this n=3 (r≈0.87 vs held-out ≈0.73; fixed-ref ≈0.76). Caveat: n=3, and 20012 beats 20011 on return with a slightly lower pre-freeze corr, so this is directional, not a locked ranking rule.

While compiling that I also checked fixed-ref drift (first minus last update). Fail’s fixed-ref accuracy falls; the survivors improve. That sits next to the held-out tie and fits “the early oracle set is rotting under noise on the failing seed.” Average ensemble disagreement at freeze still does not separate them.

On the reading: one line says preference RMs can fit pairs and still mis-rank the behaviors you optimize (Tien; Kim on RM benches vs post-optimization performance). Another says optimizing a flawed proxy hard enough, or under a shifted policy distribution, drops gold performance (Gao; Hu on PEBBLE). Our freeze snapshot looks like the first (matched held-out, opposite episode Σˆr↔Σr, similar visitation, cross-RM score corr ~0). The post-freeze fail curve looks like the second (proxy climbs, true collapses). For the writeup I’d center “pairwise accuracy can hide a bad return ranking that SAC then compounds,” not “noise hurts PEBBLE.”

Preference buffers still weren’t saved. I can add a dump hook and optionally re-run those seeds to 190k if we want buffer composition; otherwise I’d keep n small (denser log alignment with a fixed collapse definition) rather than widen the noise sweep. Links separately.

### Links

- https://arxiv.org/abs/2210.10760
- https://arxiv.org/abs/2204.06601
- https://arxiv.org/abs/2305.17400
- https://arxiv.org/abs/2505.12763

---

## Experiment pointer

| Ask | Primary evidence | Artifact |
|-----|------------------|----------|
| Timing | Log rolling corr vs collapse | `ruiqi_three_asks_summary.json` Q1; fig panel 1 |
| Freeze predictors | n=3 corr table | same JSON Q2; fig panels 2–3 |
| Lit | Two schools mapped to Walker | JSON Q3 + `LIT_NOTES_RM_FOR_RL.md` |
| Offline ckpt probe | Secondary / noisy | `pair_checkpoint_timing.json` |
