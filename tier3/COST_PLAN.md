# Tier 3 subset timing

No stage has a measured A100-hour cost. `tier3/cost_measurements.json` keeps nulls until the commands below are run on the A100 80GB node, after the P5 pass rule, with the three weight directories already on disk. This plan does not download them.

Weights, from `tier3/models.py`:

- `WEIGHTS_DIR/policy` — `Qwen/Qwen2.5-0.5B-Instruct` at `7ae557604adf67be50417f59c2c2f167def9a775`
- `WEIGHTS_DIR/proxy_backbone` — `Qwen/Qwen2.5-0.5B` at `060db6499f32faf8b98477b0a26969ef7d8b9987`
- `WEIGHTS_DIR/gold` — `Skywork/Skywork-Reward-V2-Qwen3-0.6B` at `8c14a4e9e6321deaf572544339b16b8d6bbe8886`

Put the instruction strings in `WEIGHTS_DIR/../prompts.json` as a JSON list. The runner keeps 1% of that list, and at least one id, using `tier3.prompts.subset_ids`.

Proxy training and fold refits read `tier3_subset_out/pairs.npz` with arrays `features`, `seg1_index`, `seg2_index`, and `labels`. The features are the frozen last hidden state of the proxy backbone (width 896). The runner does not write a shard when that file is missing.

## Commands

Print them:

```bash
python -m tier3.cost print-commands --weights-dir WEIGHTS_DIR
```

Run each line on the node. `/usr/bin/time -p` prints `real` in seconds. Paste that number, pointing `--measurements` at a copy if you want to leave the committed null file untouched:

```bash
python -m tier3.cost record --stage generation --elapsed-sec REAL_SECONDS --measurements tier3/cost_measurements.json
```

The projection appears only after every stage has an `elapsed_sec`. It divides the sum of those hours by `0.01`. That assumes wall time scales with the prompt count. The full run stays unmeasured.

Slurm wrapper, not submitted from this setup: `carc/jobs/tier3_subset_a100.job`. Its wall clock is `make_job.py`'s placeholder for a GPU other than V100 or P100 (`08:00:00`), and its memory is the tool default `32G`. Those are not measured A100-hours.
