# Plan B blinding log

This ledger records any known opening of Plan B CARC logs or output files. Every
fact below comes from Josh's sacct/sbatch/tail output on 2026-10-06.

## 2026-10-06 runtime tail deviation

For a runtime check, Josh ran `tail -3` on
`carc/logs/planb-rime-12747853_0.out` (Plan B arm B, task 0, seed 21154).
Josh and Claude saw the three displayed training-log lines.

The three lines were steps 151000-153000 and included training-log fields `R`
(learned reward) and `TR` (true return). The `TR` values shown were `319.3418`,
`394.2014`, and `424.7793`.

No other Plan B log line or file was viewed. These values are mid-training,
before the 190k freeze, and are not the final-return endpoint. They were not
used for any decision. The runtime conclusion used only `S` (step) and `D`
(seconds per 1000 steps).

Future runtime checks must filter to step and duration fields only, for example:

```bash
grep -o "S: [0-9]*\|D: [0-9.]* s"
```

The Plan B Stage B results file must reproduce this entry in its deviations
section.
