# ATTACKS — theory package (C4)

| # | Attack | Answer / limitation |
|---|--------|---------------------|
| A1 | T1 not new | **Agree.** Zhu Lemma 3.1 cite. |
| A2 | Old T2 assumed drift | **Agree.** Demoted to post-drift Prop. |
| A5/O36 | No Mistake drift in linear toy | **Q7:** MLP features restore Mistake drift (ε=0.2 mlp≈0.25–0.33); linear base stays 0. Walker uses neural RM — closer to mlp than linear. |
| A8 | Steer ≻ cross | **FAIL** (C3). Method = cross-time. |
| A14/O37 | κ lead | **Q6 FAIL** even with κ_pred + delayed-harm L=0.5. |
| A15 | κ-triggered saves budget | **Q5 FAIL:** no eligible high-d setting (fixed_cross never cuts ≥50%). |
| O39 | C3 H3 invalid | **Agree.** β=0.25 broken; C4 selection confirms fixed_cross weak in high-d soft BT. |

## Hostile reviewer should reject

- κ-triggered / κ_pred-triggered / steer as theory-backed Walker methods from this package.
- Claiming linear-toy Mistake non-drift transfers to Walker without Q7 MLP caveat.
