# Hatgis-Kessell et al. — PBRR (Preference-Based Reward Repair)

**Citation:** Hatgis-Kessell, Mondal Bhamidipaty, Brunskill. *Repairing Reward Functions with Feedback to Mitigate Reward Hacking* (method: PBRR). arXiv:2510.13036.  
**PDF:** `pdfs/hatgis2025_pbrr.pdf` (full-read).  
**Quality:** provisional (recent arXiv; clear problem statement).

## Setting

Starts from a **hand-specified proxy** reward that is already mostly right but induces hacking. Learns an additive transition-dependent correction from preferences. Exploration elicits preferences between **proxy-trained policy trajectories vs a reference policy**. Cumulative-regret theory in tabular domains.

## Exact claims

1. Repairing a proxy needs far fewer preferences than learning from scratch.
2. Targeted exploration: proxy-policy vs reference-policy trajectory pairs.
3. Preference objective updates only transitions incorrectly assigned high reward.
4. Tabular regret matches prior PbRL up to constants; strong empirics vs scratch RLHF.

## Overlap with our C1 / C2 / C3

| Claim | Overlap | Notes |
|-------|---------|-------|
| **C1** | **none / weak** | Reward hacking of a *specified* proxy, not BT null space of online preference RMs. |
| **C2** | **none** | |
| **C3** | **partial query type** | Proxy-vs-reference trajectory comparisons resemble “progress / reference” audits. Selection is repair-driven, not \(Um\)-scored. Setting assumes human-specified proxy — we learn RM from scratch in PEBBLE. |

## Cite as

Related “compare current optimiser trajectory to a reference” idea; different problem (proxy repair).
