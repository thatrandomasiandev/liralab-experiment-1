# SENIOR 2025 — Query selection + preference-guided exploration

**Citation:** *SENIOR: Efficient Query Selection and Preference-Guided Exploration in Preference-based Reinforcement Learning.* arXiv:2506.14648.  
**PDF:** `pdfs/senior2025.pdf` (full-read).  
**Quality:** provisional. Close hit from search Q8 (O31).

## Setting

PbRL robot manipulation. **MDS:** select segment pairs with clear motion and distinct directions (KDE on states) for easy human labeling. **PGE:** intrinsic reward toward high-preference, low-visit states.

## Overlap with C3 / O31

| Claim | Overlap | Notes |
|-------|---------|-------|
| Query selection | **partial** | Task-related / easy-to-compare pairs — not InfoGain, not \(Um\). |
| **C1–C2** | **none** | |
| Steer distinct? | Supports that many selection heuristics exist; **none** match drift-spanning \(|\langle\Delta g,Um\rangle|\). |

## Cite as

Additional PbRL query-selection baseline family (motion distinction), for related-work completeness.
