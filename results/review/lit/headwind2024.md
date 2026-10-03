# Rashidinejad & Tian 2024 — Sail into the Headwind

**Citation:** Paria Rashidinejad, Yuandong Tian. *Sail into the Headwind: Alignment via Robust Rewards and Dynamic Labels against Reward Hacking.* arXiv:2412.09544v1 (12 Dec 2024). FAIR, Meta. No venue on the PDF.  
**PDF:** `pdfs/headwind2024.pdf` (main text; finite-sample proofs sampled, not re-checked equation by equation).  
**Quality:** provisional. The Type I / Type II split is sharp and proved for a stylized preference-optimization setting; the AlpacaEval gains are an LLM bake-off and do not identify a mechanism on Walker.

## Exact claims

1. Two hacking modes from finite-sample fluctuations in an offline preference dataset (Abstract, p. 1):
   - **Type I:** “subpar choices appearing more favorable.”
   - **Type II:** “decent choices appearing less favorable.”
2. “many (mainstream or theoretical) preference optimization methods suffer from both” (Abstract, p. 1).
3. Type I, more tightly (p. 4): “Type I Reward Hacking occurs when poorly covered, subpar choices in the dataset appear more favorable due to statistical errors,” and “the existence of a single sample on a low-reward action can overwhelm many preference optimization algorithms” even when high-reward actions are well covered.
4. **POWER** mitigates Type I by combining Guiaşu weighted entropy with robust reward maximization, with a finite-sample guarantee of competing with the best policy covered by the data (Abstract, p. 1).
5. **Dynamic labels** mitigate Type II by moving labels toward “stationary labels,” which “result[s] in diminishing gradients for untrustworthy samples” (Abstract, p. 1). POWER-DL reports up to +13.0 AlpacaEval 2.0 and +11.5 Arena-Hard over DPO (Abstract, p. 1).

## Setting and method

Offline preference optimization for language models (DPO-style), not online PbRL and not a frozen reward model inside SAC. Robust reward maximization is a worst-case / coverage-aware objective. Dynamic labels edit the training signal; they are not a constraint on an already-fitted reward’s null directions.

## Overlap with A, B, C, and memorization

| Question | Overlap | Quote / locus |
|----------|---------|----------------|
| **A** | **none** | Hacking is finite-sample mis-coverage of actions in a fixed dataset. Not common-mode cancellation inside a window of one policy, and not a direction that stays unidentified after the labels are fit. |
| **B** | **none** | No pre-optimization test of whether the fitted reward’s on-policy ranking is pinned. Untrustworthy samples are handled by changing labels during optimization. |
| **C** | **partial on the pessimism side only** | POWER’s robust objective is another worst-case answer to unreliable reward signal. It is not a neutral dual variable on one unidentified direction, and it does not stay binding after a label budget is exhausted without further label edits. |
| **Memorization** | **none** | “Untrustworthy samples” are a coverage/statistics category. They are not shown to be flipped labels memorized along a progress feature. |

## What we must cite / not reinvent

Cite the Type I / Type II split if we talk about finite-sample preference noise creating both false favorites and missed good actions. Do not fold gauge neutrality into POWER.
