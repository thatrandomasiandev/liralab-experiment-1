# Novelty verdict — posterior dependence of corrected preference labels

**Date:** 2026-10-18  
**Question:** Is preserving posterior dependence between corrected preference labels a novel direction?  
**Search:** Google Scholar Labs, run by Josh with Claude, on 2026-10-18. This note is the reading check of that search, not a second independent sweep of every descendant.  
**Search trail:** `results/review/lit/SEARCH_LOG_LABEL_DEPENDENCE.md`.  
**Read date for every source below:** 2026-10-18.

“Not found” means not found in that Scholar Labs list or in the papers and follow-up queries recorded here. It is not a certificate that no such paper exists, and it is not a license to write “first.” Not found is never novel.

---

## 1 — ESTABLISHED, with a narrower object than the slogan

Joint inference of a latent true label and annotator reliability is old. It is not the same object as a joint posterior over the corrected labels.

What the opened papers actually do:

- Dawid and Skene (Applied Statistics 1979), §2, treat the true response as missing data and estimate each observer’s error rates by EM when the truth is unavailable. They also state the assumption the later dependence work drops: “The responses given by a single patient to successive clinicians … are independent, given the true response.”
- Venanzi, Guiver, Kazai, Kohli, and Shokouhi (WWW 2014) learn community confusion matrices, community membership, and the aggregated label together. The abstract’s target is accuracy of the aggregated label when each worker has few labels, not uncertainty after aggregation.
- Chen, Bennett, Collins-Thompson, and Horvitz (WSDM 2013), §2–3, put a quality parameter \(\eta_k\) inside a Bradley–Terry likelihood. A perfect annotator (\(\eta_k=1\)) recovers Bradley–Terry; a spammer (\(\eta_k=0.5\)) drops out; a malicious annotator (\(\eta_k=0\)) is automatically flipped.
- Li, Rubinstein, and Cohn (ICML 2019) do model worker correlation, but the inference does not preserve the joint posterior. Section 4.4 rejects EM point estimates because they “lose the uncertainty information,” then approximates the posterior by mean-field variational inference. Section 4.2 still generates worker labels independently inside a subtype. Listing EBCC as evidence that posterior dependence is already kept is a misreading.

The established fact is joint estimation of truth and reliability under a conditional-independence likelihood. The dependence among corrected labels that comes from uncertainty in a shared annotator parameter is a different claim, and it is claim 2.

## 2 — ESTABLISHED for the variance fact; two of the named papers do not carry it

Preserving the uncertainty that couples imputations changes downstream variance. That is Rubin’s proper multiple imputation, as reviewed by Murray. The matched-marginal contrast — same completed-data mean, different variance, depending on whether the imputation respects clusters — is explicit in Bailey, Andridge, and Shoben (2020).

What survives:

- Murray (Statistical Science 2018), §3.3.1 and §4.1. Proper imputation requires the between-imputation variance to track the variance of the repeated completed-data estimate. “Methods that do not appropriately reflect both sources of uncertainty tend to violate (3.8) and underestimate the between-imputation variance.” The mechanism is the compositional draw: sample the imputation parameter from its posterior, then sample the missing values given that draw. Plugging in an MLE and then imputing fails condition (3.8).
- Bailey, Andridge, and Shoben (BMC Medical Research Methodology 2020), Background. Imputation that ignores clustering underestimates the variance of the treatment-group mean; fixed effects for clusters overestimate it. Both can still give an unbiased mean. That is the matched-marginal contrast: “Neither of these models are congenial to a random effects analysis model, but they still produce unbiased estimates of the treatment group mean. However, these imputation models result in biased estimates of the variance.”
- Lüdtke, Robitzsch, and Grund (Psychological Methods 2017), abstract. “Ignoring the multilevel structure in the imputation may lead to substantial negative bias in estimates of intraclass correlations.”
- Andridge (Biometrical Journal 2011), §1, cites Taljaard et al. (2008): ignoring clusters inflates Type I error once the intraclass correlation is not tiny. Andridge’s own theorem is the other mistake. Fixed-effects cluster dummies make the multiple-imputation variance estimator positively biased, and the overestimation is worse at small intraclass correlations.
- Drechsler (Journal of Educational and Behavioral Statistics 2015), introduction. Standard software “assume[s] that observations are independent and ignore[s] intercluster correlations.” The paper’s own comparison is fixed-effects dummies against a multilevel imputation model. Cluster effects and the between-cluster variance are biased under the dummy model; fixed-effect coefficients usually are not.

Scholar Labs was wrong on two citations in this item:

- Nielsen (International Statistical Review 2003) was read from the abstract only. The full text is closed (Semantic Scholar open-access status CLOSED; Project Euclid is subscriber-only). The abstract does not say that Bayesian draws preserve dependence and thereby fix uncertainty. It says the opposite of that slogan: “Bayesian multiple imputation does not generally lead to proper multiple imputations,” and it is “inefficient even when it is proper.” Murray cites Nielsen for inconsistency of the multiple-imputation variance estimator, not as a positive theorem that posterior dependence fixes it.
- Rao (JASA 1996) was also read from the abstract only; the PDF is closed. The abstract is a single-imputation adjusted jackknife for stratified sampling. It is not a result about posterior dependence among multiple imputations.

The mapping that survives is Bailey’s, not a vague “impute with clusters.” Josh’s matched-marginal contrast lines up with Bailey’s ignore-clusters arm versus a cluster-aware arm: the completed-data mean can match while the variance does not. Andridge and Drechsler are the fixed-effects-dummy arm, which is a third procedure and can overstate variance.

## 3 — CLOSE PRIOR WORK, and the axis is judge dependence

Balasubramanian, Podkopaev, and Kasiviswanathan (arXiv:2601.22336, 29 Jan 2026) state the miscalibration claim directly. Abstract: methods based on conditional independence “can flip the Bayes label despite matching per-annotator marginals,” and “Ignoring such dependencies can yield miscalibrated posteriors and even confidently incorrect predictions.”

Section 3.1 makes the marginals identical on purpose. In the Curie–Weiss example, \(P(J_j=1\mid Y=y)=1/2\) for every judge and both labels, so each marginal is uninformative. The conditional-independence predictor replaces the joint by the product of those marginals, the likelihood ratio is identically 1, and its risk stays at the prior. The Bayes rule, which uses the dependence, has risk going to 0 as the number of judges grows. Section 3.2 says the same failure “can remain true even when individual marginals are (slightly) informative.”

This is a preprint, so it is provisional, but it is too close to omit. The dependence they model is among judges on one item (shared architecture, prompts, and failure modes). It is not repeated labels from one human annotator, and it is not a Bradley–Terry reward posterior. The axis difference has to be stated. It does not create a free contribution.

## 4 — DOES NOT SURVIVE as stated

“Annotator-clustered uncertainty for Bradley–Terry is routine practice” is not what these four citations show.

- Li and Bakker (arXiv:2604.02592v3, 2026), Supplementary Information A.1, do the thing: “a Bradley-Terry logistic model with standard errors clustered by rater” on Community Notes ratings (\(\beta=0.178\), SE \(=0.035\)). That is an off-the-shelf analysis in a field evaluation, not a methods result. Their main rating model (Table 1, Model 3) clusters ordinary least squares by note and rater, which is the same habit applied outside Bradley–Terry.
- Salinas et al. (SSRN 6849678, 26 May 2026), “Law Professors Prefer AI Over Peer Answers,” does fit Bradley–Terry. Supplementary Information D quantifies uncertainty with “the Huber White’s ‘sandwich’ covariance,” following Chiang et al., not with errors clustered by annotator. The two-way cluster-robust standard errors, clustered by judge and by question–answer pair, are on a separate logistic regression of textual feature differences (Supplementary Information I).
- RankJudge (Tang et al., arXiv:2605.21748, 20 May 2026), Appendix B.1, uses a cluster-robust sandwich for Bradley–Terry Elo, but the cluster is the conversation pair: “a pair that happens to be ambiguous will fool many judges simultaneously.” That is dependence among judges on one item. It is the Balasubramanian axis, not annotator clustering.
- Sween (2025), SSRN 5991014, was not opened. The SSRN abstract page returned a Cloudflare block. Web search on the abstract id and on “Sween” plus cluster-robust Bradley–Terry did not return this paper. The number 5991014 hits unrelated OSTI, zbMATH, and IEEE records. This citation does not survive.

Cluster-robust standard errors are routine in regression. One 2026 field paper clusters a Bradley–Terry logit by rater. That is not a literature showing that annotator-clustered Bradley–Terry uncertainty is settled practice, and it is not a theorem about posterior dependence among corrected labels.

## 5 — Remarks only, and one of them is not found

**(a) Zhu-style confidence sets under annotator clustering.** This remains unshown. It is a remark, not a contribution.

Zhu, Jordan, and Jiao (ICML 2023; arXiv:2301.11270 read 2026-10-18) build the pessimistic MLE confidence set from a sum of per-comparison log-likelihoods (§3.1). The concentration argument says the summands are independent: “\(\tilde V_i\) and \(\tilde V_j\) are independent for each \(i\neq j\) due to the independent sampling procedure” (appendix proof of the pairwise bound). The paper never mentions annotators or clusters. It does not report coverage of that set when comparisons from the same annotator are dependent, and it does not report how undercoverage would move the pessimistic policy.

Liu, Lu, and Sun (arXiv:2512.03208, 2 Dec 2025) give confidence intervals for a reward and for a context-dependent rationality parameter. The likelihood is “\(n\) i.i.d. samples.” They do not cluster annotators.

DARC (Zou et al., arXiv:2603.08145v2) does flag an independence assumption, but it is their own, and it is milder than the summary suggests. Appendix, “Independence assumption (discussion)”: ratings for a fixed prompt and candidate are modeled as i.i.d., “may exhibit mild dependencies due to annotator-specific biases or session effects,” and “the proposed decoding rules remain applicable without strict i.i.d. assumptions.” Remark 3.1 requires independence across raters for a fixed candidate and explicitly does not require independence across candidates. DARC does not cite Zhu, Jordan, and Jiao, and it does not measure undercoverage of a pessimistic reward confidence set.

**(b) Saturation.** The claim that miscalibration from mean-field label sampling saturates as labels per annotator grow, while a multilevel design effect does not, was not found in the Scholar Labs list or in the papers opened here. A follow-up query on mean-field label posteriors and design effects (2026-10-18) returned general mean-field approximations and crowdsourcing variational inference (Liu, Peng, and Ihler, NeurIPS 2012), not this saturation comparison. Not found is never novel. Do not write it.

---

## Overall verdict

No headline contribution. Joint truth-and-reliability inference, proper multiple imputation, and the ignore-clusters versus cluster-aware imputation contrast are established. Correct marginals with the wrong dependence already miscalibrate a label posterior in Balasubramanian et al. (2026), on the judge-dependence axis. Annotator-clustered Bradley–Terry standard errors are not a settled methods literature in the citations that were supposed to show it.

The only sentences that stay standing are remarks:

> Zhu, Jordan, and Jiao’s pessimistic confidence set is proved under independent comparisons. Coverage of that set, and the induced change in the pessimistic policy, when the same annotator labels many pairs, is not in the papers read here.

That remark is optional. It is not a result, and it is not a method.

## Closest work to cite if the paper mentions label dependence

Cite Balasubramanian, Podkopaev, and Kasiviswanathan (arXiv:2601.22336) for the sentence that a posterior can be wrong when the per-annotator marginals are right. State their axis: dependence among judges on one item.

Cite Bailey, Andridge, and Shoben (2020) for the sentence that a matched mean can hide a variance error when imputation ignores clusters. Cite Murray (2018) for why a draw that plugs in a point estimate understates between-imputation variance.

Cite Dawid and Skene (1979) and Chen et al. (2013) if the sentence is only that truth and annotator reliability can be estimated together. Do not cite them for preserved dependence among corrected labels.

Cite Li and Bakker (arXiv:2604.02592) only if the sentence is that a Bradley–Terry logit can be fit with rater-clustered standard errors. Do not cite Salinas et al., RankJudge, or the unresolved Sween id for that sentence.

## What did not survive reading

- Nielsen (2003) as support for the positive proper-imputation claim. The abstract denies that Bayesian imputation is generally proper. Body not opened.
- Rao (1996) as a multiple-imputation dependence result. The abstract is a single-imputation jackknife. Body not opened.
- Sween (2025), SSRN 5991014. Not found.
- Salinas et al. (2026) as annotator-clustered Bradley–Terry variance. The Bradley–Terry intervals are Huber–White; the clustered errors are on another regression.
- RankJudge as annotator clustering. The sandwich clusters by conversation pair.
- EBCC as preserved posterior dependence. The generative model has worker correlation; the approximate posterior is mean-field.
- DARC as an analysis of Zhu’s confidence sets. It discusses its own i.i.d. rating model and says the decoder still applies.
- Sliver (b), the saturation comparison. Not found.

## Limits of the search

The Scholar Labs list was the candidate set. Each candidate was opened at the abstract and the section that would have to carry the claim, except Nielsen (2003) and Rao (1996), whose bodies are closed, and Sween, which did not resolve. Follow-up queries covered the unresolved SSRN id, the Salinas PDF, and the saturation wording. Exa’s semantic search did not retrieve SSRN 5991014 or 6849678 until the abstract id was queried directly; the first of those still did not resolve to a paper. I did not read every paper that cites Dawid and Skene or Rubin.

**Ready:** the prior-art boundary. There is no headline contribution in preserving posterior dependence of corrected labels.  
**Not evidence yet:** undercoverage of a Zhu-style pessimistic set under annotator clustering, and any effect of that undercoverage on the chosen policy. Sliver (b) is not a lead.  
**To claim a finding:** do not. A remark may point at Zhu’s independence assumption and stop. A finding would need a pre-registered coverage check of that confidence set under a clustered annotator model, against the independent-label set, at a stated number of labels per annotator, with the policy difference as the estimand. That experiment is not justified by a gap in this search.
