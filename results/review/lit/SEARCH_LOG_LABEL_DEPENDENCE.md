# Literature search log — posterior dependence of corrected labels

**Date:** 2026-10-18  
**Input search:** Google Scholar Labs, run by Josh with Claude, on whether preserving posterior dependence between corrected preference labels is novel.  
**This log:** the reading check. Every candidate was opened, or the failure to open it is recorded. Read date: 2026-10-18.

Verdict: [../NOVELTY_VERDICT_LABEL_DEPENDENCE.md](../NOVELTY_VERDICT_LABEL_DEPENDENCE.md).

## Candidates opened

| Item | Source opened | Note |
|------|----------------|------|
| Dawid & Skene 1979 | JSTOR scan via https://crowdsourcing-class.org/readings/downloads/ml/EM.pdf ; DOI 10.2307/2346806 | [dawid1979.md](dawid1979.md) |
| Li, Rubinstein & Cohn 2019, EBCC | http://proceedings.mlr.press/v97/li19i/li19i.pdf | [li2019_ebcc.md](li2019_ebcc.md) |
| Venanzi et al. 2014, CommunityBCC | https://archives.iw3c2.org/www2014/proceedings/proceedings/p155.pdf | [venanzi2014_communitybcc.md](venanzi2014_communitybcc.md) |
| Chen et al. 2013, Crowd-BT | http://www.cs.cmu.edu/~pbennett/papers/wsdm2013-preference-chen-et-al.pdf | [chen2013_crowdbt.md](chen2013_crowdbt.md) |
| Nielsen 2003 | Abstract only. DOI 10.1111/j.1751-5823.2003.tb00214.x ; Project Euclid euclid.isr/1066768710. Body closed. | [nielsen2003.md](nielsen2003.md) |
| Murray 2018 | https://arxiv.org/pdf/1801.04058 | [murray2018.md](murray2018.md) |
| Rao 1996 | Abstract only. DOI 10.1080/01621459.1996.10476910. Body closed. | [rao1996.md](rao1996.md) |
| Andridge 2011 | PMC full text https://pmc.ncbi.nlm.nih.gov/articles/PMC3124925/ | [andridge2011.md](andridge2011.md) |
| Bailey, Andridge & Shoben 2020 | BMC full text https://bmcmedresmethodol.biomedcentral.com/articles/10.1186/s12874-020-00948-6 | [bailey2020.md](bailey2020.md) |
| Lüdtke, Robitzsch & Grund 2017 | https://simongrund1.github.io/publications/pdf/Luedtke_etal_2017_PM.pdf | [ludtke2017.md](ludtke2017.md) |
| Drechsler 2015 | Full HTML of JEBS 40(1):69–95; DOI 10.3102/1076998614563393 | [drechsler2015.md](drechsler2015.md) |
| Balasubramanian et al. 2026 | https://arxiv.org/pdf/2601.22336 | [balasubramanian2026.md](balasubramanian2026.md) |
| Li & Bakker 2026 | https://arxiv.org/pdf/2604.02592 | [li2026_community_notes.md](li2026_community_notes.md) |
| Salinas et al. 2026 | Stanford PDF https://law.stanford.edu/wp-content/uploads/2026/06/salinas_et_al.pdf ; SSRN 6849678 | [salinas2026.md](salinas2026.md) |
| RankJudge 2026 | https://arxiv.org/pdf/2605.21748 | [rankjudge2026.md](rankjudge2026.md) |
| Zhu, Jordan & Jiao 2023 | https://arxiv.org/pdf/2301.11270 (existing note updated) | [zhu2023.md](zhu2023.md) |
| DARC 2026 | https://arxiv.org/pdf/2603.08145 | [darc2026.md](darc2026.md) |
| Liu, Lu & Sun 2025 | https://arxiv.org/pdf/2512.03208 | [liu2025_reward_uq.md](liu2025_reward_uq.md) |

## Not opened

- **Sween 2025, SSRN 5991014.** `curl` to the abstract page returned Cloudflare HTTP 403 (2026-10-18). Web search for `"5991014" Sween SSRN` and for `Sween 2025 SSRN cluster-robust Bradley-Terry` did not return a matching paper. The same number is an OSTI technical report (10.2172/5991014), a zbMATH id, and an IEEE document id. Note: [sween2025_unresolved.md](sween2025_unresolved.md).

## Follow-up queries (2026-10-18)

1. **Tool:** WebSearch. **Query:** `Nielsen "Proper and Improper Multiple Imputation" filetype:pdf`. **Result:** abstract and Project Euclid landing page only. No open PDF.
2. **Tool:** WebSearch. **Query:** `Rao "On Variance Estimation With Imputed Survey Data" JASA 1996 filetype:pdf`. **Result:** abstract only. A 1993 ASA proceedings paper by Rao describes the same jackknife; it was not substituted for the 1996 body.
3. **Tool:** Semantic Scholar API. **DOIs** 10.1111/j.1751-5823.2003.tb00214.x and 10.1080/01621459.1996.10476910. **Result:** `openAccessPdf.status = CLOSED` for both.
4. **Tool:** WebSearch, then Exa. **Query:** SSRN abstract ids 5991014 and 6849678. **Result:** 6849678 is Salinas et al., law-professor tutoring, not a variance-methods paper. 5991014 did not resolve. Exa’s semantic queries initially returned Wu et al. (2015) clustering and Cameron, Gelbach & Miller multi-way clustering; those were not treated as the SSRN papers.
5. **Tool:** WebSearch. **Query:** `mean-field variational label posterior dependence design effect annotator multiple imputation saturates`. **Result:** mean-field lecture notes; Wu and Blei (JMLR 2026, https://www.jmlr.org/papers/volume27/24-1057/24-1057.pdf), abstract and introduction read, no design-effect or saturation claim; Liu, Peng, and Ihler (NeurIPS 2012, variational inference for crowdsourcing), abstract and §3.2 read, mean-field factorizes the joint over labels and worker reliabilities, no saturation comparison; Lowmanstone, Wan, Owan, Kim, and Kang (arXiv:2305.15070), abstract and §1 read, annotation imputation does not improve their predictions, no design-effect comparison. None states that mean-field label-sampling miscalibration saturates with labels per annotator while a multilevel design effect does not.
