# Venanzi et al. 2014 — CommunityBCC

**Citation:** Matteo Venanzi, John Guiver, Gabriella Kazai, Pushmeet Kohli, and Milad Shokouhi. “Community-Based Bayesian Aggregation Models for Crowdsourcing.” WWW 2014, pp. 155–164.  
**URL:** https://archives.iw3c2.org/www2014/proceedings/proceedings/p155.pdf ; DOI 10.1145/2566486.2567989  
**Read:** 2026-10-18; abstract and §§1–2.  
**Quality:** trust.

## Decisive result

Workers are grouped into communities that share a confusion matrix. The model learns the community matrices, each worker’s community, and each item’s aggregated label. The proceedings abstract reports about 8% more accuracy at the same label budget. The ACM abstract’s “50% less data” sentence is a different wording of the same paper; the opened PDF says the accuracy figure.

## Quote

Abstract: the model learns “(i) the confusion matrix of each community, (ii) the community membership of each user, and (iii) the aggregated label of each item.”

## Label-dependence claim

Joint inference of reliability structure and true labels: yes. The target is aggregated-label accuracy, not a joint posterior over corrected labels for a downstream variance calculation.
