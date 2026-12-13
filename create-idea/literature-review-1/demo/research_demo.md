# Label noise and naive Bayes vs logistic regression

## Summary

This review covers prior work on the hypothesis that symmetric label noise acts as a discount on effective training-set size, so that the noise rate at which logistic regression overtakes multinomial naive Bayes on sentiment text moves with training-set size. The closest prior work is Ng and Jordan (2001) [1], which compares naive Bayes (generative) with logistic regression (discriminative) and reports two regimes: naive Bayes approaches its asymptotic error faster, and logistic regression reaches a lower asymptotic error. That sample-size crossover is the baseline the hypothesis extends, so the noise-dependent crossover is the new part. Two papers cover noise in each model separately. An improved naive Bayes with mislabeled data [2] models class-conditional noise with an EM algorithm and tests on 20 Newsgroups and a customer-chat dataset, but does not compare against logistic regression and does not use sentiment data. A result on logistic regression says it can be robust to label noise when the noise is positively correlated with classification difficulty [3]; this is a different noise model from uniform random flips, and it does not cover naive Bayes. For symmetric noise, Long and Servedio's result that convex losses can fail under symmetric noise, and the unhinged-loss response [4], suggest that strong L2 regularization makes standard linear learners more robust. That bears on the design choice to tune regularization per noise level. Two further sources are relevant but were checked only from search snippets: the Frénay and Verleysen survey of label-noise classification [5], and Wang and Manning's NB and SVM baselines for sentiment, which report that NB beats SVMs on short snippets [6]. Natarajan et al. (2013) on noise-corrected losses [7] is also from snippets only. Novelty assessment: the sample-size crossover between NB and LR is established [1], and noise-robustness results exist for each model separately [2][3][4]. The searches found no study that varies label noise and training-set size jointly for these two models on sentiment text, and no study that tests the collapse of learning curves on effective sample size n(1-2e)^2. That collapse prediction is the part of the hypothesis most open to challenge, so the claim should be stated as a prediction to test rather than as an established mechanism. The searches were limited to standard-mode web search and HTML or abstract fetches. Full PDFs of [1], [3], and [6] could not be read, so statements about their internal theorems, datasets, and experiments are not verified here.

## Research Findings

**Closest prior work on the sample-size axis.** Ng and Jordan compare naive Bayes (generative) and logistic regression (discriminative). Naive Bayes approaches its asymptotic error faster; logistic regression reaches a lower asymptotic error, and performance can fall into two regimes as training size grows [1]. The hypothesis takes this crossover as its starting point, so it is not new in itself.

**Noise in naive Bayes.** An improved naive Bayes for mislabeled text data models a general class-conditional mislabeling matrix with EM and assumes diagonal dominance and feature-independent noise. Its experiments use synthetic data, 20 Newsgroups with 20% injected noise, and a customer-chat dataset. It does not compare against logistic regression and does not use sentiment data [2].

**Noise in logistic regression.** Logistic regression can be robust to label noise when noise and classification difficulty are positively correlated [3]. That noise model differs from the uniform random flips in the hypothesis, and the result says nothing about naive Bayes.

**Symmetric noise and regularization.** Under symmetric label noise, minimizing a convex potential over a linear class can perform no better than chance. The unhinged loss is proposed as a convex, classification-calibrated loss that is provably robust to symmetric noise, and strong L2 regularization is reported to make standard learners more robust [4]. This is relevant to the protocol choice of tuning regularization separately at each noise level.

**Snippet-only sources.** The Frénay and Verleysen survey covers noise-robust, noise-cleansing and noise-tolerant methods for conventional classifiers [5]. Wang and Manning report that NB beats SVMs on short snippets and that bigrams help [6]. Natarajan et al. propose unbiased, noise-corrected losses for class-conditional noise [7]. None of these was read in full.

**How the hypothesis differs.** The hypothesis predicts that symmetric label noise at rate e acts like a sample-size discount of about (1-2e)^2, so the crossover between the two models shifts with training size and the learning curves collapse when plotted against n(1-2e)^2. The sources above cover the crossover without noise [1], and noise for each model separately [2][3][4]. They do not show a joint noise-by-size crossover for these two models on sentiment text, and do not test the collapse. The risk is that the collapse may fail for reasons the sources would predict, such as LR's regularization absorbing the noise. That is a reason to report both outcomes.

## Sources

[1] [On Discriminative vs. Generative Classifiers: A comparison of logistic regression and Naive Bayes](https://papers.nips.cc/paper/2001/hash/7b7a53e239400a13bd6be6c91c4f6c4e-Abstract.html) (2001) — NeurIPS 2001 abstract comparing logistic regression and naive Bayes. Reports that discriminative learning has lower asymptotic error while the generative classifier approaches its higher asymptotic error faster, and that performance can fall into two regimes as training size grows. Fetched abstract only; the full PDF was not readable.

[2] [Improved Naive Bayes with Mislabeled Data](https://ar5iv.labs.arxiv.org/html/2304.06292) (2023) — Models label noise in naive Bayes text classification with a mislabeling probability matrix fitted by EM. Assumes diagonal dominance and feature-independent noise. Experiments on synthetic data, 20 Newsgroups with 20% injected noise, and a customer-chat dataset. Does not compare with logistic regression and does not use sentiment data. Read from the HTML version.

[3] [Harmless label noise and informative soft-labels in supervised classification](https://arxiv.org/abs/2104.02872) — Abstract states that logistic regression can be robust to label noise when label noise and classification difficulty are positively correlated. Does not cover naive Bayes or text data. Read from the arXiv abstract page.

[4] [Learning with Symmetric Label Noise: The Importance of Being Unhinged](https://arxiv.org/abs/1505.07634) (2015) — Abstract: under symmetric label noise, minimizing any convex potential over a linear class can perform no better than random guessing. Proposes the unhinged loss, a convex classification-calibrated loss proved robust to symmetric noise, and reports that strong L2 regularization makes most standard learners robust. Logistic regression is not named in the abstract. Read from the arXiv abstract page.

[5] [Classification in the Presence of Label Noise: a Survey](https://research.dial.uclouvain.be/handle/2078.5/254107) (2014) — Survey of label-noise definitions, noise types, consequences, and three method families: noise-robust, noise-cleansing and noise-tolerant. Seen from search snippet and repository record only; full text not read.

[6] [Baselines and Bigrams: Simple, Good Sentiment and Topic Classification](https://aclanthology.org/P12-2018/) (2012) — ACL 2012 short paper. Reports NBSVM and multinomial NB baselines with bigram features on sentiment datasets, and that NB beats SVMs on short snippets while SVMs do better on longer documents. Seen from search snippets; the PDF fetch returned unreadable binary, so this is not verified in full text.

[7] [Learning with Noisy Labels](https://nips.cc/virtual/2013/poster/3867) (2013) — NIPS 2013 paper proposing an unbiased estimator of any loss under class-conditional label noise, with bounds for empirical risk minimization and a weighted surrogate loss. Seen from search snippets only; not read in full.

## Verification

Numbered citations resolve to unique listed sources. Passage checks test text occurrence, not claim truth or entailment. Author/year metadata and locators are not independently verified. Details: `research_verification.json`.

No optional exact passages supplied; no passage checks performed.

## Follow-up Questions

- Does the noise-discounted sample size collapse hold for logistic regression and multinomial naive Bayes on sentiment text when the noise is symmetric, and does it fail under asymmetric noise?
- Does tuning logistic regression's regularization per noise level remove the advantage that strong L2 regularization gives it under noise?
- Do the full texts of Ng and Jordan (2001) and Wang and Manning (2012) report the crossover sample sizes and the noise settings that a study of this kind would need?

---
*Generated by AI Inventor Pipeline*
