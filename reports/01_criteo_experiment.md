# Part I — One experiment, done properly: the Criteo incrementality test

> **Question.** Does showing display ads make users visit and convert more, by how much,
> for whom, and how sure can we be?
> **Data.** 13,979,592 users from Criteo's incrementality tests: 85% eligible for ads
> (treatment), 15% withheld (control); outcomes `visit` and `conversion`; 12 anonymised
> pre-treatment features; `exposure` = the ad was actually shown.
> **Plan.** Pre-specified in [`docs/analysis_plan.md`](../docs/analysis_plan.md), including
> what had been seen before it was written. Every number below is in
> [`results_criteo.json`](results_criteo.json); tables are in [`tables/criteo/`](tables/criteo/).

## Summary

| | Visit | Conversion |
|---|---|---|
| Control rate | 3.82% | 0.194% |
| **ITT effect, AIPW (primary)** | **+0.746 pp** [0.721, 0.771] | **+0.102 pp** [0.095, 0.108] |
| ITT relative lift, AIPW | **+18.4%** [17.7, 19.2] | **+50.1%** [45.4, 54.7] |
| Naive difference in means | +1.034 pp (+27.1%) | +0.115 pp (+59.4%) |
| Holm-adjusted p (2 confirmatory hypotheses) | < 1e-300 | 2e-193 |
| **CACE: effect of actually seeing the ad** | **+21.2 pp** (20.3% → 41.5%) | **+2.88 pp** (2.49% → 5.38%) |
| Bayesian P(treatment > control), expected loss of shipping | > 0.9999, 0 | > 0.9999, 0 |

**The headline is not "ads work" (they obviously do here). It is that the textbook
analysis overstates the effect on visits by 39%.** The published file stacks several
tests with different allocation ratios and very different baseline rates. Assignment is
therefore slightly predictable from the features, and the simple treatment-minus-control
difference mixes the ad effect with population differences. A doubly robust estimator
removes that. Nothing in the standard SRM check reveals the problem.

---

## 1. Design: how many users would this test have needed?

![Design](figures/criteo/01_design_power.png)

- **Achieved MDE** (80% power, two-sided alpha = 0.05) with 2.10M control and 11.88M
  treated users: **1.06% relative** for visit (0.040 pp) and **4.8% relative** for
  conversion. The test is well powered for anything of business interest.
- **The 85/15 split costs 96% more users** than 50/50 for the same precision
  (variance is proportional to 1/(s(1−s))). Holding out only 15% makes sense for
  advertisers, who lose revenue on the holdout, but it has a price in power.
- **Rare outcomes.** The normal-approximation sample-size formula is often distrusted
  for a 0.19% conversion rate. Monte Carlo (4,000 simulated experiments per point) gives
  **79–81% power at the formula's n** for both the z-test and Fisher's exact test, so the
  formula holds at these sample sizes ([table](tables/criteo/design_power_montecarlo.md)).

## 2. Validity checks, before any effect is read

![Validity](figures/criteo/02_validity.png)

| Check | Result | Verdict |
|---|---|---|
| SQL data tests (10) | binary flags, **no exposed control user**, conversion ⊂ visit, marts reconcile to 13,979,592 | pass |
| Sample ratio mismatch vs 85% | share = 0.8500001, χ² = 1.8e-6, p = 0.999 | pass |
| Standardised mean differences | max \|SMD\| = 0.049 (f3), all below 0.1 | pass by convention |
| **Classifier two-sample test** | out-of-fold AUC = **0.5096** vs null 0.5 ± 0.0002, **z = 44** | **fail** |
| Order of the published file | 89 of 100 blocks are 100% one arm; visit rate jumps between 0.01% and 8.8% | stacked tests |

The usual checklist (SRM, SMD < 0.1) passes. A flexible classifier still predicts the arm
better than chance. The propensity ranges from 0.84 to 0.89 (1st–99th percentile)
instead of 0.85 everywhere. The middle panel shows why: the file is a stack of separate
incrementality tests, each with its own population (visit rates from 2.5% to 8.8%, and
one block at 0.01%) and its own allocation. Pooling them is Simpson's paradox waiting to
happen. **This is why the plan made a doubly robust estimator primary**, and the next
section shows that it matters.

## 3. Calibrating the tests on the real data (A/A)

![A/A](figures/criteo/03_aa_calibration.png)

20,000 **exact A/A splits of the real control group** per point (hypergeometric draws,
so the 2.1M users are never shuffled). The false-positive rate of each test is measured
directly on this population ([table](tables/criteo/aa_calibration.md)):

- Visit (3.8%): every test sits at 5% from 1,000 users per arm upwards.
- Conversion (0.19%), 1,000 users per arm (≈ 2 expected conversions per arm): the z-test
  rejects 3.8% of the time. **Fisher's exact test rejects only 0.5%**: it is valid but very
  conservative, so it wastes power. The Newcombe and Agresti–Caffo intervals over-cover
  (98–99.5%).
- From ~10 expected events per arm, the plain z-test is calibrated (4.8–5.1%). The
  practical rule this suggests: worry about counts, not rates.

## 4. The intention-to-treat effect

![ITT](figures/criteo/04_itt_estimates.png)

| Estimator | Visit (pp) | 95% CI | Conversion (pp) | 95% CI |
|---|---:|---|---:|---|
| Wald (difference in means) | 1.034 | [1.006, 1.063] | 0.115 | [0.108, 0.122] |
| Newcombe score | 1.034 | [1.006, 1.063] | 0.115 | [0.108, 0.122] |
| Multinomial bootstrap (10k) | 1.034 | [1.006, 1.064] | 0.115 | [0.108, 0.122] |
| Exact permutation (10k) | | p < 1e-4 | | p < 1e-4 |
| IPW (Hajek) | 0.756 | [0.726, 0.786] | 0.100 | [0.093, 0.107] |
| Outcome regression | 0.751 | [0.726, 0.776] | 0.107 | [0.100, 0.113] |
| **AIPW, cross-fitted (primary)** | **0.746** | **[0.721, 0.771]** | **0.102** | **[0.095, 0.108]** |

- **The unadjusted estimators agree perfectly with each other, and they are all wrong in
  the same way.** Different intervals cannot fix a biased point estimate.
- **The three adjusted estimators agree with each other** even though they rely on
  different models (propensity only, outcome only, both). That agreement is the strongest
  evidence that the adjustment is doing what it should.
- **Variance reduction for free.** The AIPW standard error for visit is 13% smaller than
  the naive one (the outcome model absorbs predictable variation, like CUPED). That is
  equivalent to ~31% more users.
- Both confirmatory hypotheses are rejected after Holm correction.

## 5. Non-compliance: the effect of actually seeing an ad

![CACE](figures/criteo/05_cace.png)

Only **3.6%** of treated users were actually served an ad. The ITT effect averages the ad's
effect over the 96% who never saw one. Control users can never be exposed (one-sided
non-compliance, enforced by an SQL test). Under the exclusion restriction (assignment
affects outcomes only through exposure), the **complier average causal effect** is
CACE = ITT_Y / ITT_D (Bloom 1984; Angrist, Imbens & Rubin 1996). It is estimated here as a
ratio of AIPW scores with a delta-method SE:

| | CACE | 95% CI | Compliers' rate without the ad → with it |
|---|---:|---|---|
| Visit | **+21.2 pp** | [20.5, 21.9] | 20.3% → 41.5% (**×2.0**) |
| Conversion | **+2.88 pp** | [2.69, 3.07] | 2.49% → 5.38% (**×2.2**) |

The unadjusted Wald IV estimate (28.7 pp for visit) inherits the bias of the naive ITT.
Note that compliers are not typical users: their baseline visit rate is 20%, against 3.8%
in the population. Ad servers target users who are likely to visit anyway, which is
exactly why a randomised holdout is needed to measure incrementality.

## 6. A ratio metric, and why it is not an effect

Conversions per visit: **5.07%** (control) vs **6.36%** (treatment), a difference of
+1.29 pp [1.13, 1.46] (delta-method SE, which here equals the binomial SE over visitors
because each user has at most one visit flag). This is a **descriptive funnel metric only**.
Conditioning on visiting, a post-treatment outcome, compares different people in each arm:
the ads bring in extra visitors who differ from the ones who would have come anyway. The
causal statements are the ITT and CACE above.

## 7. Heterogeneity, and the garden of forking paths

![Heterogeneity](figures/criteo/06_heterogeneity.png)

**Subgroups.** Each feature was cut into quantile bins (ties kept together, so the 12
features give 27 non-trivial subgroups) and each subgroup effect was estimated from the
AIPW scores. That gives 54 hypotheses across the two outcomes, each tested against the
overall ATE. **53 of 54 differ from the ATE after Holm correction (52 after Bonferroni
or Benjamini–Yekutieli).** With 14 million users, statistical significance is cheap; what matters is
the size of the differences, which is large (visit effects range from 0.04 pp to 8.5 pp).

**CATE.** A cleaner summary: out-of-fold T-learner predictions of each user's effect,
evaluated on held-out AIPW scores (Chernozhukov et al. 2018):

- **BLP slope = 0.71 (se 0.013)**: the predictions carry real signal (0 = none,
  1 = perfectly calibrated), but they are over-confident at the extremes.
- **GATES: the top decile of predicted effect has a +5.5 pp visit effect and accounts for
  73% of all incremental visits.** Deciles 2–8 are essentially zero (≤ 0.2 pp). For
  conversion, the top decile carries 72%.
- Decile 1 is predicted negative (−1.1 pp) but is actually +0.5 pp. The model is
  miscalibrated in that tail, and the honest held-out evaluation exposes it.

**The A/A counter-example.** What happens when someone hunts through these 27 subgroups in
an experiment with *no effect at all*?

![Forking paths](figures/criteo/07_forking_paths.png)

2,000 random 50/50 splits of the control group, using the same split for every subgroup so
that their correlation is preserved:

| Correction | Mean false "discoveries" | P(at least one) |
|---|---:|---:|
| None | 1.39 | **58%** |
| Holm | 0.06 | 3.9% |
| Benjamini–Hochberg | 0.13 | 5.0% |

Without correction, more than half of null experiments produce a "significant segment".

## 8. Bayesian analysis

![Bayes](figures/criteo/08_bayes_prior_sensitivity.png)

Beta-Binomial per arm under three priors (uniform, Jeffreys, sceptical with an effective
sample size of 10k at the pooled rate):

- All three priors give **P(treatment > control) > 0.9999**, a relative lift of
  +27.1% [26.2, 28.0] for visit (+59.4% for conversion), **P(|lift| < 1%) = 0** (the ROPE),
  and an **expected loss of shipping = 0** (below the 1e-4 threshold): decision **ship**.
  These are the *unadjusted* Bayesian numbers, so they inherit the bias of section 4.
  A Bayesian analysis is not protected from confounding either.
- **When does the prior matter?** The figure replays the same observed rates at smaller
  sample sizes. Above ~10^5 users the three priors agree. Around 10^3–10^4 users, the
  sceptical prior visibly holds back the conclusion, which is its purpose.
- **Normal posterior on the AIPW estimate** with a deliberately sceptical N(0, (2% of
  baseline)^2) prior: visit is shrunk by only 2.4%, but **conversion is shrunk by 42%**.
  The prior says "effects are about ±2%" while the data say +50% with a 2.4% SE. This is a
  **prior-data conflict**, and the right response is to report it and revise the prior,
  not to trust a posterior that half-ignores 14 million users. The ASOS programme in
  [Part II](02_experimentation_program.md) shows how to *learn* a prior from past
  experiments instead of asserting one.

## Limitations

- The data were **sub-sampled non-uniformly** by Criteo for privacy, so the absolute
  incrementality is not that of any real campaign (dataset card). The estimates are
  internally valid for this file, not for Criteo's business.
- AIPW assumes that the stacked tests are random *conditional on the 12 features*. If a
  test's identity is not captured by the features, some confounding remains. The agreement
  of IPW, outcome regression and AIPW is reassuring but not proof.
- The CACE needs the exclusion restriction: being assigned to treatment but not served an
  ad must have no effect. That is plausible for display ads, but cannot be tested.
- The features are anonymised, so subgroups have no business meaning. They show the
  method and the multiplicity problem, not a targeting strategy.
- Licence: CC BY-NC-SA 4.0, so non-commercial use only.
