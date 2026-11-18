# Pre-specified analysis plan

**Status:** fixed on 2026-10-29, before any treatment-effect estimate in this repository
was computed with the estimators below. Every constant here is also in
[`src/abx/config.py`](../src/abx/config.py), so the code cannot drift from the plan
without a visible diff.

> **What had been seen before this plan was written (full disclosure).** Writing a plan
> after touching the data is only credible if one says exactly what was touched. While
> checking that the downloads worked and profiling the schemas, I saw:
> (i) arm sizes and the treatment x exposure cross-tab of Criteo, including the raw
> visit and conversion rate of each cell, and therefore the naive difference in visit rate
> (+1.03 pp) and conversion rate (+0.12 pp);
> (ii) that the out-of-fold AUC of a classifier predicting the arm from the features was
> 0.510 on a 1M-row sample, and that the file is sorted by arm;
> (iii) for ASOS, row counts, missing variances, non-monotone counts and the treatment
> share of each final snapshot. No adjusted estimate, no subgroup effect, no Bayesian
> posterior and no sequential statistic had been computed.
> Because of (ii), the primary estimator of Part I is the doubly robust AIPW estimator
> rather than the difference in means. That is a design decision informed by a balance
> check, which is legitimate, and it was taken before seeing what AIPW returns.

---

## Part I — Criteo incrementality test (13.98M users)

### Design facts
- **Unit of randomisation and analysis:** user. **Arms:** treatment (eligible to be shown
  ads) vs control (withheld from advertising). **Documented allocation:** 85 / 15.
- **Non-compliance:** one-sided. Treated users are only *exposed* if the ad was actually
  served (`exposure`); control users can never be exposed (checked by an SQL test).
- **Licence:** CC BY-NC-SA 4.0 (non-commercial use only).

### Estimands
| Role | Estimand | Scale |
|---|---|---|
| **Primary** | ITT average treatment effect on **visit** | absolute (pp) and relative (%) |
| **Secondary** | ITT average treatment effect on **conversion** | absolute and relative |
| Exploratory | CACE: effect of *being exposed* among compliers, for visit and conversion | absolute |
| Exploratory | Conversion per visit (ratio metric) | descriptive only; see note |
| Exploratory | Heterogeneity across 30 feature-quantile subgroups and along the predicted CATE | absolute |

*Note on conversion per visit.* Conditioning on a post-treatment variable (having
visited) breaks randomisation: the visitors in each arm are different people. The ratio
is reported with a delta-method SE as a *descriptive* funnel metric, never as a causal
effect.

### Hypotheses and error control
- H1: ITT(visit) = 0; H2: ITT(conversion) = 0. Two-sided, **alpha = 0.05 family-wise**,
  controlled with **Holm** across {H1, H2}.
- Subgroups (30 hypotheses): reported raw, then with **Bonferroni, Holm, Benjamini-Hochberg
  (q = 0.05) and Benjamini-Yekutieli**. Only BH-surviving subgroups are called
  "discoveries", and they remain exploratory.
- Heterogeneity in general: BLP test on cross-fitted CATE predictions (one-sided, alpha = 0.05).

### Validity checks (run before any effect is read)
1. **Sample ratio mismatch:** chi-square test of arm sizes against 0.85; alarm at
   **p < 0.0005** (a data-quality alarm, so stricter than alpha).
2. **Covariate balance:** standardised mean difference per feature (|SMD| > 0.1 is
   material) and a **classifier two-sample test** (out-of-fold AUC against its exact null).
3. **SQL data tests:** binary flags, one-sided non-compliance, the funnel is nested,
   and every mart reconciles to 13,979,592 users.
4. **A/A calibration:** 20,000 exact A/A splits of the *real control group* at five sample
   sizes, to measure the false-positive rate and CI coverage of each test, especially for
   the rare conversion outcome.

### Estimators
- **Primary:** cross-fitted **AIPW** (3 folds; gradient-boosted propensity and outcome
  models trained on 2M-row samples of the other folds; propensity clipped to [0.01, 0.99]).
  SE from the influence function. Relative lift by the delta method on the AIPW scores.
- **Reported alongside, for transparency:** difference in means (Wald, Newcombe score
  interval, Agresti-Caffo), Hajek IPW, outcome regression, exact permutation test
  (hypergeometric) and a 10,000-replicate multinomial bootstrap.
- **Decision rule if estimators disagree:** AIPW is primary. If AIPW and the difference in
  means disagree in sign or significance, the report says so and explains why.
- **CACE:** Wald / Bloom estimator ITT_Y / ITT_D on the AIPW scores (exclusion
  restriction: being *assigned* to treatment affects outcomes only through exposure).

### Sample size (design stage, computed as if planning the test)
- Baseline visit rate p0 = control visit rate; MDE grid 0.5%–20% relative; alpha = 0.05,
  power = 0.80; allocation 85/15 vs 50/50.
- For conversion (p ~ 0.2%), the normal approximation is checked by Monte Carlo power.

### Bayesian analysis
- Beta-Binomial per arm with three priors: uniform Beta(1,1), Jeffreys Beta(1/2,1/2), and a
  **sceptical** prior centred on the pooled rate with effective sample size 10,000 per arm.
- Report P(treatment > control), the 95% credible interval and HDI of the relative lift,
  P(|lift| < 1%) (ROPE), and **expected loss**. Decision rule: ship if the expected loss of
  shipping is below 1e-4 (absolute rate units).
- Normal-normal posterior on the AIPW estimate with a sceptical N(0, (2% relative)^2) prior.
- Prior sensitivity: posterior P(T > C) as a function of sample size under each prior.

---

## Part II — ASOS programme of experiments (78 experiments, 99 treatments, 4 metrics)

### Data rules (applied in SQL, see `sql/marts/05_asos_snapshots.sql`)
- Snapshots are cumulative. Excluded: empty snapshots, missing variances, any snapshot
  where a cumulative count fell (telemetry loss), arms with < 1,000 users.
- The fixed-horizon result is the last valid snapshot.
- **SRM:** the planned split is not published. Treatments whose final share is within
  [0.45, 0.55] are assumed 50/50 and tested at p < 0.0005; others are reported as
  "unequal or unknown allocation". Treatments with an SRM alarm are reported and
  excluded from all inference.

### Analyses
1. **Programme-level multiplicity:** Welch z per treatment x metric; p-value histogram,
   Storey pi0, BH at q = 0.05 vs unadjusted counts.
2. **Peeking:** share of treatment x metric pairs that cross |z| > 1.96 at *any* snapshot vs
   at the end; Monte Carlo false-positive rate of naive peeking for 1–200 looks.
3. **Group-sequential (O'Brien-Fleming spending)** at the observed information fractions:
   decisions and information saved vs fixed horizon.
4. **mSPRT** with mixing variance tau^2 set by the empirical-Bayes between-experiment
   variance of metric 1 (relative-lift scale): always-valid p-values and confidence
   sequences.
5. **Empirical / hierarchical Bayes** of relative lifts per metric: tau, shrinkage, and the
   **winner's curse** (how much significant "winners" overstate their effect).
6. **Type M / type S errors** (Gelman & Carlin 2014) as a function of power, using the
   estimated distribution of true effects.
7. **Effect drift:** estimate at 50% information vs final, with the correct variance for
   nested cumulative estimates (Var(half) - Var(full)); BH across experiments.

### Things this plan deliberately does **not** do
- No outlier trimming or winsorising after seeing results.
- No choice of metric, window or subgroup based on which one is significant.
- No claims about ASOS's business: the datasheet forbids it, and metrics are anonymised.
