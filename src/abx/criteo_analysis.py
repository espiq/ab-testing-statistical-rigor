"""Part I: the Criteo incrementality test, analysed end to end.

Order follows the analysis plan: design (power), validity checks, A/A calibration, the
pre-registered ITT estimates, non-compliance (CACE), the funnel ratio metric,
heterogeneity with multiple-comparison control, and the Bayesian analysis.
Every number quoted in ``reports/01_criteo_experiment.md`` is written to
``reports/results_criteo.json`` here.
"""

from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse, stats

from . import bayes, causal, inference, multiple, power, viz
from .config import (
    AA_REPS,
    ALPHA,
    BOOTSTRAP_REPS,
    CRITEO_DESIGN_RATIO,
    CROSSFIT_FOLDS,
    CROSSFIT_TRAIN_ROWS,
    FEATURES,
    LOSS_THRESHOLD,
    POWER,
    PROPENSITY_CLIP,
    REPORTS,
    ROPE_RELATIVE,
    SEED,
    SMD_THRESHOLD,
    SRM_ALPHA,
    TABLES,
    WAREHOUSE,
)
from .reporting import save_results, save_table
from .warehouse import connect, read_mart

log = logging.getLogger(__name__)
NUISANCE_CACHE = WAREHOUSE.parent / "criteo_nuisances.npz"
OUTCOMES = ("visit", "conversion")
LABEL = {"visit": "Visit", "conversion": "Conversion", "exposure": "Exposure"}
FIG = REPORTS / "figures" / "criteo"
TAB = TABLES / "criteo"


# ============================================================== data
def load_users() -> dict[str, np.ndarray]:
    """Row-level arrays from the warehouse (features as float32 to halve memory)."""
    con = connect(WAREHOUSE)
    cols = ", ".join(FEATURES)
    d = con.execute(
        f"SELECT {cols}, treatment, exposure, visit, conversion FROM staging.criteo "
        "ORDER BY user_id"
    ).fetchnumpy()
    con.close()
    x = np.column_stack([np.asarray(d[f], dtype=np.float32) for f in FEATURES])
    # subgroup bins from the float64 values, exactly as in SQL (float32 would move ties)
    out = {"x": x, "bins": {f: quantile_bins(np.asarray(d[f], dtype=np.float64)) for f in FEATURES}}
    for k in ("treatment", "exposure", "visit", "conversion"):
        out[k] = np.asarray(d[k], dtype=np.float64)
    return out


def arm_counts(cells: pd.DataFrame) -> dict:
    """Successes and sizes per arm, from the 16-cell table."""
    g = cells.groupby("treatment")
    out = {}
    for t, part in g:
        n = part.n.sum()
        out[int(t)] = {
            "n": int(n),
            "visit": int((part.n * part.visit).sum()),
            "conversion": int((part.n * part.conversion).sum()),
            "exposure": int((part.n * part.exposure).sum()),
        }
    return out


def quantile_bins(x: np.ndarray, q=(0.2, 0.4, 0.6, 0.8)) -> np.ndarray:
    """Same rule as ``sql/marts/03_criteo_feature_bins.sql``: exact quantiles, ties together."""
    cuts = np.unique(np.quantile(x, q, method="inverted_cdf"))
    raw = 1 + np.searchsorted(cuts, x, side="left")  # number of cuts strictly below x
    _, dense = np.unique(raw, return_inverse=True)
    return dense + 1


# ============================================================== 1. design
def design(arms: dict, R: dict) -> None:
    n_c, n_t = arms[0]["n"], arms[1]["n"]
    share = n_t / (n_t + n_c)
    rows = []
    rel_grid = np.array([0.005, 0.01, 0.02, 0.05, 0.10, 0.20])
    for outcome in OUTCOMES:
        p0 = arms[0][outcome] / n_c
        for rel in rel_grid:
            for alloc in (0.5, CRITEO_DESIGN_RATIO):
                r = alloc / (1 - alloc)
                nc, nt = power.n_two_proportions(p0, p0 * rel, ALPHA, POWER, ratio=r)
                rows.append(
                    {
                        "outcome": outcome,
                        "baseline": p0,
                        "relative_mde": rel,
                        "treatment_share": alloc,
                        "n_control": nc,
                        "n_treatment": nt,
                        "n_total": nc + nt,
                    }
                )
    tab = pd.DataFrame(rows)
    save_table(tab, "design_sample_size", TAB, floatfmt=".4f")

    mde = {}
    for outcome in OUTCOMES:
        p0 = arms[0][outcome] / n_c
        d = power.mde_two_proportions(p0, n_c, n_t, ALPHA, POWER)
        mde[outcome] = {"baseline": p0, "mde_abs": d, "mde_rel": d / p0}
    R["design"] = {
        "n_control": n_c,
        "n_treatment": n_t,
        "treatment_share": share,
        "allocation_inflation_vs_50_50": power.allocation_inflation(share),
        "achieved_mde": mde,
    }

    # Monte Carlo check of the normal approximation for the rare outcome
    rng = np.random.default_rng(SEED)
    p0 = arms[0]["conversion"] / n_c
    mc = []
    for rel in (0.05, 0.10, 0.20, 0.40):
        nc, nt = power.n_two_proportions(p0, p0 * rel, ALPHA, POWER, ratio=share / (1 - share))
        for name, test in (
            ("pooled z", lambda a, b, c, d: inference.ztest_pooled(a, b, c, d)[1]),
            ("Fisher exact", inference.fisher_doubled_p),
        ):
            pw = power.simulate_power(p0, p0 * (1 + rel), nc, nt, test, 4000, ALPHA, rng)
            mc.append({"relative_mde": rel, "n_total": nc + nt, "test": name, "power": pw})
    mc = pd.DataFrame(mc)
    save_table(mc, "design_power_montecarlo", TAB)
    R["design"]["montecarlo_power"] = mc.to_dict("records")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    for i, outcome in enumerate(OUTCOMES):
        for alloc, ls in ((0.5, "--"), (CRITEO_DESIGN_RATIO, "-")):
            sub = tab[(tab.outcome == outcome) & (tab.treatment_share == alloc)]
            ax.plot(
                sub.relative_mde * 100,
                sub.n_total,
                ls,
                color=viz.CATEGORICAL[i],
                marker="o",
                ms=3,
                label=f"{LABEL[outcome]}, {alloc:.0%} treated",
            )
    ax.axhline(n_c + n_t, color=viz.MUTED, lw=1)
    ax.text(
        0.55,
        (n_c + n_t) * 1.25,
        f"this test: {(n_c + n_t) / 1e6:.1f}M users",
        color=viz.TEXT_2,
        fontsize=8,
    )
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="Relative MDE (%)",
        ylabel="Users needed (total)",
        title="Users needed for 80% power",
    )
    ax.legend(fontsize=8)
    ax = axes[1]
    for j, test in enumerate(mc.test.unique()):
        sub = mc[mc.test == test]
        ax.plot(
            sub.relative_mde * 100,
            sub.power,
            marker="o",
            color=viz.CATEGORICAL[j],
            label=f"simulated, {test}",
        )
    ax.axhline(POWER, color=viz.MUTED, ls="--", lw=1)
    ax.set(
        ylim=(0.6, 0.9),
        xlabel="Relative MDE the test was sized for (%)",
        ylabel="Simulated power",
        title="Conversion: does the formula deliver 80%?",
    )
    ax.legend(fontsize=8)
    viz.caption(
        fig,
        "Left: normal-approximation sample size (Fleiss), two-sided alpha = 0.05. "
        "Right: 4,000 simulated experiments per point at the formula's sample size, "
        "baseline conversion = control rate.",
    )
    viz.save(fig, "01_design_power", FIG)


# ============================================================== 2. validity
def validity(u: dict, arms: dict, nuis: dict, R: dict) -> None:
    n_c, n_t = arms[0]["n"], arms[1]["n"]
    chi2, p = inference.srm_test(n_t, n_c, CRITEO_DESIGN_RATIO)
    t = u["treatment"] == 1
    rows = []
    for j, f in enumerate(FEATURES):
        xt, xc = u["x"][t, j].astype(np.float64), u["x"][~t, j].astype(np.float64)
        rows.append(
            {
                "feature": f,
                "mean_t": xt.mean(),
                "mean_c": xc.mean(),
                "smd": inference.smd(xt.mean(), xt.var(), xc.mean(), xc.var()),
            }
        )
    bal = pd.DataFrame(rows)
    save_table(bal, "balance_smd", TAB, floatfmt=".4f")
    c2 = causal.c2st(nuis["e"], u["treatment"])
    blocks = read_mart("criteo_file_blocks")
    R["validity"] = {
        "srm_chi2": chi2,
        "srm_p": p,
        "srm_alarm": bool(p < SRM_ALPHA),
        "observed_share": n_t / (n_t + n_c),
        "max_abs_smd": float(bal.smd.abs().max()),
        "n_features_smd_over_threshold": int((bal.smd.abs() > SMD_THRESHOLD).sum()),
        "c2st": c2,
        "propensity_quantiles": dict(
            zip(["p01", "p50", "p99"], np.quantile(nuis["e"], [0.01, 0.5, 0.99]).tolist())
        ),
        "file_blocks_pure": int(
            ((blocks.treatment_share == 0) | (blocks.treatment_share == 1)).sum()
        ),
        "file_block_visit_rate_range": [
            float(blocks.visit_rate.min()),
            float(blocks.visit_rate.max()),
        ],
    }

    fig, axes = plt.subplots(
        1, 3, figsize=(15, 4.2), gridspec_kw={"width_ratios": [1, 1.3, 1], "wspace": 0.45}
    )
    ax = axes[0]
    order = bal.reindex(bal.smd.abs().sort_values().index)
    ax.barh(order.feature, order.smd, color=viz.TREAT)
    for v in (-SMD_THRESHOLD, SMD_THRESHOLD):
        ax.axvline(v, color=viz.SIGNIF, ls="--", lw=1)
    ax.set(
        xlabel="Standardised mean difference",
        title="Balance: every |SMD| < 0.1",
        xlim=(-0.12, 0.12),
    )
    ax = axes[1]
    ax.plot(blocks.block, blocks.visit_rate * 100, color=viz.CATEGORICAL[1], lw=1.5)
    ax.set(
        xlabel="Position in the published file (percentile block)",
        ylabel="Visit rate (%)",
        title="The file stacks several tests",
    )
    ax2 = ax.twinx()
    ax2.step(blocks.block, blocks.treatment_share, color=viz.TREAT, lw=1, where="mid", alpha=0.6)
    ax2.set_ylabel("Treatment share", color=viz.TREAT)
    ax2.grid(False)
    ax = axes[2]
    bins_ = np.linspace(np.quantile(nuis["e"], 0.001), np.quantile(nuis["e"], 0.999), 80)
    ax.hist(nuis["e"][~t], bins=bins_, density=True, alpha=0.6, color=viz.CONTROL, label="control")
    ax.hist(nuis["e"][t], bins=bins_, density=True, alpha=0.6, color=viz.TREAT, label="treatment")
    ax.axvline(CRITEO_DESIGN_RATIO, color=viz.TEXT_2, ls="--", lw=1)
    ax.set(
        xlabel="Out-of-fold propensity e(x)",
        ylabel="Density",
        title=f"Features predict the arm (AUC {c2['auc']:.3f})",
    )
    ax.legend(fontsize=8)
    viz.caption(
        fig,
        f"SRM: chi2 = {chi2:.2f}, p = {p:.2f} against the documented 85% share. "
        f"C2ST: AUC {c2['auc']:.4f} vs null 0.5 +- {c2['se_null']:.4f} (z = {c2['z']:.0f}). "
        "Small imbalances, but detectable: hence a doubly robust primary estimator.",
    )
    viz.save(fig, "02_validity", FIG)


# ============================================================== 3. A/A calibration
def aa_calibration(arms: dict, R: dict) -> None:
    """Exact A/A tests on the real control group, by drawing hypergeometric splits."""
    rng = np.random.default_rng(SEED + 1)
    N = arms[0]["n"]
    sizes = [1_000, 5_000, 20_000, 100_000, 500_000]
    rows = []
    for outcome in OUTCOMES:
        K = arms[0][outcome]
        for m in sizes:
            k = rng.hypergeometric(K, N - K, 2 * m, AA_REPS)  # successes in the 2m sampled users
            x1 = rng.hypergeometric(k, 2 * m - k, m)  # of which in pseudo-arm A
            x2 = k - x1
            _, p_pool = inference.ztest_pooled(x1, m, x2, m)
            _, _, wl, wh, p_wald = inference.wald_diff(x1, m, x2, m)
            p_fisher = inference.fisher_doubled_p(x1, m, x2, m)
            nl, nh = inference.newcombe_diff_ci(x1, m, x2, m)
            al, ah = inference.agresti_caffo_ci(x1, m, x2, m)
            # the A/A population difference is 0, so coverage = share of CIs containing 0
            for method, rej, cover in (
                ("Pooled z", p_pool < ALPHA, None),
                ("Wald", p_wald < ALPHA, (wl <= 0) & (wh >= 0)),
                ("Fisher exact", p_fisher < ALPHA, None),
                ("Newcombe", None, (nl <= 0) & (nh >= 0)),
                ("Agresti-Caffo", None, (al <= 0) & (ah >= 0)),
            ):
                rows.append(
                    {
                        "outcome": outcome,
                        "n_per_arm": m,
                        "expected_events_per_arm": m * K / N,
                        "method": method,
                        "false_positive_rate": float(np.mean(rej)) if rej is not None else np.nan,
                        "ci_coverage": float(np.mean(cover)) if cover is not None else np.nan,
                    }
                )
    tab = pd.DataFrame(rows)
    save_table(tab, "aa_calibration", TAB, floatfmt=".4f")
    R["aa"] = {"reps": AA_REPS, "table": tab.to_dict("records")}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    for ax, outcome in zip(axes, OUTCOMES):
        sub = tab[(tab.outcome == outcome)]
        for i, method in enumerate(["Pooled z", "Wald", "Fisher exact"]):
            s = sub[sub.method == method]
            ax.plot(
                s.n_per_arm,
                s.false_positive_rate * 100,
                marker="o",
                color=viz.CATEGORICAL[i],
                label=method,
            )
        se = np.sqrt(ALPHA * (1 - ALPHA) / AA_REPS) * 100
        ax.axhspan(5 - 1.96 * se, 5 + 1.96 * se, color=viz.NEUTRAL, alpha=0.6, lw=0)
        ax.axhline(5, color=viz.TEXT_2, lw=1, ls="--")
        ev = sub.drop_duplicates("n_per_arm").expected_events_per_arm.iloc[0]
        ax.set(
            xscale="log",
            xlabel="Users per arm",
            ylabel="False-positive rate (%)",
            title=f"A/A on {LABEL[outcome].lower()} ({ev:.0f} expected events at 1k/arm)",
        )
        ax.legend(fontsize=8)
    viz.caption(
        fig,
        f"{AA_REPS:,} exact A/A splits of the real control group per point. Grey band: "
        "Monte Carlo 95% band around 5%. Pooled z and Wald coincide (hidden under each other). "
        "Both are calibrated from ~10 expected events per arm; Fisher is valid but conservative.",
    )
    viz.save(fig, "03_aa_calibration", FIG)


# ============================================================== 4. ITT
def itt(u: dict, cells: pd.DataFrame, arms: dict, nuis: dict, R: dict) -> dict:
    rng = np.random.default_rng(SEED + 2)
    n_c, n_t = arms[0]["n"], arms[1]["n"]
    t = u["treatment"]
    rows, scores = [], {}
    cell_t = cells.treatment.values
    for outcome in OUTCOMES + ("exposure",):
        xt, xc = arms[1][outcome], arms[0][outcome]
        y = u[outcome]
        if outcome != "exposure":
            d, se, lo, hi, p = inference.wald_diff(xt, n_t, xc, n_c)
            rows.append(
                {
                    "outcome": outcome,
                    "method": "Wald",
                    "estimate": d,
                    "se": se,
                    "ci_low": lo,
                    "ci_high": hi,
                    "p_value": p,
                }
            )
            nl, nh = inference.newcombe_diff_ci(xt, n_t, xc, n_c)
            rows.append(
                {
                    "outcome": outcome,
                    "method": "Newcombe score",
                    "estimate": d,
                    "ci_low": nl,
                    "ci_high": nh,
                }
            )
            al, ah = inference.agresti_caffo_ci(xt, n_t, xc, n_c)
            rows.append(
                {
                    "outcome": outcome,
                    "method": "Agresti-Caffo",
                    "estimate": d,
                    "ci_low": al,
                    "ci_high": ah,
                }
            )
            yv = cells[outcome].values

            def stat(draws, yv=yv):
                nt_ = draws[:, cell_t == 1].sum(1)
                nc_ = draws[:, cell_t == 0].sum(1)
                return (
                    draws[:, (cell_t == 1) & (yv == 1)].sum(1) / nt_
                    - draws[:, (cell_t == 0) & (yv == 1)].sum(1) / nc_
                )

            boot = inference.multinomial_bootstrap(cells.n.values, stat, BOOTSTRAP_REPS, rng)
            blo, bhi = inference.percentile_ci(boot)
            rows.append(
                {
                    "outcome": outcome,
                    "method": "Bootstrap (multinomial)",
                    "estimate": d,
                    "se": boot.std(ddof=1),
                    "ci_low": blo,
                    "ci_high": bhi,
                }
            )
            p_perm, _ = inference.permutation_test_props(xt, n_t, xc, n_c, BOOTSTRAP_REPS, rng)
            rows.append(
                {
                    "outcome": outcome,
                    "method": "Permutation (exact)",
                    "estimate": d,
                    "p_value": p_perm,
                }
            )
            for res in causal.ate_estimators(
                t, y, nuis["e"], nuis[f"mu1_{outcome}"], nuis[f"mu0_{outcome}"]
            )[1:]:
                rows.append({"outcome": outcome, **res})
        psi1, psi0 = causal.aipw_scores(
            t, y, nuis["e"], nuis[f"mu1_{outcome}"], nuis[f"mu0_{outcome}"]
        )
        scores[outcome] = (psi1, psi0)
    tab = pd.DataFrame(rows)
    save_table(tab, "itt_estimates", TAB, floatfmt=".6f")

    # primary: AIPW, Holm across the two confirmatory hypotheses
    prim = {}
    for outcome in OUTCOMES:
        psi1, psi0 = scores[outcome]
        est, se = causal.mean_se(psi1 - psi0)
        lift, lift_se = causal.relative_lift_aipw(psi1, psi0)
        naive = tab[(tab.outcome == outcome) & (tab.method == "Wald")].iloc[0]
        rl = inference.relative_lift(arms[1][outcome], n_t, arms[0][outcome], n_c)
        prim[outcome] = {
            **causal.summarise("AIPW", est, se),
            "relative_lift": lift,
            "relative_lift_se": lift_se,
            "relative_lift_ci": [lift - 1.96 * lift_se, lift + 1.96 * lift_se],
            "baseline_aipw": float(psi0.mean()),
            "naive_diff": float(naive.estimate),
            "naive_se": float(naive.se),
            "naive_relative_lift": float(rl[0]),
            "naive_relative_ci": [float(rl[2]), float(rl[3])],
            "se_ratio_aipw_vs_naive": se / float(naive.se),
        }
    p_holm = multiple.holm([prim[o]["p_value"] for o in OUTCOMES])
    for o, ph in zip(OUTCOMES, p_holm):
        prim[o]["p_holm"] = float(ph)
        prim[o]["reject_h0"] = bool(ph < ALPHA)
    R["itt"] = prim
    R["itt_table"] = tab.to_dict("records")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    methods = [
        "Wald",
        "Newcombe score",
        "Agresti-Caffo",
        "Bootstrap (multinomial)",
        "IPW (Hajek)",
        "Outcome regression",
        "AIPW (doubly robust)",
    ]
    for ax, outcome in zip(axes, OUTCOMES):
        sub = tab[tab.outcome == outcome].set_index("method").loc[methods]
        yy = np.arange(len(methods))[::-1]
        for k, (m, r) in enumerate(sub.iterrows()):
            col = viz.SIGNIF if m.startswith("AIPW") else viz.TREAT
            ax.errorbar(
                r.estimate * 100,
                yy[k],
                xerr=[[(r.estimate - r.ci_low) * 100], [(r.ci_high - r.estimate) * 100]],
                fmt="o",
                color=col,
                capsize=3,
                ms=5,
            )
        ax.set_yticks(yy, methods)
        ax.set(
            xlabel="Treatment - control (percentage points)",
            title=f"ITT effect on {LABEL[outcome].lower()}",
        )
        ax.grid(axis="y", visible=False)
    viz.caption(
        fig,
        "95% intervals. Top four: unadjusted estimators (differ only in the interval). "
        "Bottom three: adjusted for the 12 features with cross-fitted ML nuisances. AIPW is the "
        "pre-specified primary estimator.",
    )
    viz.save(fig, "04_itt_estimates", FIG)
    return scores


# ============================================================== 5. CACE
def cace(u: dict, arms: dict, scores: dict, R: dict) -> None:
    psd1, psd0 = scores["exposure"]
    d_score = psd1 - psd0
    t = u["treatment"]
    pi = t.mean()
    out = {"compliance_rate": float(arms[1]["exposure"] / arms[1]["n"])}
    rows = []
    for outcome in OUTCOMES:
        py1, py0 = scores[outcome]
        c, se = causal.ratio_of_scores(py1 - py0, d_score)
        y = u[outcome]
        naive_y = t * y / pi - (1 - t) * y / (1 - pi)
        naive_d = t * u["exposure"] / pi
        cn, sen = causal.ratio_of_scores(naive_y, naive_d)
        itt_est, itt_se = causal.mean_se(py1 - py0)
        # complier baseline: E[Y(0) | complier] = E[Y(1)|C] - CACE, with E[Y(1)|C] from the exposed
        exposed_rate = float(y[(t == 1) & (u["exposure"] == 1)].mean())
        out[outcome] = {
            "cace": c,
            "cace_se": se,
            "cace_ci": [c - 1.96 * se, c + 1.96 * se],
            "cace_naive": cn,
            "cace_naive_se": sen,
            "itt": itt_est,
            "itt_se": itt_se,
            "exposed_rate": exposed_rate,
            "complier_counterfactual_rate": exposed_rate - c,
            "complier_relative_lift": c / (exposed_rate - c),
        }
        rows += [
            {"outcome": outcome, "estimand": "ITT", "estimate": itt_est, "se": itt_se},
            {"outcome": outcome, "estimand": "CACE", "estimate": c, "se": se},
        ]
    R["cace"] = out
    tab = pd.DataFrame(rows)
    save_table(tab, "cace", TAB, floatfmt=".5f")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, outcome in zip(axes, OUTCOMES):
        sub = tab[tab.outcome == outcome]
        ax.bar(
            sub.estimand,
            sub.estimate * 100,
            yerr=1.96 * sub.se * 100,
            capsize=4,
            color=[viz.CONTROL, viz.TREAT],
        )
        for i, r in enumerate(sub.itertuples()):
            ax.text(
                i,
                r.estimate * 100,
                f"  +{r.estimate * 100:.2f} pp",
                va="bottom",
                ha="center",
                fontsize=9,
                color=viz.TEXT_2,
            )
        ax.set(ylabel="Effect (percentage points)", title=LABEL[outcome])
    viz.caption(
        fig,
        f"Only {out['compliance_rate']:.1%} of treated users were actually shown an ad. "
        "The ITT effect is diluted by the 96% who never saw one; the CACE (= ITT / share "
        "exposed, AIPW-adjusted) is the effect on those who did.",
    )
    viz.save(fig, "05_cace", FIG)


# ============================================================== 6. ratio metric
def ratio_metric(arms: dict, R: dict) -> None:
    """Conversion per visit: delta-method SE, and why it is not a causal effect."""
    res = {}
    for t, a in arms.items():
        n, v, c = a["n"], a["visit"], a["conversion"]
        mv, mc = v / n, c / n
        # per-user moments of binary X = visit, Y = conversion (Y <= X)
        var_x, var_y, cov = mv * (1 - mv), mc * (1 - mc), mc - mc * mv
        r, se = inference.ratio_metric_delta(c, v, n, var_y, var_x, cov)
        se_binom = np.sqrt(r * (1 - r) / v)
        res[t] = {
            "cvr_per_visit": r,
            "se_delta": float(se),
            "se_binomial_over_visits": float(se_binom),
        }
    diff = res[1]["cvr_per_visit"] - res[0]["cvr_per_visit"]
    se = np.hypot(res[1]["se_delta"], res[0]["se_delta"])
    R["ratio_metric"] = {
        "by_arm": res,
        "diff": diff,
        "se": float(se),
        "ci": [diff - 1.96 * se, diff + 1.96 * se],
    }


# ============================================================== 7. heterogeneity
def heterogeneity(u: dict, nuis: dict, scores: dict, R: dict) -> dict:
    fb = read_mart("criteo_feature_bins")
    rows = []
    bin_ids = {}
    for j, f in enumerate(FEATURES):
        b = u["bins"][f]
        bin_ids[f] = b
        n_sql = fb[fb.feature == f].groupby("bin").n.sum().values
        n_py = np.bincount(b)[1:]
        assert np.array_equal(n_sql, n_py), f"Python bins disagree with SQL mart for {f}"
        if b.max() == 1:
            continue  # constant at the quintiles: no subgroup to test
        for outcome in OUTCOMES:
            psi1, psi0 = scores[outcome]
            sc = psi1 - psi0
            for k in range(1, b.max() + 1):
                m = b == k
                est, se = causal.mean_se(sc[m])
                lo_x = float(u["x"][m, j].min())
                hi_x = float(u["x"][m, j].max())
                rows.append(
                    {
                        "outcome": outcome,
                        "feature": f,
                        "bin": k,
                        "n": int(m.sum()),
                        "x_range": f"[{lo_x:.2f}, {hi_x:.2f}]",
                        "estimate": est,
                        "se": se,
                        "p_value": float(2 * stats.norm.sf(abs(est / se))),
                    }
                )
    sub = pd.DataFrame(rows)
    # H0 for subgroups: "the effect in this subgroup equals the overall ATE" is the
    # heterogeneity question; "= 0" is the existence question. Report the heterogeneity one.
    for outcome in OUTCOMES:
        m = sub.outcome == outcome
        ate = R["itt"][outcome]["estimate"]
        z = (sub.loc[m, "estimate"] - ate) / sub.loc[m, "se"]
        sub.loc[m, "p_vs_ate"] = 2 * stats.norm.sf(np.abs(z))
    for method in ("bonferroni", "holm", "bh", "by"):
        sub[f"p_{method}"] = multiple.adjust(sub.p_vs_ate.values, method)
    sub["sig_raw"] = sub.p_vs_ate < ALPHA
    save_table(sub, "subgroups", TAB, floatfmt=".5f")
    counts = {m: int((sub[f"p_{m}"] < ALPHA).sum()) for m in ("bonferroni", "holm", "bh", "by")}
    counts["raw"] = int(sub.sig_raw.sum())

    # CATE: out-of-fold T-learner predictions, BLP and GATES on the AIPW scores
    cate = {}
    for outcome in OUTCOMES:
        psi1, psi0 = scores[outcome]
        tau_hat = nuis[f"mu1_{outcome}"] - nuis[f"mu0_{outcome}"]
        blp = causal.blp_test(psi1 - psi0, tau_hat)
        g = causal.gates(psi1 - psi0, tau_hat, 10)
        cate[outcome] = {"blp": blp, "gates": g}
        save_table(pd.DataFrame(g), f"gates_{outcome}", TAB, floatfmt=".5f")
    R["heterogeneity"] = {"n_hypotheses": len(sub), "discoveries": counts, "cate": cate}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    s = sub[sub.outcome == "visit"].sort_values("estimate").reset_index(drop=True)
    colors = np.where(
        s.p_holm < ALPHA,
        viz.SIGNIF,
        np.where(
            s.p_bh < ALPHA, viz.CATEGORICAL[3], np.where(s.sig_raw, viz.CATEGORICAL[0], viz.MUTED)
        ),
    )
    for i, r in s.iterrows():
        ax.errorbar(
            i,
            r.estimate * 100,
            yerr=1.96 * r.se * 100,
            fmt="o",
            ms=4,
            color=colors[i],
            capsize=0,
            lw=1,
        )
    ax.axhline(R["itt"]["visit"]["estimate"] * 100, color=viz.TEXT_2, ls="--", lw=1)
    ax.set_xticks(
        range(len(s)), [f"{r.feature}:{r.bin}" for r in s.itertuples()], rotation=90, fontsize=7
    )
    ax.set(ylabel="ITT on visit (pp)", title="Visit effect by feature-quantile subgroup")
    from matplotlib.lines import Line2D

    ax.legend(
        handles=[
            Line2D([], [], marker="o", ls="", color=c, label=lab)
            for c, lab in (
                (viz.SIGNIF, "differs from ATE after Holm"),
                (viz.CATEGORICAL[3], "after BH only"),
                (viz.CATEGORICAL[0], "raw p < 0.05 only"),
                (viz.MUTED, "not significant"),
            )
        ],
        fontsize=8,
        loc="upper left",
    )
    ax = axes[1]
    g = pd.DataFrame(cate["visit"]["gates"])
    ax.errorbar(
        g.group, g.estimate * 100, yerr=1.96 * g.se * 100, fmt="o", color=viz.TREAT, capsize=3
    )
    ax.plot(
        g.group,
        g.tau_hat_mean * 100,
        color=viz.CATEGORICAL[1],
        ls="--",
        marker="x",
        label="predicted (T-learner)",
    )
    ax.axhline(R["itt"]["visit"]["estimate"] * 100, color=viz.TEXT_2, lw=1, ls=":")
    blp = cate["visit"]["blp"]
    ax.set(
        xlabel="Decile of predicted CATE (out-of-fold)",
        ylabel="Effect on visit (pp)",
        title=f"GATES: BLP slope {blp['beta_het']:.2f} (se {blp['se_het']:.2f})",
    )
    ax.legend(fontsize=8)
    viz.caption(
        fig,
        f"Left: {len(s)} visit subgroups (of {len(sub)} hypotheses across both outcomes), "
        "AIPW scores averaged within each bin; tests are against the overall ATE. Right: "
        "group effects by decile of an out-of-fold CATE prediction; slope 1 = well calibrated.",
    )
    viz.save(fig, "06_heterogeneity", FIG)
    return bin_ids


# ============================================================== 8. forking paths
def forking_paths(u: dict, bin_ids: dict, R: dict, reps: int = 2000, batch: int = 50) -> None:
    """A/A within the real control group: how many 'significant subgroups' appear by chance?"""
    rng = np.random.default_rng(SEED + 4)
    ctrl = u["treatment"] == 0
    y = u["visit"][ctrl]
    n = y.size
    # membership matrix (subgroups x users) of all non-trivial subgroups
    rows, groups = [], 0
    for f in FEATURES:
        b = bin_ids[f][ctrl]
        if b.max() == 1:
            continue
        rows.append(b - 1 + groups)
        groups += int(b.max())
    users = np.tile(np.arange(n), len(rows))
    B = sparse.csr_matrix(
        (np.ones(users.size, np.float32), (np.concatenate(rows), users)), shape=(groups, n)
    )
    n_g = np.asarray(B.sum(1)).ravel()
    y_g = B @ y.astype(np.float32)
    found = {m: [] for m in ("none", "holm", "bh")}
    for _ in range(reps // batch):
        lab = (rng.random((n, batch)) < 0.5).astype(np.float32)
        n1 = B @ lab
        x1 = B @ (lab * y[:, None].astype(np.float32))
        n0 = n_g[:, None] - n1
        x0 = y_g[:, None] - x1
        _, p = inference.ztest_pooled(x1, n1, x0, n0)
        for j in range(batch):
            for m in found:
                found[m].append(int((multiple.adjust(p[:, j], m) < ALPHA).sum()))
    res = {
        m: {
            "mean_false_discoveries": float(np.mean(v)),
            "p_at_least_one": float(np.mean(np.array(v) > 0)),
        }
        for m, v in found.items()
    }
    R["forking_paths"] = {"groups": int(groups), "reps": reps, **res}

    fig, ax = plt.subplots(figsize=(7, 4))
    mx = max(max(v) for v in found.values())
    bins_ = np.arange(-0.5, mx + 1.5)
    for i, (m, lab_) in enumerate(
        (("none", "no correction"), ("holm", "Holm"), ("bh", "Benjamini-Hochberg"))
    ):
        ax.hist(
            found[m],
            bins=bins_,
            alpha=0.55,
            color=viz.CATEGORICAL[i],
            label=f"{lab_}: P(>=1) = {res[m]['p_at_least_one']:.0%}",
        )
    ax.set(
        xlabel=f"'Significant' subgroups out of {groups} (all false)",
        ylabel="A/A replicates",
        title="Garden of forking paths: subgroup hunting in an A/A test",
    )
    ax.legend(fontsize=8)
    viz.caption(
        fig,
        f"{reps:,} random 50/50 splits of the {n / 1e6:.1f}M control users; the same split is "
        "used for all subgroups, so their correlation is kept.",
    )
    viz.save(fig, "07_forking_paths", FIG)


# ============================================================== 9. Bayes
def bayesian(arms: dict, R: dict) -> None:
    rng = np.random.default_rng(SEED + 5)
    n_c, n_t = arms[0]["n"], arms[1]["n"]
    out, curves = {}, []
    for outcome in OUTCOMES:
        xt, xc = arms[1][outcome], arms[0][outcome]
        pooled = (xt + xc) / (n_t + n_c)
        priors = {
            "Uniform Beta(1,1)": (1.0, 1.0),
            "Jeffreys Beta(1/2,1/2)": (0.5, 0.5),
            "Sceptical (ESS 10k at pooled rate)": (pooled * 1e4, (1 - pooled) * 1e4),
        }
        out[outcome] = {}
        for name, pr in priors.items():
            s = bayes.beta_ab_summary(xt, n_t, xc, n_c, pr, rope=ROPE_RELATIVE, rng=rng)
            s.pop("_lift_draws")
            s["ship"] = bool(s["loss_ship_t"] < LOSS_THRESHOLD)
            out[outcome][name] = s
            # sensitivity: the same observed rates at a fraction of the sample size
            for frac in np.geomspace(1e-4, 1, 25):
                nt_, nc_ = max(int(n_t * frac), 1), max(int(n_c * frac), 1)
                xt_, xc_ = round(xt * frac), round(xc * frac)
                ss = bayes.beta_ab_summary(xt_, nt_, xc_, nc_, pr, draws=40_000, rng=rng)
                curves.append(
                    {
                        "outcome": outcome,
                        "prior": name,
                        "n_total": nt_ + nc_,
                        "p_t_better": ss["p_t_better"],
                        "loss_ship_t": ss["loss_ship_t"],
                    }
                )
        # normal-normal on the AIPW estimate with a sceptical prior (sd = 2% relative)
        itt_ = R["itt"][outcome]
        prior_sd = 0.02 * itt_["baseline_aipw"]
        m, sd = bayes.normal_posterior(itt_["estimate"], itt_["se"], 0.0, prior_sd)
        out[outcome]["AIPW + sceptical normal prior"] = {
            "prior_sd_abs": prior_sd,
            "post_mean": m,
            "post_sd": sd,
            "p_t_better": float(stats.norm.sf(0, m, sd)),
            "shrinkage_vs_aipw": 1 - m / itt_["estimate"],
        }
    R["bayes"] = out
    cv = pd.DataFrame(curves)
    save_table(cv, "bayes_prior_sensitivity", TAB, floatfmt=".5f")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, outcome in zip(axes, OUTCOMES):
        for i, prior in enumerate(cv.prior.unique()):
            s = cv[(cv.outcome == outcome) & (cv.prior == prior)]
            ax.plot(s.n_total, s.p_t_better, color=viz.CATEGORICAL[i], label=prior)
        ax.axhline(0.95, color=viz.MUTED, ls="--", lw=1)
        ax.set(
            xscale="log",
            xlabel="Users (same observed rates, scaled down)",
            ylabel="P(treatment > control)",
            title=f"{LABEL[outcome]}: when does the prior stop mattering?",
            ylim=(0.4, 1.01),
        )
        ax.legend(fontsize=8, loc="lower right")
    viz.caption(
        fig,
        "Posterior probability of superiority if the experiment had the same observed rates but "
        "fewer users. With millions of users all priors agree; below ~10^4 the sceptical prior "
        "visibly holds back conclusions.",
    )
    viz.save(fig, "08_bayes_prior_sensitivity", FIG)


# ============================================================== driver
def nuisances(u: dict, refit: bool = False) -> dict:
    if NUISANCE_CACHE.exists() and not refit:
        log.info("using cached cross-fitted nuisances (%s)", NUISANCE_CACHE.name)
        return dict(np.load(NUISANCE_CACHE))
    log.info("cross-fitting nuisance models (%d folds)", CROSSFIT_FOLDS)
    nuis = causal.crossfit_nuisances(
        u["x"],
        u["treatment"].astype(np.int8),
        {k: u[k].astype(np.int8) for k in ("visit", "conversion", "exposure")},
        CROSSFIT_FOLDS,
        CROSSFIT_TRAIN_ROWS,
        PROPENSITY_CLIP,
        SEED,
    )
    np.savez(NUISANCE_CACHE, **nuis)
    return nuis


def run(refit: bool = False) -> dict:
    viz.set_style()
    FIG.mkdir(parents=True, exist_ok=True)
    R: dict = {}
    cells = read_mart("criteo_cells")
    arms = arm_counts(cells)
    log.info("1/9 design")
    design(arms, R)
    log.info("loading 14M users")
    u = load_users()
    nuis = nuisances(u, refit)
    log.info("2/9 validity")
    validity(u, arms, nuis, R)
    log.info("3/9 A/A calibration")
    aa_calibration(arms, R)
    log.info("4/9 ITT")
    scores = itt(u, cells, arms, nuis, R)
    log.info("5/9 CACE")
    cace(u, arms, scores, R)
    log.info("6/9 ratio metric")
    ratio_metric(arms, R)
    log.info("7/9 heterogeneity")
    bin_ids = heterogeneity(u, nuis, scores, R)
    log.info("8/9 forking paths")
    forking_paths(u, bin_ids, R)
    log.info("9/9 Bayes")
    bayesian(arms, R)
    save_results(R, REPORTS / "results_criteo.json")
    return R
