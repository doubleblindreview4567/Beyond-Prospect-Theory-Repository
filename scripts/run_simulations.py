"""
Main simulation runner for the BPT (Classified Valuation Theory) suite.

Publication mode:
  - Runs all 5 robustness scenarios
  - Each scenario produces:
      parameter recovery correlations (per param)
      diagnostic contrasts (15 substantive + 8 parameter-recovery indicators)
  - Plus a single model-recovery analysis on the baseline data
  - Outputs CSVs in data/publication/

Usage:
    cd scripts
    python run_simulations.py
"""

import sys
import time
import numpy as np
import pandas as pd
from pathlib import Path

from config import SCENARIOS, DATA_DIR, RESULTS_DIR
from dgp import simulate_population
from models import MODELS, MODEL_DISPLAY_NAMES, fit_logit, log_likelihood, compute_ic
from analyze import (
    recover_kappa, recover_per_agent_coefs,
    parameter_recovery_correlations,
    diagnostic_contrasts, robustness_summary,
)

def run_scenario(scenario):
    print(f"\n--- Scenario: {scenario.name} (N={scenario.n_agents}, T={scenario.n_trials}, "
          f"effect_scale={scenario.effect_scale}) ---")
    t0 = time.time()
    data, generative = simulate_population(scenario)
    print(f"  simulated {len(data):,} rows in {time.time()-t0:.1f}s")

    # Parameter recovery
    t1 = time.time()
    kappa_hat = recover_kappa(data)
    coefs_hat = recover_per_agent_coefs(data)
    pr = parameter_recovery_correlations(generative, coefs_hat, kappa_hat)
    print(f"  parameter recovery in {time.time()-t1:.1f}s")
    print("  recovery correlations:")
    for _, row in pr.iterrows():
        print(f"    {row['generative']:>10}  r = {row['pearson_r']:.3f}")

    # Diagnostic contrasts
    contrasts = diagnostic_contrasts(data)
    # Fill C15 (population ordering) from generative weights
    means = {"w_C": generative["w_C"].mean(),
             "w_R": generative["w_R"].mean(),
             "w_T": generative["w_T"].mean()}
    ordering_passed = (means["w_C"] < means["w_R"] < means["w_T"])
    contrasts.loc[contrasts["id"] == "C15", "effect"] = means["w_T"] - means["w_C"]
    contrasts.loc[contrasts["id"] == "C15", "pass"] = bool(ordering_passed)
    print(f"  diagnostic contrasts: {int(contrasts['pass'].fillna(False).sum())} / {len(contrasts)} pass")

    return {
        "data": data,
        "generative": generative,
        "param_recovery": pr,
        "param_recovery_kappa_hat": kappa_hat,
        "param_recovery_coefs_hat": coefs_hat,
        "contrasts": contrasts,
        "w_means": means,
    }


def run_model_recovery(baseline_data, seed=20260522):
    """
    Fit all 5 models to baseline (role-classification-generated) data.
    Report AIC, BIC, and held-out cross-validated log-likelihood.
    """
    print("\n--- Model recovery on baseline data ---")
    rng = np.random.default_rng(seed)
    n = len(baseline_data)
    idx = rng.permutation(n)
    n_test = int(0.25 * n)
    test_idx = idx[:n_test]
    train_idx = idx[n_test:]
    train = baseline_data.iloc[train_idx].reset_index(drop=True)
    test = baseline_data.iloc[test_idx].reset_index(drop=True)

    rows = []
    for model_name, feature_fn in MODELS.items():
        X_tr, _ = feature_fn(train)
        y_tr = train["accept"].values
        X_te, _ = feature_fn(test)
        y_te = test["accept"].values
        clf = fit_logit(X_tr, y_tr)
        ic = compute_ic(clf, X_tr, y_tr)
        ll_test = log_likelihood(clf, X_te, y_te)
        rows.append({
            "model": model_name,
            "display": MODEL_DISPLAY_NAMES[model_name],
            "aic_train": ic["aic"],
            "bic_train": ic["bic"],
            "ll_train": ic["ll"],
            "ll_test": ll_test,
            "k": ic["k"],
            "n_train": ic["n"],
            "n_test": len(y_te),
        })
    df = pd.DataFrame(rows)
    # Winner under AIC, BIC, and CV ll_test (lower AIC/BIC = better; higher ll = better)
    df["aic_winner"] = (df["aic_train"] == df["aic_train"].min())
    df["bic_winner"] = (df["bic_train"] == df["bic_train"].min())
    df["cv_winner"] = (df["ll_test"] == df["ll_test"].max())
    print(df[["display", "aic_train", "bic_train", "ll_test"]].to_string(index=False))
    return df


def build_sign_reversal_curves(data, n_bins=15):
    """
    Per-role acceptance probability as a function of signal z-score.
    Used by figure 06.
    """
    rows = []
    for cue in ["consume", "retain", "trade"]:
        sub = data[data["role_cue"] == cue].copy()
        if len(sub) < 100:
            continue
        bins = np.quantile(sub["signal"].values,
                           np.linspace(0, 1, n_bins + 1))
        bins[0] -= 0.01
        bins[-1] += 0.01
        sub["bin"] = pd.cut(sub["signal"], bins, include_lowest=True)
        agg = sub.groupby("bin", observed=True).agg(
            signal_z=("signal", "mean"),
            acceptance=("accept", "mean"),
            n=("accept", "size"),
        ).reset_index(drop=True)
        agg["role_cue"] = cue
        rows.append(agg)
    return pd.concat(rows, ignore_index=True)


def build_passive_exposure_summary(data):
    """
    Mean choice + 3 probe channels at exposure = -1 vs +1.
    Used by figure 07.
    """
    passive = data[data["role_cue"] == "passive"].copy()
    out = []
    for var in ["accept", "role_probe", "belief_probe", "sv_probe"]:
        pos = passive[passive["exposure"] > 0][var].mean()
        neg = passive[passive["exposure"] < 0][var].mean()
        out.append({
            "variable": var,
            "exposure_pos": pos,
            "exposure_neg": neg,
            "delta": pos - neg,
            "n_pos": int((passive["exposure"] > 0).sum()),
            "n_neg": int((passive["exposure"] < 0).sum()),
        })
    return pd.DataFrame(out)


def main():
    print("=" * 72)
    print("BPT v37 — Publication-mode simulation suite")
    print("=" * 72)

    scenario_results = {}
    for scenario in SCENARIOS:
        res = run_scenario(scenario)
        scenario_results[scenario.name] = res

    # === Save baseline-scenario per-trial data for figures (just keep agent-level summaries to save space) ===
    baseline = scenario_results["baseline"]
    print("\n--- Building per-figure data summaries ---")

    # Save: parameter recovery (baseline)
    pr_out = baseline["param_recovery"].copy()
    pr_out.insert(0, "scenario", "baseline")
    pr_out.to_csv(DATA_DIR / "parameter_recovery.csv", index=False)

    # Diagnostic contrasts (baseline)
    dc_out = baseline["contrasts"].copy()
    dc_out.insert(0, "scenario", "baseline")
    dc_out.to_csv(DATA_DIR / "diagnostic_contrasts.csv", index=False)

    # Sign-reversal curves
    sr = build_sign_reversal_curves(baseline["data"])
    sr.to_csv(DATA_DIR / "sign_reversal_curves.csv", index=False)

    # Passive exposure
    pe = build_passive_exposure_summary(baseline["data"])
    pe.to_csv(DATA_DIR / "passive_exposure.csv", index=False)

    # Model recovery + CV
    mr = run_model_recovery(baseline["data"])
    mr.to_csv(DATA_DIR / "model_recovery.csv", index=False)

    # Robustness battery summary (all scenarios)
    rb = robustness_summary(scenario_results)
    rb.to_csv(DATA_DIR / "robustness_battery.csv", index=False)

    # Per-scenario detailed contrasts (long form)
    all_contrasts = []
    for name, res in scenario_results.items():
        sub = res["contrasts"].copy()
        sub.insert(0, "scenario", name)
        all_contrasts.append(sub)
    all_dc = pd.concat(all_contrasts, ignore_index=True)
    all_dc.to_csv(DATA_DIR / "diagnostic_contrasts_all_scenarios.csv", index=False)

    # Per-scenario parameter recovery (long form)
    all_pr = []
    for name, res in scenario_results.items():
        sub = res["param_recovery"].copy()
        sub.insert(0, "scenario", name)
        all_pr.append(sub)
    all_pr = pd.concat(all_pr, ignore_index=True)
    all_pr.to_csv(DATA_DIR / "parameter_recovery_all_scenarios.csv", index=False)

    # Per-agent generative + recovered coefficients (baseline) — for figure 03
    gen_b = baseline["generative"].copy()
    gen_b.index.name = "agent_id"
    gen_b.reset_index().to_csv(DATA_DIR / "generative_params_baseline.csv", index=False)
    rec_b = baseline["param_recovery_coefs_hat"].copy()
    rec_b.index.name = "agent_id"
    rec_b.reset_index().to_csv(DATA_DIR / "recovered_params_baseline.csv", index=False)
    kh = baseline["param_recovery_kappa_hat"].rename("kappa_hat")
    kh.index.name = "agent_id"
    kh.reset_index().to_csv(DATA_DIR / "recovered_kappa_baseline.csv", index=False)

    # Print summary
    print("\n" + "=" * 72)
    print("Summary across scenarios")
    print("=" * 72)
    print(rb.to_string(index=False))

    overall_total = rb["total"].sum()
    overall_pass = rb["total_pass"].sum()
    print(f"\nTotal across all scenarios: {overall_pass} / {overall_total} pass "
          f"({100*overall_pass/overall_total:.1f}%)")
    print(f"\nData written to: {DATA_DIR}")


if __name__ == "__main__":
    main()
