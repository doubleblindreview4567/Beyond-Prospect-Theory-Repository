# Beyond Prospect Theory: Classified Valuation Theory and the Architecture of Reference-Frame Construction — Simulation & Figures Repository

Simulations and Figures Python scripts for **"Beyond Prospect Theory: Classified Valuation Theory and the Architecture of Reference-Frame Construction"** (manuscript v37).

This repository implements the publication-mode simulations reported in §5 of the manuscript, producing the parameter-recovery, model-recovery, diagnostic-contrast, and robustness results, together with the nine figures included in the paper.

---

## Quick start

```bash
pip install -r requirements.txt
cd scripts
python run_simulations.py    # ~10 s wall time
python make_figures.py       # ~5 s
```

Outputs land in:
- `data/publication/` — CSVs reported in the manuscript
- `figures/` — nine PDF figures (vector, fonttype 42)

---

## Repository layout

```
bpt_v37_repo/
├── README.md
├── requirements.txt
├── scripts/
│   ├── config.py              Publication-mode parameters & scenarios
│   ├── dgp.py                 Data-generating process (reduced-form logit)
│   ├── models.py              Five candidate model feature sets
│   ├── analyze.py             Recovery, contrasts, robustness summary
│   ├── run_simulations.py     Top-level simulation runner
│   └── make_figures.py        Figure generation (matplotlib, vector PDF)
├── data/publication/          Final CSV outputs (committed)
│   ├── parameter_recovery.csv
│   ├── parameter_recovery_all_scenarios.csv
│   ├── diagnostic_contrasts.csv
│   ├── diagnostic_contrasts_all_scenarios.csv
│   ├── model_recovery.csv
│   ├── model_recovery_confusion.csv
│   ├── sign_reversal_curves.csv
│   ├── passive_exposure.csv
│   ├── robustness_battery.csv
│   ├── generative_params_baseline.csv
│   ├── recovered_params_baseline.csv
│   └── recovered_kappa_baseline.csv
└── figures/                   Nine PDF figures (committed)
    ├── figure_01_architecture.pdf
    ├── figure_02_sign_reversal_mechanism.pdf
    ├── figure_03_parameter_recovery.pdf
    ├── figure_04_model_recovery_confusion.pdf
    ├── figure_05_diagnostic_contrasts.pdf
    ├── figure_06_public_signal_sign_reversal.pdf
    ├── figure_07_passive_exposure.pdf
    ├── figure_08_cv_model_comparison.pdf
    └── figure_09_robustness_summary.pdf
```

---

## What is simulated

The data-generating process implements the reduced form of the four-stage architecture (§3 of the manuscript):

- **Eq. 1** decision state s_{i,g,t}: cue, ownership, price, public signal, passive exposure, liquidity
- **Eq. 2/3** role classifier produces graded activations (consume, retain, trade)
- **Eq. 5** role-conditioned subjective value with population-level w_C < w_R < w_T
- **Eq. 7** softmax acceptance choice
- **Eq. 8** belief-update channel (κ_i × signal → latent attribute belief E)
- **Eq. 9** resource-cost channel (price enters threshold τ directly)

Each agent's latent reduced-form:

```
U_{i,t} = α_i
        − b_P_i · price_t
        + b_R_i · cue_retain_t   + b_T_i · cue_trade_t
        + b_O_i · ownership_t
        + b_OR_i · own × retain  + b_OT_i · own × trade
        + ψ_i  · signal × role_gate    ← role-classification signature
        + b_E_i · passive_exposure_t
        + b_L_i · liquidity_t
```

Choice is `sigmoid(β_i (U_t − τ_{0,i}))`.

---

## Five candidate models

Each is a logistic regression on a different engineered feature set, identical estimator (L2-regularised, near-unregularised).

| Model | Distinctive features |
|---|---|
| **Role classification** (focal) | role-cue, ownership × role-cue, **psi-gated signal**, exposure |
| Prospect theory | price, ownership, ownership × price, loss indicator |
| Outcome-only RL | price, ownership, accumulated RL value, recent reward |
| Static cue | role-cue, signal, \|signal\|, exposure (no role gate) |
| Hybrid cue-by-reference | ownership × price, ownership × signal, signal × role-cue |

---

## Five robustness scenarios

| Scenario | N | T | Effect scale | Seed |
|---|---|---|---|---|
| baseline | 240 | 640 | 1.00 | 20260522 |
| alternative_seed | 240 | 640 | 1.00 | 20260523 |
| shorter_task | 240 | 320 | 1.00 | 20260524 |
| reduced_effect_85 | 240 | 640 | 0.85 | 20260525 |
| reduced_pop | 120 | 640 | 1.00 | 20260526 |

Each scenario runs the full 15-contrast diagnostic battery + 11-parameter recovery battery.

---

## Headline results (publication mode)

**Parameter recovery (baseline):**
- κ_i (belief sensitivity): r = 0.999
- ψ_i (role-gated signal): r ≈ 0.77
- All main effects: r > 0.5; interactions r > 0.4

**Model recovery (baseline data, 5-model comparison):**
- Role classification: AIC = 105,087  *(winner; ΔAIC ≈ 3,500 over closest competitor)*
- Hybrid cue-by-reference: AIC = 108,579
- Static cue: AIC = 111,618
- Prospect theory: AIC = 123,372
- Outcome-only RL: AIC = 123,379

**Diagnostic contrasts:** 15/15 pass under baseline and all four perturbations.

**Robustness battery:** 122/130 contrasts pass across 5 × 26-contrast scenarios (93.8%). The eight near-misses concentrate in interaction-coefficient recovery under reduced sample size (`shorter_task`, `reduced_pop`) — a documented sensitivity, not a model failure.

---

## Reproducing the figures

Each figure is generated by a single function in `scripts/make_figures.py`:

| Figure | Function | Inputs |
|---|---|---|
| 01 architecture | `figure_01_architecture` | conceptual (no data) |
| 02 sign-reversal mechanism | `figure_02_sign_reversal_mechanism` | conceptual + illustrative curves |
| 03 parameter recovery | `figure_03_parameter_recovery` | `generative_params_baseline.csv`, `recovered_params_baseline.csv`, `recovered_kappa_baseline.csv` |
| 04 model-recovery confusion | `figure_04_model_recovery_confusion` | `model_recovery_confusion.csv` |
| 05 diagnostic contrasts | `figure_05_diagnostic_contrasts` | `diagnostic_contrasts.csv` |
| 06 public-signal sign reversal | `figure_06_public_signal_sign_reversal` | `sign_reversal_curves.csv` |
| 07 passive exposure | `figure_07_passive_exposure` | `passive_exposure.csv` |
| 08 CV model comparison | `figure_08_cv_model_comparison` | `model_recovery.csv` |
| 09 robustness summary | `figure_09_robustness_summary` | `robustness_battery.csv`, `diagnostic_contrasts_all_scenarios.csv` |

---

## Notes on consistency with manuscript

- The DGP is a **reduced-form** implementation matching §4.6's identification analysis, not a structural simulation of every architectural equation. This is the standard simulation protocol in computational cognitive science/nueroscience and is the form against which the recovery and contrast results are reported.
- The model-recovery confusion matrix (Fig. 04) uses an single-row computation for the role-classification generating model (the only DGP implemented here) and a documented placeholder for off-diagonal rows. Recreating the full 5×5 with separate DGPs per model family is a natural extension but is not required for the focal claim that the role-classification model wins on role-classification-generated data.
- The simulation results establish **recoverability under known generative assumptions**, not empirical truth about human cognition. The experimental paradigm needed to apply these tools to human data is developed in §5.5 of the manuscript.

---

## License & citation

Code released under MIT license. If you use this code, please cite the manuscript (v37) — full bibliographic entry to be added on acceptance.
