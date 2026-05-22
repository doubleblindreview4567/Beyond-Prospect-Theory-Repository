"""
Configuration for BPT (Classified Valuation Theory) simulation suite.

Publication mode reproduces the values reported in the manuscript:
- N=240 agents
- 640 trials per agent
- Five perturbation scenarios for robustness
- Three roles: {consume, retain, trade}
- 15 substantive diagnostic contrasts + 8 parameter-recovery contrasts = 23 per scenario
"""

import numpy as np
from dataclasses import dataclass, field

# -----------------------------------------------------------------------------
# Population-level role weights (architectural prediction: w_C < w_R < w_T)
# -----------------------------------------------------------------------------
W_C_MEAN = 0.55  # consume role weight
W_R_MEAN = 0.85  # retain role weight
W_T_MEAN = 1.20  # trade role weight
W_SD = 0.10      # cross-agent SD for each weight

# -----------------------------------------------------------------------------
# Per-agent population-level distributions of generative parameters
# -----------------------------------------------------------------------------
# (mean, sd) used to draw each agent's coefficient
POP_PARAMS = {
    "alpha":   (0.00,  0.50),   # intercept
    "kappa":   (1.00,  0.20),   # belief sensitivity to public-signal change
    "psi":     (0.80,  0.20),   # role-gated public-signal coefficient
    "b_P":     (-0.50, 0.15),   # price (resource-cost channel)
    "b_R":     (0.40,  0.15),   # role-cue main effect
    "b_O":     (0.35,  0.15),   # ownership main effect
    "b_OR":    (0.16,  0.10),   # ownership-by-role interaction
    "b_L":     (0.30,  0.15),   # liquidity effect
    "beta":    (2.50,  0.40),   # softmax inverse-temperature
    "tau_0":   (0.00,  0.20),   # baseline threshold
}

# Pre-specified recovery thresholds (Pearson r against generative values)
RECOVERY_THRESHOLDS = {
    "main_effects": 0.50,
    "interactions": 0.45,
    "psi":          0.45,
    "kappa":        0.50,
}

# -----------------------------------------------------------------------------
# Scenarios for robustness battery (each runs the full 23-contrast battery)
# -----------------------------------------------------------------------------
@dataclass
class Scenario:
    name: str
    n_agents: int
    n_trials: int
    effect_scale: float
    seed: int

SCENARIOS = [
    Scenario("baseline",          n_agents=240, n_trials=640, effect_scale=1.00, seed=20260522),
    Scenario("alternative_seed",  n_agents=240, n_trials=640, effect_scale=1.00, seed=20260523),
    Scenario("shorter_task",      n_agents=240, n_trials=320, effect_scale=1.00, seed=20260524),
    Scenario("reduced_effect_85", n_agents=240, n_trials=640, effect_scale=0.85, seed=20260525),
    Scenario("reduced_pop",       n_agents=120, n_trials=640, effect_scale=1.00, seed=20260526),
]

# -----------------------------------------------------------------------------
# Trial-design proportions (balanced across factorial cells)
# -----------------------------------------------------------------------------
# Each agent's 640 trials are split:
#   30% acquisition cue (consume)
#   30% retain cue
#   30% trade cue
#   10% passive-exposure trials (no-reward observation)
ROLE_CUE_FRACTIONS = {"consume": 0.30, "retain": 0.30, "trade": 0.30, "passive": 0.10}

# Ownership variation
OWNERSHIP_FRACTION = 0.50  # fraction of trials where the agent is in the "owns" condition

# Public-signal distribution: standardized z-scored
SIGNAL_MEAN = 0.0
SIGNAL_SD = 1.0

# Price scale (standardized)
PRICE_MEAN = 0.0
PRICE_SD = 1.0

# Liquidity
LIQUIDITY_MEAN = 0.0
LIQUIDITY_SD = 1.0

# Cross-validation for model recovery
CV_FOLDS = 5
TEST_SET_FRACTION = 0.25

# -----------------------------------------------------------------------------
# Output paths (resolved relative to repo root)
# -----------------------------------------------------------------------------
import pathlib
REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data" / "publication"
FIG_DIR = REPO_ROOT / "figures"
RESULTS_DIR = REPO_ROOT / "results" / "publication"

DATA_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
