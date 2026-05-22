"""
Data-Generating Process (DGP) for the role-classification model.

Reduced-form approach that matches the manuscript's identification analysis
(§4.6): the architecture's equations imply a per-trial latent utility
combining agent-specific coefficients on engineered features. Choice is the
sigmoid of this latent utility.

  U_{i,t} = alpha_i
          - b_P_i * price_t                       # resource-cost channel
          + b_R_i * cue_retain_t                  # role-cue effects
          + b_T_i * cue_trade_t
          + b_O_i * ownership_t                   # ownership main effect
          + b_OR_i * ownership_t * cue_retain_t   # ownership x retain
          + b_OT_i * ownership_t * cue_trade_t    # ownership x trade
          + psi_i * signal_t * role_gate_t        # role-gated signal (centerpiece)
          + b_E_i * exposure_t                    # passive exposure effect on choice
          + b_L_i * liquidity_t

  P(accept_t) = sigmoid(beta_i * (U_t - tau_0_i))

where role_gate_t = a_retain(s_t) + a_trade(s_t) - a_consume(s_t), computed
from the classifier that maps task state to role activations.
"""

import numpy as np
import pandas as pd
from config import (
    ROLE_CUE_FRACTIONS, OWNERSHIP_FRACTION,
    SIGNAL_MEAN, SIGNAL_SD, PRICE_MEAN, PRICE_SD,
    LIQUIDITY_MEAN, LIQUIDITY_SD,
    W_C_MEAN, W_R_MEAN, W_T_MEAN, W_SD,
)

ROLES = ["consume", "retain", "trade"]
ROLE_CUE_CODES = {"consume": 0, "retain": 1, "trade": 2, "passive": 3}

# Population parameters for the reduced-form DGP
DGP_POP = {
    "alpha":   (0.00, 0.30),
    "kappa":   (1.00, 0.20),
    "psi":     (0.85, 0.18),
    "b_P":     (0.70, 0.18),    # enters as -b_P*price
    "b_R":     (0.60, 0.18),
    "b_T":     (0.70, 0.18),
    "b_O":     (0.40, 0.18),
    "b_OR":    (0.45, 0.18),
    "b_OT":    (0.40, 0.18),
    "b_E":     (0.55, 0.18),
    "b_L":     (0.40, 0.18),
    "beta":    (1.80, 0.30),
    "tau_0":   (0.00, 0.20),
}


def draw_agent_population(n_agents, effect_scale, rng):
    agents = {}
    for name, (mu, sd) in DGP_POP.items():
        vals = rng.normal(mu, sd, size=n_agents)
        if name in {"kappa", "psi", "b_P", "b_R", "b_T", "b_O",
                    "b_OR", "b_OT", "b_E", "b_L"}:
            vals = vals * effect_scale
        agents[name] = vals
    agents["w_C"] = rng.normal(W_C_MEAN, W_SD, size=n_agents)
    agents["w_R"] = rng.normal(W_R_MEAN, W_SD, size=n_agents)
    agents["w_T"] = rng.normal(W_T_MEAN, W_SD, size=n_agents)
    agents["beta"] = np.clip(agents["beta"], 0.5, None)
    return pd.DataFrame(agents)


def design_trials(n_trials, rng):
    cue_labels = []
    for cue, frac in ROLE_CUE_FRACTIONS.items():
        cue_labels.extend([cue] * int(round(frac * n_trials)))
    while len(cue_labels) < n_trials:
        cue_labels.append("consume")
    cue_labels = cue_labels[:n_trials]
    rng.shuffle(cue_labels)

    price     = rng.normal(PRICE_MEAN, PRICE_SD, size=n_trials)
    signal    = rng.normal(SIGNAL_MEAN, SIGNAL_SD, size=n_trials)
    liquidity = rng.normal(LIQUIDITY_MEAN, LIQUIDITY_SD, size=n_trials)
    ownership = (rng.uniform(size=n_trials) < OWNERSHIP_FRACTION).astype(float)
    exposure = np.where(
        np.array(cue_labels) == "passive",
        rng.choice([-1.0, 1.0], size=n_trials),
        0.0,
    )
    df = pd.DataFrame({
        "trial":     np.arange(n_trials),
        "role_cue":  cue_labels,
        "price":     price,
        "signal":    signal,
        "liquidity": liquidity,
        "ownership": ownership,
        "exposure":  exposure,
    })
    df["role_cue_code"] = df["role_cue"].map(ROLE_CUE_CODES)
    df["cue_retain"]  = (df["role_cue"] == "retain").astype(float)
    df["cue_trade"]   = (df["role_cue"] == "trade").astype(float)
    df["cue_consume"] = (df["role_cue"] == "consume").astype(float)
    df["cue_passive"] = (df["role_cue"] == "passive").astype(float)
    return df


def compute_role_activations(trials, rng):
    """Eq.~2/3: graded role activations from cue, ownership, exposure."""
    cue_c = trials["cue_consume"].values
    cue_r = trials["cue_retain"].values
    cue_t = trials["cue_trade"].values
    cue_p = trials["cue_passive"].values
    own   = trials["ownership"].values
    exp   = trials["exposure"].values

    logit_c = 1.6 * cue_c - 0.5 * own - 0.30 * exp + 0.30 * cue_p
    logit_r = 1.6 * cue_r + 0.6 * own + 0.20 * exp + 0.50 * cue_p
    logit_t = 1.6 * cue_t + 0.4 * own + 0.40 * exp + 0.40 * cue_p
    sd = 0.15
    logit_c += rng.normal(0, sd, size=len(cue_c))
    logit_r += rng.normal(0, sd, size=len(cue_c))
    logit_t += rng.normal(0, sd, size=len(cue_c))

    L = np.column_stack([logit_c, logit_r, logit_t])
    L -= L.max(axis=1, keepdims=True)
    eL = np.exp(L)
    a = eL / eL.sum(axis=1, keepdims=True)
    return a


def simulate_agent(agent_idx, agent_row, n_trials, rng):
    trials = design_trials(n_trials, rng)
    a_roles = compute_role_activations(trials, rng)
    a_consume = a_roles[:, 0]
    a_retain  = a_roles[:, 1]
    a_trade   = a_roles[:, 2]
    role_gate = a_retain + a_trade - a_consume

    E = (agent_row["kappa"] * trials["signal"].values
         + 0.25 * trials["exposure"].values
         + rng.normal(0, 0.25, size=n_trials))

    U = (
          agent_row["alpha"]
        - agent_row["b_P"]  * trials["price"].values
        + agent_row["b_R"]  * trials["cue_retain"].values
        + agent_row["b_T"]  * trials["cue_trade"].values
        + agent_row["b_O"]  * trials["ownership"].values
        + agent_row["b_OR"] * trials["ownership"].values * trials["cue_retain"].values
        + agent_row["b_OT"] * trials["ownership"].values * trials["cue_trade"].values
        + agent_row["psi"]  * trials["signal"].values * role_gate
        + agent_row["b_E"]  * trials["exposure"].values
        + agent_row["b_L"]  * trials["liquidity"].values
    )
    SV = U - agent_row["alpha"]

    Q = U - agent_row["tau_0"]
    p_accept = 1.0 / (1.0 + np.exp(-agent_row["beta"] * Q))
    accept = (rng.uniform(size=n_trials) < p_accept).astype(int)

    trials["agent_id"]     = agent_idx
    trials["a_consume"]    = a_consume
    trials["a_retain"]     = a_retain
    trials["a_trade"]      = a_trade
    trials["role_probe"]   = role_gate
    trials["belief_probe"] = E
    trials["sv_probe"]     = SV
    trials["p_accept"]     = p_accept
    trials["accept"]       = accept
    return trials


def simulate_population(scenario, rng=None):
    if rng is None:
        rng = np.random.default_rng(scenario.seed)
    elif isinstance(rng, int):
        rng = np.random.default_rng(rng)
    agents = draw_agent_population(scenario.n_agents, scenario.effect_scale, rng)
    rows = []
    for i in range(scenario.n_agents):
        agent_row = agents.iloc[i]
        agent_data = simulate_agent(i, agent_row, scenario.n_trials, rng)
        rows.append(agent_data)
    long_df = pd.concat(rows, ignore_index=True)
    return long_df, agents
