"""
Five candidate model families (Methods §4.5).

Each model is a logistic regression on a model-specific feature set.
Implementing them as feature-set differences (rather than radically different
likelihoods) is what the manuscript specifies: same logistic link, same
fitting procedure, different engineered feature sets.

Models:
  (1) ROLE_CLASSIFICATION   - the focal model
  (2) PROSPECT_THEORY       - price, ownership, ownership*price, loss indicator, liquidity
  (3) RL_OUTCOME_ONLY       - price, ownership, accumulated RL value, recent reward, liquidity
  (4) STATIC_CUE            - price, ownership, role cue, signal, |signal|, exposure, liquidity
  (5) HYBRID_CUE_BY_REFERENCE - price, ownership, role cue, ownership*price,
                                ownership*signal, signal*role, liquidity

The role-classification model adds: role-conditioned w weights, role activation
gate (signal x role-active interactions distinct from signal x cue), and the
psi parameter as a separate signal x (retain+trade vs consume) term.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


def _add_cue_dummies(df):
    """One-hot encode role_cue (drop 'consume' as reference)."""
    return pd.get_dummies(df["role_cue"], prefix="cue").astype(float)


def features_role_classification(df, prior_reward=None):
    """
    Feature set for the role-classification model.
    Includes the role activation gate and the psi-gated signal term.
    """
    cue_d = _add_cue_dummies(df)
    cue_retain = cue_d.get("cue_retain", pd.Series(0, index=df.index)).values
    cue_trade = cue_d.get("cue_trade", pd.Series(0, index=df.index)).values
    cue_passive = cue_d.get("cue_passive", pd.Series(0, index=df.index)).values

    signal = df["signal"].values
    price = df["price"].values
    ownership = df["ownership"].values
    exposure = df["exposure"].values
    liquidity = df["liquidity"].values

    # psi-gated public-signal: signal x (retain+trade - consume) using activations as the gate
    a_role_gate = (df["a_retain"].values + df["a_trade"].values
                   - df["a_consume"].values)
    psi_term = signal * a_role_gate

    X = np.column_stack([
        np.ones_like(price),               # intercept
        price,                             # resource cost
        ownership,                         # ownership main effect
        cue_retain, cue_trade,             # role cues
        ownership * cue_retain,            # ownership x role-cue (retain)
        ownership * cue_trade,             # ownership x role-cue (trade)
        psi_term,                          # psi-gated signal (the key role-classification term)
        exposure,                          # passive exposure
        liquidity,
    ])
    names = [
        "intercept", "price", "ownership", "cue_retain", "cue_trade",
        "own_x_retain", "own_x_trade", "psi_term", "exposure", "liquidity",
    ]
    return X, names


def features_prospect_theory(df, prior_reward=None):
    """PT: ownership as reference, price, ownership*price, loss indicator, liquidity."""
    price = df["price"].values
    ownership = df["ownership"].values
    liquidity = df["liquidity"].values
    loss_indicator = (price > 0).astype(float)  # high price = loss frame relative to reference

    X = np.column_stack([
        np.ones_like(price),
        price,
        ownership,
        ownership * price,                 # the PT signature interaction
        loss_indicator,
        liquidity,
    ])
    names = ["intercept", "price", "ownership", "own_x_price", "loss", "liquidity"]
    return X, names


def features_rl_outcome(df, prior_reward=None):
    """Outcome-only RL: price, ownership, accumulated RL value, recent reward, liquidity."""
    if prior_reward is None:
        # Approximate accumulated RL value as a running average of past accepts
        # within each agent (computed in run_simulations.py from full sequence)
        rl_value = np.zeros(len(df))
        recent_reward = np.zeros(len(df))
    else:
        rl_value = prior_reward["rl_value"].values
        recent_reward = prior_reward["recent_reward"].values

    price = df["price"].values
    ownership = df["ownership"].values
    liquidity = df["liquidity"].values

    X = np.column_stack([
        np.ones_like(price),
        price,
        ownership,
        rl_value,
        recent_reward,
        liquidity,
    ])
    names = ["intercept", "price", "ownership", "rl_value", "recent_reward", "liquidity"]
    return X, names


def features_static_cue(df, prior_reward=None):
    """Static cue: cue effects with fixed (not role-conditioned) weights."""
    cue_d = _add_cue_dummies(df)
    cue_retain = cue_d.get("cue_retain", pd.Series(0, index=df.index)).values
    cue_trade = cue_d.get("cue_trade", pd.Series(0, index=df.index)).values

    signal = df["signal"].values
    price = df["price"].values
    ownership = df["ownership"].values
    exposure = df["exposure"].values
    liquidity = df["liquidity"].values

    X = np.column_stack([
        np.ones_like(price),
        price,
        ownership,
        cue_retain, cue_trade,
        signal,                            # fixed-sign signal
        np.abs(signal),                    # absolute signal (catches U-shaped effects)
        exposure,
        liquidity,
    ])
    names = ["intercept", "price", "ownership", "cue_retain", "cue_trade",
             "signal", "abs_signal", "exposure", "liquidity"]
    return X, names


def features_hybrid_cue_by_reference(df, prior_reward=None):
    """
    Hybrid: includes the cue-by-signal interaction (the most demanding competitor).
    Lacks the role-activation gate and the role-conditioned w weights.
    """
    cue_d = _add_cue_dummies(df)
    cue_retain = cue_d.get("cue_retain", pd.Series(0, index=df.index)).values
    cue_trade = cue_d.get("cue_trade", pd.Series(0, index=df.index)).values

    signal = df["signal"].values
    price = df["price"].values
    ownership = df["ownership"].values
    liquidity = df["liquidity"].values

    X = np.column_stack([
        np.ones_like(price),
        price,
        ownership,
        cue_retain, cue_trade,
        ownership * price,                 # ownership x price
        ownership * signal,                # ownership x signal
        signal * cue_retain,               # signal x cue (retain)
        signal * cue_trade,                # signal x cue (trade)
        liquidity,
    ])
    names = [
        "intercept", "price", "ownership", "cue_retain", "cue_trade",
        "own_x_price", "own_x_signal", "sig_x_retain", "sig_x_trade", "liquidity",
    ]
    return X, names


# Registry
MODELS = {
    "role_classification":     features_role_classification,
    "prospect_theory":         features_prospect_theory,
    "rl_outcome":              features_rl_outcome,
    "static_cue":              features_static_cue,
    "hybrid_cue_by_reference": features_hybrid_cue_by_reference,
}

MODEL_DISPLAY_NAMES = {
    "role_classification":     "Role classification",
    "prospect_theory":         "Prospect theory",
    "rl_outcome":              "Outcome-only RL",
    "static_cue":              "Static cue",
    "hybrid_cue_by_reference": "Hybrid cue-by-reference",
}


def fit_logit(X, y, max_iter=2000):
    """Fit logistic regression with L2 regularization (C=1e6 ~ near-unregularized)."""
    # Drop the explicit intercept column since LogisticRegression adds one
    X_ = X[:, 1:]
    clf = LogisticRegression(C=1e6, max_iter=max_iter, solver="lbfgs")
    clf.fit(X_, y)
    return clf


def predict_proba(clf, X):
    return clf.predict_proba(X[:, 1:])[:, 1]


def log_likelihood(clf, X, y):
    p = predict_proba(clf, X)
    eps = 1e-10
    return np.sum(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))


def compute_ic(clf, X, y):
    """AIC, BIC."""
    ll = log_likelihood(clf, X, y)
    k = X.shape[1]  # number of parameters (including intercept)
    n = X.shape[0]
    aic = 2 * k - 2 * ll
    bic = np.log(n) * k - 2 * ll
    return {"ll": ll, "aic": aic, "bic": bic, "k": k, "n": n}
