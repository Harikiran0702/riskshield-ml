"""Validation-only cost optimization for binary screening and three-way actions."""

import numpy as np
import pandas as pd

from riskshield.config.settings import SETTINGS
from riskshield.decisioning.policy import Policy
from riskshield.evaluation.metrics import metrics


def action_cost(y: np.ndarray, p: np.ndarray, policy: Policy, settings: dict = SETTINGS) -> float:
    y, p = np.asarray(y), np.asarray(p)
    approve = p < policy.review_threshold
    review = (p >= policy.review_threshold) & (p < policy.decline_threshold)
    decline = p >= policy.decline_threshold
    return float(
        settings["fraud_cost"] * y[approve].sum()
        + settings["review_cost"] * review.sum()
        + settings["fraud_cost"] * settings["review_miss_rate"] * y[review].sum()
        + settings["false_decline_cost"] * (1 - y[decline]).sum()
    )


def breakeven_decline_threshold(settings: dict = SETTINGS) -> float:
    """Calibrated probability above which declining costs less than reviewing.

    Declining a transaction with fraud probability p costs false_decline_cost * (1 - p).
    Reviewing it costs review_cost + fraud_cost * review_miss_rate * p. Declining is
    cheaper when p > (false_decline_cost - review_cost) / (false_decline_cost + miss_cost).
    Deriving the threshold from costs avoids fitting it to the handful of validation
    transactions with very high scores, which previously pushed it to 1.0 (never decline).
    """
    miss_cost = settings["fraud_cost"] * settings["review_miss_rate"]
    threshold = (settings["false_decline_cost"] - settings["review_cost"]) / (
        settings["false_decline_cost"] + miss_cost
    )
    if not 0 < threshold < 1:
        raise ValueError("Costs imply no decline region; check cost settings")
    return float(threshold)


def review_share(p: np.ndarray, policy: Policy) -> float:
    p = np.asarray(p)
    return float(((p >= policy.review_threshold) & (p < policy.decline_threshold)).mean())


def optimize(
    y: np.ndarray, p: np.ndarray, settings: dict = SETTINGS
) -> tuple[Policy, pd.DataFrame]:
    """Cost-derived decline threshold and the cheapest review threshold within capacity."""
    y, p = np.asarray(y), np.asarray(p)
    grid = np.linspace(0, 1, settings["threshold_steps"])
    rows = []
    for t in grid:
        m = metrics(y, p, float(t))
        (_, fp), (fn, _) = m["confusion_matrix"]
        rows.append(
            dict(
                threshold=float(t),
                precision=m["precision"],
                recall=m["recall"],
                false_positives=fp,
                false_negatives=fn,
                estimated_binary_cost=fn * settings["fraud_cost"]
                + int((p >= t).sum()) * settings["review_cost"],
            )
        )
    decline = breakeven_decline_threshold(settings)
    capacity = settings.get("max_review_rate")
    # Fine review grid below the decline threshold; capacity is the analyst queue limit.
    candidates = np.linspace(0, decline, settings.get("review_threshold_steps", 1001))[:-1]
    best = None
    for review in candidates:
        policy = Policy(float(review), decline)
        if capacity is not None and review_share(p, policy) > capacity:
            continue
        # Ties prefer the higher review threshold, i.e. the smaller review queue.
        candidate = (action_cost(y, p, policy, settings), -float(review))
        if best is None or candidate < best:
            best = candidate
    if best is None:
        # Even reviewing nothing below the decline threshold is impossible only if capacity < 0.
        raise ValueError("No review threshold satisfies the review capacity")
    return Policy(-best[1], decline), pd.DataFrame(rows)
