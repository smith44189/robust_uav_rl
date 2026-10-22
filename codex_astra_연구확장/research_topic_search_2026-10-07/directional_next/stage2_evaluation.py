"""Evaluation of conditional-pilot certificates; truth never sets allocations."""
import numpy as np

from .confidence import coordinate_radius
from .risk import subset_indices


def attach_scheduled_evaluation(row, history, details, bounds, k, reference):
    row = dict(row)
    n = len(bounds[0])
    counts, mr = history[:, :n], history[:, n:2*n]
    mu, g = np.asarray(reference["mean"]), np.asarray(reference["gradient"])
    rl, ru = np.asarray(bounds[0]), np.asarray(bounds[1])
    factor = np.sqrt(np.log(2*n*np.pi**2*counts**2/(3*row["delta"] ))/(2*counts))
    mean_bad = bool(np.any(mu < np.maximum(rl, mr-(ru-rl)*factor)) or np.any(mu > np.minimum(ru, mr+(ru-rl)*factor)))
    subsets, _ = subset_indices(n, k)
    subset_truth = g[subsets].mean(axis=1)
    score_bad = False
    for checkpoint in details["checkpoints"]:
        point = np.asarray(checkpoint["fresh_gradient_means"])[subsets].mean(axis=1)
        radius = np.asarray(checkpoint["subset_radii"])
        score_bad |= bool(np.any(np.abs(point-subset_truth) > radius))
    true = reference["true_derivative"]
    row.update(true_gradient=true, false_certificate=bool(row["sign"] and row["sign"]*true <= 0),
               charged_action_transitions=3*row["samples"],
               any_observed_confidence_event_violation=mean_bad or score_bad,
               checked_history_rows=len(history))
    return row
