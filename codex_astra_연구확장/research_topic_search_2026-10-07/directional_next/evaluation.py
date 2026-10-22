"""Truth-dependent diagnostics, deliberately outside allocation and stopping."""
import numpy as np

from .risk import subset_indices


def history_coverage(history, bounds, k, delta, method, reference):
    n_tasks = len(bounds[0])
    counts = history[:, :n_tasks]
    returns = history[:, n_tasks:2*n_tasks]
    scores = history[:, 2*n_tasks:3*n_tasks]
    mu, g = np.asarray(reference["mean"]), np.asarray(reference["gradient"])
    rl, ru, gl, gu = (np.asarray(x) for x in bounds)
    factor = np.sqrt(np.log(2*n_tasks*np.pi**2*counts**2/(3*delta))/(2*counts))
    lm, um = np.maximum(rl, returns-(ru-rl)*factor), np.minimum(ru, returns+(ru-rl)*factor)
    mean_bad = (mu < lm) | (mu > um)
    if method == "uniform_subset_sum":
        if not np.all(counts == counts[:, :1]):
            raise AssertionError("aggregate history has unequal task counts")
        subsets, _ = subset_indices(n_tasks, k)
        n = counts[:, 0]
        radius = (gu-gl)[0]*np.sqrt(np.log(2*len(subsets)*np.pi**2*n**2/(3*delta))/(2*k*n))
        gradient_bad = np.abs(scores[:, subsets].mean(axis=2) - g[subsets].mean(axis=1)) > radius[:, None]
    else:
        lg, ug = np.maximum(gl, scores-(gu-gl)*factor), np.minimum(gu, scores+(gu-gl)*factor)
        gradient_bad = (g < lg) | (g > ug)
    return {"any_observed_confidence_event_violation": bool(mean_bad.any() or gradient_bad.any()),
            "mean_violation_rows": int(np.any(mean_bad, axis=1).sum()),
            "gradient_violation_rows": int(np.any(gradient_bad, axis=1).sum()),
            "checked_history_rows": len(history)}


def attach_evaluation(row, history, bounds, k, reference):
    row = dict(row)
    true = reference["true_derivative"]
    row.update(true_gradient=true, false_certificate=bool(row["sign"] and row["sign"]*true <= 0),
               charged_action_transitions=3*row["samples"])
    row.update(history_coverage(history, bounds, k, row["delta"], row["method"], reference))
    return row


def attach_portfolio_evaluation(row, histories, bounds, k, reference):
    row = dict(row)
    row["branches"] = {name: attach_evaluation(branch, histories[name], bounds, k, reference)
                       for name, branch in row["branches"].items()}
    true = reference["true_derivative"]
    row.update(true_gradient=true, false_certificate=bool(row["sign"] and row["sign"]*true <= 0),
               charged_action_transitions=3*row["samples"],
               any_observed_confidence_event_violation=any(
                   branch["any_observed_confidence_event_violation"] for branch in row["branches"].values()))
    return row


def summarize(rows):
    groups = []
    for case, method in sorted({(row["case"], row["method"]) for row in rows}):
        rr = [row for row in rows if row["case"] == case and row["method"] == method]
        counts = np.asarray([row["samples"] for row in rr])
        censored = sum(row["censored"] for row in rr)
        groups.append({"case": case, "method": method, "runs": len(rr),
                       "restricted_mean_samples": float(counts.mean()),
                       "median_charged_samples": float(np.median(counts)),
                       "median_stopping_cost": None if censored*2 >= len(rr) else float(np.median(counts)),
                       "median_stopping_cost_status": "beyond_budget" if censored*2 >= len(rr) else "observed",
                       "charged_samples_IQR": np.quantile(counts, [.25, .75]).tolist(),
                       "certificate_count": sum(bool(row["sign"]) for row in rr),
                       "censored_count": censored, "false_certificates": sum(row["false_certificate"] for row in rr),
                       "certified_without_any_tail_id": sum(bool(row["sign"]) and not row["tail_identified_ever"] for row in rr),
                       "observed_CI_violation_runs": sum(row["any_observed_confidence_event_violation"] for row in rr)})
    return groups
