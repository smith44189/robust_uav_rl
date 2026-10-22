"""Evaluation-only true-model max-ray diagnostic; no sampling or policy selection."""
from pathlib import Path
import hashlib
import json
import numpy as np
from structured_certificate import context, max_ray, ELL
from run_structured_learning import evaluate

HERE = Path(__file__).resolve().parent


def main():
    refs_path = HERE / 'run_01/population_comparator_enclosures.json'
    refs = json.loads(refs_path.read_text(encoding='utf-8'))
    rows = []
    for theta_string, ref in refs.items():
        theta = float(theta_string)
        ctx = context(theta)
        pi = max_ray(ctx, ELL)
        score = evaluate(ctx, pi, ref, .003, .02)
        rows.append({'theta_evaluation_only': theta, 'true_model_max_ray_policy': pi.tolist(),
                     'eta_safe_optimum_lower': ref['optimum_lower'],
                     'eta_safe_optimum_upper': ref['optimum_upper'], **score})
    artifact = {'status': 'completed', 'rows': rows, 'additional_environment_observations': 0,
                'not_used_for_candidate_selection_or_stopping': True,
                'values_are_numerical_enclosures_not_exact_optimal_values': True,
                'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'frozen_population_reference_sha256': hashlib.sha256(refs_path.read_bytes()).hexdigest()}
    (HERE / 'population_diagnostics.json').write_text(json.dumps(artifact, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps([{'theta': x['theta_evaluation_only'], 'gap_lower': x['regret_excess_lower'],
                       'gap_upper': x['regret_excess_upper'], 'definite_failure': x['definite_performance_failure']} for x in rows], indent=2))


if __name__ == '__main__':
    main()
