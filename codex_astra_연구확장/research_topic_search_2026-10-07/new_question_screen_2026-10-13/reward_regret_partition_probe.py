"""Small exact checks of a PARTITION reduction; not a hardness novelty claim."""
from __future__ import annotations

from fractions import Fraction
import hashlib
import itertools
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def main():
    output = HERE / 'reward_regret_partition_probe_results.json'
    if output.exists():
        raise FileExistsError('Existing output is preserved')
    examples = [(1,), (1, 1), (1, 2), (1, 2, 3), (1, 2, 4),
                (2, 3, 5), (2, 2, 3, 3), (1, 1, 1), (3, 4, 6, 7)]
    cases = []
    checks = 0
    for original in examples:
        B = sum(original) + 1
        weights = original + (B,)
        m = len(weights)
        variance = Fraction(sum(a * a for a in weights), m)
        r_squared = Fraction(B * B, m * m) / variance
        assert 0 < r_squared < 1
        checks += 1
        partitions = [signs for signs in itertools.product((-1, 1), repeat=len(original))
                      if sum(a * s for a, s in zip(original, signs)) == 0]
        equality_vertices = []
        for signs in itertools.product((-1, 1), repeat=m):
            raw_mean = Fraction(sum(a * s for a, s in zip(weights, signs)), m)
            # Equality f=1 is equivalent to ||z||=1 and x=r, with all normalizers positive.
            if raw_mean == Fraction(B, m):
                equality_vertices.append(signs)
                assert signs[-1] == 1
                assert sum(a * s for a, s in zip(original, signs[:-1])) == 0
                checks += 2
            occupancy = [Fraction(1 + sign, 2 * m) for sign in signs]
            occupancy += [Fraction(1 - sign, 2 * m) for sign in signs]
            assert sum(occupancy) == 1 and min(occupancy) >= 0
            checks += 1
        assert bool(partitions) == bool(equality_vertices)
        assert len(partitions) == len(equality_vertices)
        checks += 2
        # Rational-grid norm identity and equality condition, without square roots.
        for t in itertools.product((Fraction(-1), Fraction(-1, 2), Fraction(0),
                                    Fraction(1, 2), Fraction(1)), repeat=m):
            norm_squared = sum(v * v for v in t) / m
            raw_mean = sum(Fraction(a) * v for a, v in zip(weights, t)) / m
            x_squared = raw_mean * raw_mean / variance
            residual_squared = norm_squared - x_squared
            assert 0 <= residual_squared <= norm_squared <= 1
            assert (norm_squared == 1) == all(abs(v) == 1 for v in t)
            checks += 2
        cases.append({'partition_instance': list(original), 'B': B, 'contexts': m,
                      'proxy_variance_exact': str(variance), 'correlation_squared_exact': str(r_squared),
                      'partition_exists': bool(partitions),
                      'equality_vertices_count': len(equality_vertices)})
    result = {
        'status': 'passed', 'date': '2026-10-13', 'checks': checks, 'cases': cases,
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope': 'Exact Fraction checks of reduction algebra on nine small instances. Complexity theorem follows from the separate argument, not from finite testing.',
        'actual_policy_responses_generated': 0, 'random_draws': 0, 'training_performed': False,
    }
    output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({'status': result['status'], 'checks': checks, 'cases': len(cases)}))


if __name__ == '__main__':
    main()
