"""Small exact sanity check, not a new RL algorithm or benchmark.

Checks why smooth V* alone does not control action loss under hidden state.
The critique targets Appendix A of arXiv:2610.00729v1 as written, not its
empirical results. Independent current latent states are Bernoulli(1/2).
The ordinary observation reveals state; the reward-only policy gets past
actions/rewards. Past rewards cannot reveal a freshly independent state.
"""
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path


def run():
    records = []
    for gamma in [F(0), F(1, 2), F(9, 10), F(99, 100)]:
        v_star = 1 / (1 - gamma)
        v_reward = F(1, 2) / (1 - gamma)
        q = [[F(int(s == a)) + gamma * v_star for a in (0, 1)] for s in (0, 1)]
        assert all(max(q[s]) == v_star for s in (0, 1))
        assert v_reward == F(1, 2) + gamma * v_reward
        # Every action mixture has reward 1/2 under an independent fair state.
        for p in [F(i, 20) for i in range(21)]:
            er = sum(F(1, 2) * ((1 - p) * int(s == 0) + p * int(s == 1)) for s in (0, 1))
            assert er == F(1, 2)
        # V* constant: minimal Lipschitz constant is zero. Reconstruction
        # phi(h)=0 belongs to S={0,1} and has maximal error epsilon=1.
        claimed_rhs = F(0) * F(1) / (1 - gamma)
        assert v_star - v_reward > claimed_rhs
        # A common-action regret radius, unlike V* smoothness, sees the loss.
        action_ambiguity = F(1, 2)
        assert v_star - v_reward == action_ambiguity / (1 - gamma)
        records.append({"gamma": str(gamma), "full_state_value": str(v_star),
                        "reward_history_value": str(v_reward), "actual_gap": str(v_star-v_reward),
                        "v_star_lipschitz": "0", "reconstruction_epsilon": "1",
                        "claimed_rhs": str(claimed_rhs), "common_action_regret": str(action_ambiguity)})
    return {"status": "passed", "date": "2026-10-12", "cases": records,
            "model": "S=A={0,1}; S_t iid Bernoulli(1/2); r(s,a)=1[s=a]; reward-only history contains only prior rewards/actions",
            "scope": "Bayes initial value under uniform current state; two histories compatible with both states require one common action law. A pointwise bound valid for every compatible state would imply this expected bound, so its violation also disproves that general pointwise claim.",
            "source_target": "https://arxiv.org/html/2610.00729v1#A1",
            "interpretation": "V* Lipschitz plus approximate reconstruction alone is insufficient; action-value/advantage regularity or control-equivalence is needed. This elementary correction is not a publication-level novelty claim.",
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    out = Path(__file__).with_name("value_smoothness_counterexample.json")
    if out.exists():
        raise FileExistsError(out)
    result = run()
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "cases": len(result["cases"]), "output": str(out)}, ensure_ascii=False))
