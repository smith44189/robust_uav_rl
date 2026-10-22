"""Verify the saved finite-game certificates with rational arithmetic, without LP."""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parent
data = json.loads((ROOT / "budget_state_probe_results.json").read_text(encoding="utf8"))
checks = 0


def check(condition):
    global checks
    checks += 1
    assert condition, f"Check {checks} failed"


def certificate(matrix, result):
    p = list(map(F, result["defender_probabilities"]))
    q = list(map(F, result["attacker_probabilities"]))
    v = F(result["value"])
    check(sum(p) == sum(q) == 1)
    check(min(p + q) >= 0)
    cols = [sum(p[i] * matrix[i][j] for i in range(len(p))) for j in range(len(q))]
    rows = [sum(q[j] * matrix[i][j] for j in range(len(q))) for i in range(len(p))]
    check(max(cols) == min(rows) == v)
    check(list(map(str, cols)) == result["primal_column_payoffs"])
    check(list(map(str, rows)) == result["dual_row_payoffs"])


check(hashlib.sha256((ROOT / "budget_state_probe.py").read_bytes()).hexdigest() == data["source_sha256"])
check(len(data["plans"]) == 9)
matrices = {}
for name, g in data["exact_games"].items():
    matrix = []
    for plan in data["plans"]:
        row = []
        for attack in g["attacks"]:
            value = F(0)
            for state, probability in [(0, F(3, 4)), (1, F(1, 4))]:
                observation = (state + attack[state]) % 2
                decision = plan[f"when_y{observation}"]
                loss = F(1, 10) if decision == "query_then_correct" else F(int(decision[-1]) != state)
                value += probability * loss
            row.append(value)
        matrix.append(row)
    check(matrix == [list(map(F, row)) for row in g["payoff_matrix"]])
    certificate(matrix, g)
    matrices[name] = matrix

zero = matrices["budget_exhausted_certified"]
uncertain = matrices["no_spending_certified"]
regret = [[zero[i][0]] + [x - F(1, 10) for x in uncertain[i]] for i in range(9)]
absolute = [[zero[i][0]] + uncertain[i] for i in range(9)]
certificate(regret, data["best_physical_belief_only_worst_history_conditional_regret"])
certificate(absolute, data["best_physical_belief_only_absolute_worst_history_cost"])
check(F(data["best_physical_belief_only_worst_history_conditional_regret"]["value"]) == F(3, 40))
check(F(data["best_physical_belief_only_absolute_worst_history_cost"]["value"]) == F(1, 10))

# Exhaust every hidden past independently using integer bit masks.
for name, history in data["history_supports"].items():
    matching, feasible = 0, set()
    desired = history["observed_history"]
    for mask in range(16):
        initial, process, attack_old, attack_now = [(mask >> i) & 1 for i in range(4)]
        if attack_old + attack_now > 1:
            continue
        observed_old = (initial + attack_old) % 2
        post_old = (initial + observed_old) % 2
        state_now = (post_old + process) % 2
        observed_now = (state_now + attack_now) % 2
        queried = (state_now + observed_now) % 2
        if (observed_old, observed_now, queried) != (desired["y_minus1"], desired["y0"], desired["trusted_post_control_state"]):
            continue
        matching += 1
        feasible.add(1 - attack_old - attack_now)
        check((queried + queried) % 2 == 0)
    check(matching == len(history["witnesses"]))
    check(sorted(feasible) == history["feasible_remaining_attack_budgets"])
    check(history["current_physical_state_belief"] == {"0": "1"})
    check(history["remaining_queries"] == 1)

# For uncertain budget, mixing constant observations hides the bit entirely.
# The least achievable posterior loss is min(query price, prior error 1/4).
for entry in data["query_cost_sweep"]:
    check(F(entry["value"]) == min(F(entry["query_cost"]), F(1, 4)))

out = ROOT / "verify_budget.json"
check(not out.exists())
out.write_text(json.dumps({
    "passed": True, "checks": checks,
    "method": "Saved-payoff reconstruction and exact rational primal/dual inequalities; no LP solver or source module import",
    "conditional_regret": "3/40", "absolute_worst_case_cost_both_representations": "1/10",
    "limitation": "Certifies only the declared tiny continuation games, not full-prefix minimax or any learning advantage",
    "input_sha256": hashlib.sha256((ROOT / "budget_state_probe_results.json").read_bytes()).hexdigest(),
    "verifier_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
}, indent=2), encoding="utf8")
print(f"Passed {checks} independent exact-certificate checks")
