"""Exploratory interpretation of one saved optimum, not a new policy experiment."""
from pathlib import Path
import hashlib
import json
import numpy as np
from game import GameSpec, build_game
from baselines import behavior_at

ROOT = Path(__file__).resolve().parent
CASE = "h3_p10_delayed_c1_b1"
folder = ROOT / "run_02/cases" / CASE
row = json.loads((folder / "result.json").read_text())
game = build_game(GameSpec(**row["spec"]))
with np.load(folder / "full_history_optimal.npz") as data:
    x, y = data["defender_realization"], data["attacker_realization"]
di = {i["key"]: i for i in game.defender_infos}
ai = {i["key"]: i for i in game.attacker_infos}
reach = {i["id"]: 0. for i in game.defender_infos if i["phase"] == "query"}


def visit(t, post, public, true, probability):
    if t == game.spec.horizon:
        return
    for noise, p in [(0, 1 - game.spec.p), (1, game.spec.p)]:
        state = post ^ noise
        attacker = ai[("attack", t, true, state)]
        for flip, ap in behavior_at(attacker, y).items():
            mass = probability * p * ap
            if mass <= 0:
                continue
            observed = state ^ flip
            qi = di[("query", t, public, observed)]
            reach[qi["id"]] += mass
            for query, qp in behavior_at(qi, x).items():
                if qp <= 0:
                    continue
                answer = state if query else None
                ci = di[("control", t, public, observed, query, answer)]
                for control, cp in behavior_at(ci, x).items():
                    if cp <= 0:
                        continue
                    nxt = state ^ control
                    visit(t + 1, nxt, public + ((observed, query, answer, control),),
                          true + ((state, flip, observed, query, answer, control, nxt),), mass * qp * cp)


visit(0, 0, (), (), 1.)
for t in range(game.spec.horizon):
    assert abs(sum(reach[i["id"]] for i in game.defender_infos if i["phase"] == "query" and i["t"] == t) - 1.) < 1e-8
examples = []
for t, hist in [(0, ()), (1, ((0, 0, None, 0),))]:
    for observed in (0, 1):
        info = di[("query", t, hist, observed)]
        examples.append({"t_zero_based": t, "observable_history": hist, "current_cheap_observation": observed,
                         "query_probability": behavior_at(info, x).get(1, 0.),
                         "own_parent_realization": float(x[info["parent_sequence"]]),
                         "reach_under_saved_saddle_profile": reach[info["id"]]})
output = {"case_id": CASE, "selection": "Posthoc largest remaining mixture-relative gap among eight probes",
          "examples": examples,
          "fixed_schedule_values": [{"times": r["fixed_schedule"], "value": r["value"]} for r in row["fixed_schedules"]],
          "interpretation": "One saved optimum; profile reach is under the saved LP saddle attacker, not every possible best response. Does not isolate budget memory from current-observation adaptation.",
          "policy_sha256": hashlib.sha256((folder / "full_history_optimal.npz").read_bytes()).hexdigest(),
          "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
out = ROOT / "policy_interpretation.json"
assert not out.exists()
out.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf8")
print(json.dumps(output, indent=2))
