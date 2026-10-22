"""Three frozen query rules and two explicit controllers using legal information."""
from __future__ import annotations

RULES = ("alarm", "late_alarm", "alarm_stop_certified")


def certified_spent(history):
    return sum(int(bool(q) and observed != answer) for observed, q, answer, _ in history)


def query_action(spec, info, rule):
    assert rule in RULES and info["phase"] == "query"
    b = info["remaining_queries"]
    if b == 0:
        return 0
    if rule == "alarm_stop_certified" and certified_spent(info["history"]) >= spec.attack_budget:
        return 0
    if b >= spec.horizon - info["t"]:
        return 1
    return int(info["current_y"] == 1 and (rule != "late_alarm" or info["t"] >= 1))


def policy(spec, rule, use_certificate):
    def act(info):
        if info["phase"] == "query":
            action = query_action(spec, info, rule)
        elif info["query_action"]:
            action = info["query_result"]
        elif use_certificate and certified_spent(info["history"]) >= spec.attack_budget:
            action = info["current_y"]
        else:
            action = 0
        assert action in info["actions"]
        return {a: float(a == action) for a in info["actions"]}
    return act
