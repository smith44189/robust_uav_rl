"""Validate the local Stage6 handoff and inventory it without changing evidence."""
from __future__ import annotations

import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def main():
    raw_hashes = read(ROOT / "run_01/manifest.json")
    for name, digest in raw_hashes.items():
        assert sha(ROOT / "run_01" / name) == digest, name
    source_hashes = read(ROOT / "run_01/source_manifest.json")
    for name, digest in source_hashes.items():
        assert sha(Path(name)) == digest, name
    verifier = read(ROOT / "verify_mechanism_results.json")
    assert verifier["status"] == "passed" and verifier["checks"] == 297580
    assert sha(ROOT / "verify_mechanism.py") == verifier["verifier_sha256"]
    theory = read(ROOT / "verify_theory_extension_results.json")
    assert theory["status"] == "passed" and theory["checks"] == 43
    assert sha(ROOT / "verify_theory_extension.py") == theory["verifier_sha256"]
    for name, digest in theory["input_hashes"].items():
        assert sha(Path(name)) == digest, name
    control = read(ROOT / "control_inspection.json")
    assert control["status"] == "completed" and control["sources_unchanged"]
    for name, digest in control["source_sha256"].items():
        assert sha(Path(name)) == digest, name
    summary = read(ROOT / "analysis_01/summary.json")
    assert sha(ROOT / "run_01/results.json") == summary["source_sha256"]
    assert sha(ROOT / "analyze_mechanism.py") == summary["analysis_source_sha256"]
    decision = read(ROOT / "decision_summary.json")
    assert decision["main_cases"] == len(summary["rows"]) == 17
    counts = summary["counts"]["all"]
    assert counts["alarm_with_optimal_control_matches_full"] == 8
    assert counts["alarm_with_simple_control_matches_full"] == 0
    assert counts["alarm_with_simple_control_beats_private_mixture"] == 7
    assert abs(decision["strongest_prior_case"]["explicit_policy_fraction_of_prior_gap_recovered"] - summary["strongest_case"]["simple_gap_recovery"]) < 1e-12
    assert abs(decision["finite_grid_findings"]["largest_alarm_with_optimal_control_relative_excess"] - summary["largest_alarm_relative_excess"]["alarm_optimal_excess_fraction"]) < 1e-12

    files = sorted(p for p in ROOT.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    json_count = py_count = 0
    local_links = []
    for path in files:
        if path.suffix == ".json":
            read(path)
            json_count += 1
        if path.suffix == ".py":
            ast.parse(path.read_text(encoding="utf8"), filename=str(path))
            py_count += 1
        if path.suffix == ".md":
            for target in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)",path.read_text(encoding="utf8")):
                if target.startswith(("https://","http://","#")):
                    continue
                resolved = (path.parent / unquote(target.split("#")[0])).resolve()
                if resolved != ROOT / "artifact_manifest.json":
                    assert resolved.exists(), (path.name,target)
                local_links.append(dict(source=str(path.relative_to(ROOT)),target=target))
    validation = dict(status="passed",created_utc=datetime.now(timezone.utc).isoformat(),
        raw_artifact_hashes_checked=len(raw_hashes),producer_source_hashes_checked=len(source_hashes),
        parsed_json_files=json_count,python_sources_parsed=py_count,local_links_checked=len(local_links),
        local_links=local_links,figures_visually_inspected=["analysis_01/strongest_case.png","analysis_01/new_parameter_limits.png"],
        peer_review="Independent numeric/causal and literature/decision reviews; no material issue outstanding.",
        scope="Handoff integrity and consistency checks; scientific checks are preserved in separate independent verification reports.")
    (ROOT/"artifact_validation.json").write_text(json.dumps(validation,ensure_ascii=False,indent=2),encoding="utf8")
    files=sorted(p for p in ROOT.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.name != "artifact_manifest.json")
    manifest={str(p.relative_to(ROOT)):dict(sha256=sha(p),bytes=p.stat().st_size) for p in files}
    (ROOT/"artifact_manifest.json").write_text(json.dumps(dict(created_utc=datetime.now(timezone.utc).isoformat(),
        excludes=["__pycache__","artifact_manifest.json (self)"],files=manifest),ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps(dict(status="passed",files=len(manifest),bytes=sum(x["bytes"] for x in manifest.values()),
                         local_links=len(local_links),json_files=json_count,python_files=py_count),indent=2))


if __name__ == "__main__":
    main()
