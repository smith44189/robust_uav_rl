"""Validate and inventory the stage-4 research-screening package."""
from pathlib import Path
import ast
import hashlib
import json
import re
from datetime import datetime, timezone

root = Path(__file__).resolve().parent
files = sorted(p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts
               and p.name != "artifact_manifest.json")
json_count = 0
python_count = 0
links = []
for path in files:
    if path.suffix == ".json":
        json.loads(path.read_text(encoding="utf8"))
        json_count += 1
    if path.suffix == ".py":
        ast.parse(path.read_text(encoding="utf8"))
        python_count += 1
    if path.suffix == ".md":
        for link in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf8")):
            if "://" not in link:
                target = (path.parent / link.split("#")[0]).resolve()
                assert target.exists(), str(target)
                links.append(link)
calibration = json.loads((root / "verify_calibration.json").read_text(encoding="utf8"))
budget = json.loads((root / "verify_budget.json").read_text(encoding="utf8"))
assert calibration["passed"] and budget["passed"]
assert calibration["episodes_verified"] == 768
for file_name, expected in json.loads((root / "calibration_run_01" / "manifest.json").read_text()).items():
    assert hashlib.sha256((root / "calibration_run_01" / file_name).read_bytes()).hexdigest() == expected
assert hashlib.sha256((root / "calibration_probe.py").read_bytes()).hexdigest() == calibration["source_sha256"]
assert hashlib.sha256((root / "verify_calibration.py").read_bytes()).hexdigest() == calibration["verifier_sha256"]
assert hashlib.sha256((root / "budget_state_probe_results.json").read_bytes()).hexdigest() == budget["input_sha256"]
assert hashlib.sha256((root / "verify_budget.py").read_bytes()).hexdigest() == budget["verifier_sha256"]
manifest = {
    "created_utc": datetime.now(timezone.utc).isoformat(), "status": "complete",
    "json_parsed": json_count, "python_parsed": python_count,
    "local_report_links_verified": len(links), "files": len(files),
    "total_bytes": sum(p.stat().st_size for p in files),
    "checks": "Saved run hashes, independent verifier hashes, JSON syntax, Python syntax, local links; figure visually inspected separately",
    "artifacts": {str(p.relative_to(root)): {"bytes": p.stat().st_size,
                   "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in files},
}
(root / "artifact_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
print(json.dumps({k: v for k, v in manifest.items() if k != "artifacts"}, indent=2))
