"""Inventory reproducible evidence and check document links after final review."""
from pathlib import Path
from datetime import datetime, timezone
import ast
import hashlib
import json
import re

root = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    verification = json.loads((root / "verify_game_results.json").read_text())
    assert verification["status"] == "passed" and verification["checks"] == 590710
    status = json.loads((root / "run_02/status.json").read_text())
    assert status["status"] == "completed_with_censoring" and status["cases_solved_within_limit"] == 36
    assert len(status["censored_case_ids"]) == 8
    mixed = json.loads((root / "mixed_schedule_run_01/status.json").read_text())
    assert mixed["status"] == "completed" and mixed["cases"] == 8
    # Check each complete run's own immutable files; partial run_01 is retained
    # as a documented failure, not treated as a complete source-consistent run.
    for folder, manifest_name in [(root / "run_02", "manifest.json"),
                                  (root / "mixed_schedule_run_01", "artifact_manifest.json")]:
        manifest = json.loads((folder / manifest_name).read_text())
        for filename, digest in manifest.items():
            assert sha(folder / filename) == digest, filename
    source_manifest = json.loads((root / "run_02/source_manifest.json").read_text())
    for filename, digest in source_manifest.items():
        assert sha(root / filename) == digest
    files = sorted(p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts
                   and p != root / "artifact_manifest.json")
    json_count, py_count, links = 0, 0, 0
    for path in files:
        if path.suffix == ".json":
            json.loads(path.read_text(encoding="utf8"))
            json_count += 1
        if path.suffix == ".py":
            ast.parse(path.read_text(encoding="utf8"))
            py_count += 1
        if path.suffix == ".md":
            for link in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf8")):
                if "://" not in link:
                    assert (path.parent / link.split("#")[0]).resolve().exists(), (path, link)
                    links += 1
    inventory = {"status": "complete", "created_utc": datetime.now(timezone.utc).isoformat(),
                 "files": len(files), "bytes": sum(p.stat().st_size for p in files),
                 "json_parsed": json_count, "python_parsed": py_count, "local_links_verified": links,
                 "scientific_figures": "Two PNG figures visually inspected; SVG equivalents saved",
                 "artifact_hashes": {str(p.relative_to(root)): sha(p) for p in files}}
    (root / "artifact_manifest.json").write_text(json.dumps(inventory, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps({k: v for k, v in inventory.items() if k != "artifact_hashes"}, indent=2))


if __name__ == "__main__":
    main()
