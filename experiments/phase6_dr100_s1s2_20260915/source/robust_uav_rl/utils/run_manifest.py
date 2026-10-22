"""Record the working source and resolved CLI, without claiming exact resume."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys


def write_run_manifest(run_dir, args, env):
    package = Path(__file__).resolve().parents[1]
    root = package.parent
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(package.rglob("*.py"))}
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        head = None
    versions = {}
    for name in ("torch", "numpy", "pybullet", "gymnasium", "gym-pybullet-drones"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    payload = dict(cli=vars(args), python=sys.executable, platform=platform.platform(),
                   git_head=head, package_versions=versions, source_sha256=hashes,
                   resolved_env=dict(ctrl_freq=int(env.CTRL_FREQ),
                                     observation_dim=int(env.observation_space.shape[0]),
                                     pull_rate=float(env._pull_rate),
                                     mu_box=env._mu_max_vec.tolist(),
                                     mu_clip=bool(env._mu_clip)),
                   checkpoint_contract="network weights only; not exact training resume")
    inputs = {}
    for key in ("warmstart", "load", "victim"):
        value = getattr(args, key, None)
        if value:
            p = Path(value).resolve()
            inputs[key] = dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    payload["external_inputs"] = inputs
    path = Path(run_dir) / "run_manifest.json"
    # A manifest is evidence of an already started run. Do not silently replace it.
    with path.open("x", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
