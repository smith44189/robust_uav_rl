"""Executed spoofing action: L2 rate limit, integration, then optional box clip.

NumPy is the simulator path; Torch is the differentiable actor/target path.
Replay already contains executed velocities and must not be projected again.
"""
import numpy as np


ACTION_SEMANTICS = "executed_velocity_l2_box_v1"


def integrate_velocity_numpy(mu_prev, request, dt, pull_rate, box=None):
    md = np.asarray(request, dtype=np.float32)
    # Preserve the simulator's original arithmetic (including float32 rounding).
    norm = float(np.linalg.norm(md))
    if norm > pull_rate:
        md = md * (pull_rate / norm)
    mu_next = np.asarray(mu_prev, dtype=np.float32) + md * dt
    if box is not None:
        mu_next = np.clip(mu_next, -np.asarray(box), np.asarray(box))
    mu_next = mu_next.astype(np.float32)
    return (mu_next - mu_prev) / dt, mu_next


def integrate_velocity_torch(mu_prev, request, dt, pull_rate, box=None):
    import torch

    norm = request.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    rate = torch.as_tensor(pull_rate, dtype=request.dtype, device=request.device)
    md = request * (rate / norm).clamp(max=1.0)
    mu_next = mu_prev + md * dt
    if box is not None:
        bound = torch.as_tensor(box, dtype=request.dtype, device=request.device)
        mu_next = torch.maximum(torch.minimum(mu_next, bound), -bound)
    return (mu_next - mu_prev) / dt, mu_next
