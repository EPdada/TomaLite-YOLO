# TomaLite-YOLO | vision release, 2026-12-24 | GPL-3.0 | see NOTICE.md
"""Wise-IoU v3 regression for matched [cx, cy, w, h] pairs in grid units."""
import torch
import torch.distributed as dist


def wise_iou_v3(pred, target, running_mean, alpha=1.9, delta=3.0):
    p, t = pred.float(), target.float()
    p0, p1 = p[:, :2] - p[:, 2:] / 2, p[:, :2] + p[:, 2:] / 2
    t0, t1 = t[:, :2] - t[:, 2:] / 2, t[:, :2] + t[:, 2:] / 2
    overlap = (torch.minimum(p1, t1) - torch.maximum(p0, t0)).clamp_min(0).prod(1)
    area = p[:, 2:].prod(1) + t[:, 2:].prod(1) - overlap
    error = (1.0 - overlap / area.clamp_min(1e-7)).clamp(0, 1)
    diagonal = (torch.maximum(p1, t1) - torch.minimum(p0, t0)).square().sum(1)
    distance = (p[:, :2] - t[:, :2]).square().sum(1)
    penalty = (distance / diagonal.detach().clamp_min(1e-7)).exp()
    beta = error.detach() / running_mean.detach().clamp_min(1e-6)
    focus = beta / (delta * alpha ** (beta - delta))
    return error * penalty * focus, error.detach()


@torch.no_grad()
def update_running_mean(mean, errors, momentum):
    # One update per training batch, weighted by positive matches at all scales.
    stats = torch.zeros(2, device=mean.device)
    if errors:
        combined = torch.cat(errors)
        stats[0] = combined.sum()
        stats[1] = combined.numel()
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(stats)
    observed = torch.where(stats[1] > 0, stats[0] / stats[1].clamp_min(1), mean)
    mean.lerp_(observed, momentum)
