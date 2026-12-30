"""Wander around the island: often on purpose towards a landmark, sometimes at random."""
import math, sys, time
import torch
from island import *

@torch.no_grad()
def wander(n, steps, dev='cuda', near=None):
    pose = scatter(n, dev); act = torch.zeros(n, 2, device=dev); left = torch.zeros(n, device=dev); goal = torch.zeros(n, 2, device=dev); seek = torch.zeros(n, dtype=torch.bool, device=dev); marks = torch.tensor([view(k)[:2] for k in PLACES] + [(0., 0.)] * 3, device=dev)
    if near is not None:                                                    # extra practice all round one landmark
        near = torch.tensor([c for c, _, _ in PLACES.values()], device=dev)[torch.arange(n, device=dev) % len(PLACES)]; a = torch.rand(n, device=dev) * 2 * math.pi; r = 3 + 6 * torch.rand(n, device=dev); pose = walk(torch.stack([near[:, 0] + r * a.cos(), near[:, 1] + r * a.sin(), a + math.pi + torch.randn(n, device=dev) * .6], -1), act)
    poses, acts = [pose], []
    for _ in range(steps):
        new = left <= 0; k = torch.rand(n, device=dev); go = torch.where(k < .62, 1., torch.where(k < .74, -1., 0.)); go = go * torch.where(torch.rand(n, device=dev) < .3, torch.rand(n, device=dev), 1.)
        turn = torch.where(torch.rand(n, device=dev) < .35, 0., 1.) * torch.sign(torch.randn(n, device=dev)) * torch.where(torch.rand(n, device=dev) < .5, torch.rand(n, device=dev), 1.)
        turn = torch.where((go == 0) & (turn == 0), 1., turn); fresh = torch.stack([go, turn], -1)
        act = torch.where(new[:, None], fresh, act); left = torch.where(new, torch.randint(4, 36, (n,), device=dev).float(), left - 1)
        # most of the time, head somewhere on purpose: often a landmark, otherwise anywhere inland
        b = torch.rand(n, device=dev) * 2 * math.pi; spot = marks[torch.randint(len(marks), (n,), device=dev)] + torch.randn(n, 2, device=dev) * 1.6 if near is None else near + torch.stack([b.cos(), b.sin()], -1) * 3.3 * torch.randint(2, (n, 1), device=dev)
        g = torch.where((torch.rand(n, device=dev) < .55)[:, None], spot, (torch.rand(n, 2, device=dev) - .5) * 26 if near is None else near + (torch.rand(n, 2, device=dev) - .5) * 16)
        goal = torch.where(new[:, None], g, goal); seek = torch.where(new, torch.rand(n, device=dev) < .72, seek); to = goal - pose[:, :2]; off = pose[:, 2] - torch.atan2(to[:, 1], to[:, 0]); off = torch.atan2(off.sin(), off.cos())
        aim = torch.stack([off.cos().clamp(min=0) ** 3, (off * 4).clamp(-1, 1)], -1); seek = seek & (to.norm(dim=-1) > 1); step = torch.where(seek[:, None], aim, act)
        pose = walk(pose, step); poses.append(pose); acts.append(step)
    return torch.stack(poses, 1), torch.stack(acts, 1)

