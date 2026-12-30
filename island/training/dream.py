"""The network that imagines the island.

It keeps a memory of Z numbers. Each step takes the memory and what the visitor pressed and returns a new memory.
A second part works out, for every pixel, which way the surface faces, how near it is, how bright it is and what it is.
It is never told where it is. The encoder (which looks at the real island) is needed in training, not on the page.

First stage, run from here: look at a view, remember it in Z numbers, and work the view out again.
usage: dream.py out.pt minutes [start.pt] """
import copy, math, os, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
from fast import *

Z, HID, WIDE, MORE, BASE, KN = 64, 768, 256, 320, 256, 20      # room for 20 kinds of thing
assert len(KINDS) == KN; HAS = slice(KN, KN + 6)
UP = [(192, 2), (160, 2), (160, 1), (128, 2), (128, 1), (80, 2), (48, 2), (32, 2)]      # 3x5 up to 192x320
OUT = 28                                       # 20 kinds of thing, 3 facing, nearness, brightness, dark parts, 2 spare
hold = lambda z: z.clamp(-6, 6)


class Dream(nn.Module):
    def __init__(s):
        super().__init__(); e, c = [], 6 + KN
        for o in (48, 96, 128, 160): e += [nn.Conv2d(c, o, 4, 2, 1), nn.GroupNorm(8, o), nn.SiLU()]; c = o
        s.enc = nn.Sequential(*e, nn.Flatten(), nn.Linear(160 * 60, 512), nn.SiLU(), nn.Linear(512, Z)); s.enc_spread = nn.BatchNorm1d(Z, affine=False, momentum=.02)   # keeps memories of different places well apart
        s.g1, s.g2, s.g3 = nn.Linear(Z + 2, HID), nn.Linear(HID + 2, HID), nn.Linear(HID, Z)
        s.f0, s.fc = nn.Linear(Z, WIDE), nn.Linear(WIDE + MORE, BASE * 15); s.m1, s.m2 = nn.Linear(WIDE, 512), nn.Linear(512, MORE); c = BASE; s.up = nn.ModuleList()
        for o, _ in UP: s.up.append(nn.Conv2d(c, o, 3, 1, 1)); c = o
        s.out = nn.Conv2d(c, OUT, 3, 1, 1)
        s.tilt = nn.ModuleList([nn.Linear(WIDE + MORE, 3 * o) for o, _ in UP])      # the memory lays a slanted plane under every channel, which gives straight edges somewhere to be
        for t in s.tilt: nn.init.zeros_(t.weight); nn.init.zeros_(t.bias)

    def see(s, seen):
        o, k = seen; return hold(s.enc_spread(s.enc(torch.cat([o, F.one_hot(k, KN).movedim(-1, 1).float()], 1)).float()))
    def push(s, z, a): h = F.relu(s.g1(torch.cat([z, a], -1))); return s.g3(F.relu(s.g2(torch.cat([h, a], -1))))
    def step(s, z, a): return hold((z + s.push(z, a) - s.push(z, torch.zeros_like(a))).float())   # nothing pressed, nothing changes
    def draw(s, z, part=None):                 # part: work out only a quarter of the large layers, starting at this row and column (training only)
        f = F.relu(s.f0(z)); f = torch.cat([f, F.relu(s.m2(F.relu(s.m1(f))))], 1); x = F.relu(s.fc(f)).view(-1, BASE, 3, 5).contiguous(memory_format=torch.channels_last)
        for i, (c, (_, u)) in enumerate(zip(s.up, UP)):
            if part and i == 6: x = x[:, :, part[0]:part[0] + 24, part[1]:part[1] + 40]
            x = c(F.interpolate(x, scale_factor=2, mode='nearest') if u == 2 else x); h, w = x.shape[2:]; H, W, k = (h, w, 0) if not part or i < 6 else (96 * (i - 5), 160 * (i - 5), 2 * (i - 5)); r, q = (part[0] * k, part[1] * k) if k else (0, 0)
            a, b, g = s.tilt[i](f).float()[..., None, None].chunk(3, 1); x = F.relu(x.float() + a + b * ((torch.arange(q, q + w, device=x.device) + .5) / W * 2 - 1) + g * ((torch.arange(r, r + h, device=x.device) + .5) / H * 2 - 1)[:, None])
        return s.out(x)


SMALL = (160, 96)                              # the encoder looks at a small view, the drawing is judged on a large one
def poses(n):
    """Places to look from: anywhere, or around one landmark and mostly towards it."""
    p = scatter(n, 'cuda'); c = torch.tensor([c for c, _, _ in PLACES.values()], device='cuda')[torch.randint(len(PLACES), (n,), device='cuda')]; a = torch.rand(n, device='cuda') * 2 * math.pi; r = 2.5 + 9 * torch.rand(n, device='cuda')
    q = torch.stack([c[:, 0] + r * a.cos(), c[:, 1] + r * a.sin(), a + math.pi + torch.randn(n, device='cuda') * .5], -1); q = walk(q, torch.zeros(n, 2, device='cuda')); q[:, 2] = torch.remainder(torch.atan2(c[:, 1] - q[:, 1], c[:, 0] - q[:, 0]) + torch.randn(n, device='cuda') * .5, 2 * math.pi)
    v = torch.tensor([view(k) for k in PLACES] + [START] * 2, device='cuda')[torch.randint(len(PLACES) + 2, (n,), device='cuda')]; v = v + torch.randn(n, 3, device='cuda') * v.new_tensor([1.2, 1.2, .25]) * torch.rand(n, 1, device='cuda'); v = walk(v, torch.zeros(n, 2, device='cuda'))      # where visitors stop
    u = torch.rand(n, device='cuda')[:, None]; return torch.where(u < .35, v, torch.where(u < .72, q, p))


def miss(y, seen):
    y = y.float(); o, k = seen; solid = (k >= 2)[:, None].float(); dx, dy = lambda v: v[..., 1:] - v[..., :-1], lambda v: v[..., 1:, :] - v[..., :-1, :]
    m = torch.cat([k[:, None].float() * 4, o[:, :3] * 1.5, o[:, 5:] * 2], 1); j = torch.zeros_like(solid); a, b = (dx(m).abs().amax(1, True) > .6).float(), (dy(m).abs().amax(1, True) > .6).float(); j[..., 1:] += a; j[..., :-1] += a; j[..., 1:, :] += b; j[..., :-1, :] += b
    care = 1 + 2 * (k >= 7)[:, None].float() + 3 * j.clamp(max=1); care = care / 1.8      # the things themselves, and their outlines, matter more than empty sky
    P, w = y[:, HAS], o.new_tensor([1, 1, 1, 2.5, .8, 3])[None, :, None, None] * solid * care; e = (P - o) * w
    return (F.cross_entropy(y[:, :KN], k, reduction='none') * care[:, 0]).mean() + e.abs().mean() * 2 + (e * e / care).mean() * 2 + .7 * (dx(e).abs().mean() + dy(e).abs().mean())


def shown(y):                                  # what the page makes of the network's answer
    k = y[:, :KN].argmax(1); o = y[:, HAS].clone(); o[:, :3] = F.normalize(o[:, :3], dim=1); o[:, 3:] = o[:, 3:].clamp(0, 1); return o, k


@torch.no_grad()
def check(net, p, z=None):
    real = see(p); z = net.see(see(p, *SMALL)) if z is None else z; o, k = shown(torch.cat([net.draw(z[i:i + 64]) for i in range(0, len(z), 64)])); mark = real[1] >= 7; both = (mark & (k == real[1])).sum() / (mark | (k >= 7)).sum()
    s = real[1] >= 2; return {'kinds right': round((k == real[1]).float().mean().item(), 4), 'landmark overlap': round(both.item(), 3), 'facing off': round(((o[:, :3] - real[0][:, :3]).abs().mean(1)[s]).mean().item(), 4), 'nearness off': round((o[:, 3] - real[0][:, 3]).abs()[s].mean().item(), 4)}


@torch.no_grad()
def sheet(net, out, cols=3):
    from PIL import Image
    P = torch.tensor([START] + [view(k) for k in PLACES], device='cuda')
    with torch.no_grad(): real, mine = surfaces(*see(P)), surfaces(*shown(net.draw(net.see(see(P, *SMALL)))))
    S = Image.new('RGB', (cols * 660, 5 * 200), 'white')
    for i in range(len(P)):
        for j, I in enumerate((real, mine)): S.paste(Image.fromarray((I[i] * 255).byte().cpu().numpy()), (i % cols * 660 + j * 322, i // cols * 200))
    S.save(out)


def follow(ema, net, k):
    with torch.no_grad():
        for p, q in zip(ema.parameters(), net.parameters()): p.lerp_(q, 1 - k)
        for p, q in zip(ema.buffers(), net.buffers()): p.copy_(q)


if __name__ == '__main__':
    out, minutes, B = sys.argv[1], float(sys.argv[2]), 64
    torch.manual_seed(7); test = poses(384); torch.manual_seed(0); torch.backends.cudnn.benchmark = True; torch.set_float32_matmul_precision('high'); net = Dream().cuda().to(memory_format=torch.channels_last)
    if len(sys.argv) > 3: old, new = torch.load(sys.argv[3]), net.state_dict(); fits = {k: v if v.shape == new[k].shape else torch.cat([v, torch.zeros(len(v), new[k].shape[1] - v.shape[1], device=v.device)], 1) for k, v in old.items() if k in new}; print('starting from', sys.argv[3], 'taking over', len(fits), 'of', len(new)); net.load_state_dict(fits, strict=False)
    ema = copy.deepcopy(net).eval(); opt = torch.optim.AdamW([p for n, p in net.named_parameters() if n[:2] not in ('g1', 'g2', 'g3')], 1e-3, weight_decay=1e-5, betas=(.9, .98), fused=True); t0 = time.time(); it = 0
    while True:
        f = (time.time() - t0) / 60 / minutes
        if f >= 1: break
        for g in opt.param_groups: g['lr'] = 1.3e-3 * min(1, (it + 1) / 300) * (.015 + .985 * .5 * (1 + math.cos(math.pi * f)))
        p = poses(B); a = torch.rand(B, 2, device='cuda') * 2 - 1; q = p
        for _ in range(1 + it % 3): q = walk(q, a)
        both = torch.cat([p, q])
        with torch.autocast('cuda', torch.bfloat16): e = net.see(see(both, *SMALL)); r, c = (int(torch.randint(25, ())), int(torch.randint(41, ()))); y = net.draw(e + .05 * torch.randn_like(e), (r, c))
        o, k = see(both); l = miss(y, (o[:, :, r * 4:r * 4 + 96, c * 4:c * 4 + 160], k[:, r * 4:r * 4 + 96, c * 4:c * 4 + 160])); near = F.mse_loss(e[:B], e[B:]); loss = l + .1 * near
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); it += 1; follow(ema, net, min(.999, it / (it + 100)))
        if it % 1000 == 0: print(it, f'{(time.time()-t0)/60:.1f}min loss {l.item():.4f} neighbours {near.item():.4f}', check(ema, test), flush=True); torch.save(ema.state_dict(), out); it % 5000 or sheet(ema, out.replace('.pt', '.png'))
    torch.save(ema.state_dict(), out); print('finished', it, check(ema, test), f'{torch.cuda.max_memory_allocated()/1e9:.1f}GB', 'numbers on the page', sum(p.numel() for n, p in ema.named_parameters() if not n.startswith('enc')), flush=True); sheet(ema, out.replace('.pt', '.png'))