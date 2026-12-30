"""Train a neural cellular automaton to grow target.npy from one cell and to heal it when torn.
Method after Mordvintsev et al., "Growing Neural Cellular Automata", Distill 2020. Every cell runs the same small network on what it sees of its 8 neighbors. Unlike the original, each cell is also told where it sits.
usage: learn.py name iterations [--school 800] [--resume other]"""
import argparse, copy, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
from PIL import Image
here = Path(__file__).parent; C, N, SEED = 16, 120, (62, 58); dev = 'cuda'

def place():  # what each cell knows about where it sits: waves across the picture, from very wide to four cells long
    yy, xx = torch.meshgrid((torch.arange(N) + .5) / N, (torch.arange(N) + .5) / N, indexing='ij'); f = []
    for k in (.5, 1, 2, 4, 8, 16): f += [torch.sin(6.2831853*k*xx), torch.cos(6.2831853*k*xx), torch.sin(6.2831853*k*yy), torch.cos(6.2831853*k*yy)]
    return torch.stack(f)[None]
class CA(nn.Module):
    def __init__(s, H):
        super().__init__()
        i = torch.tensor([[0, 0, 0], [0, 1., 0], [0, 0, 0]]); x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1.]]) / 8; l = torch.tensor([[1, 2, 1], [2, -12, 2], [1, 2, 1.]]) / 8
        s.register_buffer('k', torch.stack([i, x, x.T, l]).repeat(C, 1, 1)[:, None]); s.register_buffer('w', place(), persistent=False); s.a = nn.Conv2d(C*4 + 24, H, 1); s.b = nn.Conv2d(H, C, 1, bias=False); nn.init.zeros_(s.b.weight)
    def forward(s, x):
        pre = F.max_pool2d(x[:, 1:2], 3, 1, 1) > .1
        d = s.b(F.relu(s.a(torch.cat([F.conv2d(x, s.k, padding=1, groups=C), s.w.expand(len(x), -1, -1, -1)], 1)))); x = x + d * (torch.rand_like(x[:, :1]) < .5)
        return x * (pre & (F.max_pool2d(x[:, 1:2], 3, 1, 1) > .1))  # channel 0 is ink, 1 is alive, the rest is what cells tell each other

def seed(n):
    x = torch.zeros(n, C, N, N, device=dev); x[:, 1:, SEED[0], SEED[1]] = 1; return x
def grid(): return torch.meshgrid(torch.arange(N, device=dev), torch.arange(N, device=dev), indexing='ij')
def cut(x):  # tear out a disc, or everything on one side of a line
    yy, xx = grid(); m = []
    for _ in range(len(x)):
        if np.random.rand() < .75: cy, cx, r = np.random.uniform(15, 112), np.random.uniform(15, 105), np.random.uniform(8, 30); m.append((yy - cy)**2 + (xx - cx)**2 > r*r)
        else: a, o = np.random.uniform(0, 6.283), np.random.uniform(0, 25); m.append((yy - 65)*np.sin(a) + (xx - 60)*np.cos(a) < o)
    return x * torch.stack(m)[:, None]
def soft(t, s):
    if s < .3: return t
    r = int(3*s) + 1; k = torch.exp(-torch.arange(-r, r+1, device=dev)**2 / (2*s*s)); k = k / k.sum(); n = t.shape[1]
    return F.conv2d(F.conv2d(t, k.view(1, 1, -1, 1).repeat(n, 1, 1, 1), padding=(r, 0), groups=n), k.view(1, 1, 1, -1).repeat(n, 1, 1, 1), padding=(0, r), groups=n)
def error(x, t, W):  # match every dot, and match the fine edges as well; the face counts more
    hi = lambda z: z - F.avg_pool2d(z, 5, 1, 2)
    return ((((x[:, :2] - t)**2).mean(1, keepdim=True) + (hi(x[:, :1]) - hi(t[:, :1]))**2) * W).mean((1, 2, 3))
@torch.no_grad()
def film(net, T, path):  # steps 30, 60, 100, 200; then a hole in the face, 25 steps later, 200 later; the goal
    s, fr = seed(1), []
    for k in range(401):
        if k in (30, 60, 100, 200): fr.append(s[0, 0].float().cpu().numpy())
        if k == 200: s[:, :, 45:75, 30:62] = 0
        if k in (201, 225, 400): fr.append(s[0, 0].float().cpu().numpy())
        with torch.autocast('cuda', torch.bfloat16): s = net(s)
    row = lambda z: np.concatenate(z, 1); im = np.concatenate([row(fr[:4]), row(fr[4:] + [T[0, 0].cpu().numpy()])], 0)
    Image.fromarray(((1 - np.clip(im, 0, 1)) * 255).astype('uint8')).resize((im.shape[1]*3, im.shape[0]*3), Image.NEAREST).save(path); return float(((torch.tensor(fr[3]) - T[0, 0].cpu())**2).mean()), float(((torch.tensor(fr[6]) - T[0, 0].cpu())**2).mean())

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('name'); p.add_argument('iters', type=int); p.add_argument('--hidden', type=int, default=192); p.add_argument('--school', type=int, default=800); p.add_argument('--resume'); p.add_argument('--lr', type=float, default=1e-3); p.add_argument('--batch', type=int, default=6); p.add_argument('--steps', type=int, nargs=2, default=[74, 110]); a = p.parse_args()
    torch.backends.cudnn.benchmark = True; T0 = torch.tensor(np.load(here / 'target.npy'), device=dev)[None]; yy, xx = grid(); DIST = torch.sqrt((yy - SEED[0])**2. + (xx - SEED[1])**2.)[None, None]; W = 1 + 2*torch.exp(-(((yy - 62)/26.)**2 + ((xx - 50)/24.)**2)**2)[None, None]
    net = CA(a.hidden).to(dev).to(memory_format=torch.channels_last)
    if a.resume: net.load_state_dict(torch.load(here / f'{a.resume}.pt')); a.school = 0
    opt = torch.optim.Adam(net.parameters(), a.lr, betas=(.9, .95)); good = copy.deepcopy(net.state_dict()); pool = seed(192); log, revived, scale, t0 = [], 0, 1., time.time()
    for it in range(a.iters):
        if it % 50 == 0: T = soft(T0, 0 if a.resume else max(0., 3.5 * (1 - it / (a.iters * .3))))
        early = it < a.school; f = it / max(1, a.school)
        for g in opt.param_groups: g['lr'] = a.lr * scale * min(1, (it + 1) / 100) * (1 if it < a.iters*.45 else .3 if it < a.iters*.8 else .1)
        if early:  # first lessons: a small patch around the dot, then wider and wider
            n = int(14 + 90 * f); x = seed(a.batch); goal = T * torch.sigmoid((.62 * n + 1 - DIST) / 1.5); fresh = a.batch
        else:
            n, goal, fresh = np.random.randint(*a.steps), T, 1; ix = np.random.choice(len(pool), a.batch, False); x = pool[ix]
            with torch.no_grad():
                o = error(x, T, W).argsort(descending=True); ix = ix[o.cpu().numpy()]; x = x[o]; x[:1] = seed(1); gone = (x[:, 1] > .1).sum((1, 2)) < 20; x[gone] = seed(int(gone.sum()))
                if it > a.iters * .3 or a.resume: x[-2:] = cut(x[-2:])
        x = x.to(memory_format=torch.channels_last)
        with torch.autocast('cuda', torch.bfloat16):
            for _ in range(n): x = net(x)
        x = x.float(); e = error(x, goal, W); l = e.mean() + .05 * (x.abs() - 1.5).clamp(min=0).mean(); alive = (x[:fresh, 1] > .1).sum((1, 2)).float().min().item()
        if alive < 1 or not torch.isfinite(l):  # a fresh dot died: go back to the last network that could grow, and tread more carefully
            net.load_state_dict(good); opt.state.clear(); scale = max(.4, scale * .9); revived += 1; continue
        opt.zero_grad(set_to_none=True); l.backward()
        for q in net.parameters(): q.grad /= q.grad.norm() + 1e-8
        if it % 20 == 0: good = copy.deepcopy(net.state_dict())
        opt.step(); log.append(l.item())
        if not early: pool[ix] = x.detach()
        elif it > a.school - 32: pool[(it % 32) * a.batch:(it % 32 + 1) * a.batch] = x.detach()
        if it % 200 == 199 or it == a.iters - 1:
            torch.save(net.state_dict(), here / f'{a.name}.pt'); g, h = film(net, T0, here / f'{a.name}.png'); print(it + 1, f'loss {np.mean(log[-100:]):.5f}  grown {g:.4f}  healed {h:.4f}  revived {revived}  {(time.time()-t0)/60:.1f} min', flush=True)
