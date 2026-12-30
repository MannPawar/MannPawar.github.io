"""Train one small network per pattern so it grows from empty cells and re-forms when torn.
It is never shown where a dot goes, only whether its small patches look like the example's: patches at three scales are compared by their
sorted projections (a sliced Wasserstein distance), so no pretrained vision model is needed.
usage: weave.py iterations tag [name ...]"""
import sys, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
from PIL import Image
from patterns import ALL
here = Path(__file__).parent; dev = 'cuda'; C, H, S = 16, 96, 96

class Weave(nn.Module):
    """P separate networks, stacked so they train side by side. State is (P, B, C, S, S)."""
    def __init__(s, P):
        super().__init__()
        i = torch.tensor([[0, 0, 0], [0, 1., 0], [0, 0, 0]]); x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1.]]) / 8; l = torch.tensor([[1, 2, 1], [2, -12, 2], [1, 2, 1.]]) / 8
        s.register_buffer('k', torch.stack([i, x, x.T, l])[:, None]); s.a = nn.Parameter(torch.randn(P, H, C*4) * .07); s.c = nn.Parameter(torch.rand(P, H, 1) * .25 - .125); s.b = nn.Parameter(torch.zeros(P, C, H))
    def forward(s, x):
        P, B, _, h, w = x.shape; v = F.conv2d(F.pad(x.reshape(P*B*C, 1, h, w), (1, 1, 1, 1), 'circular'), s.k).view(P, B, C*4, h*w).transpose(1, 2).reshape(P, C*4, -1)
        d = torch.bmm(s.b, F.relu(torch.baddbmm(s.c, s.a, v))).view(P, C, B, h, w).transpose(1, 2); return x + d * (torch.rand(P, B, 1, h, w, device=x.device) < .5)
def views(z): return [z, F.avg_pool2d(z, 2), F.avg_pool2d(z, 4)]
def distance(x, t):
    l = 0
    for a, b, k in zip(views(x), views(t), (9, 9, 7)):
        w = torch.randn(96, 1, k, k, device=dev); w = w / w.flatten(1).norm(dim=1)[:, None, None, None]
        p = F.conv2d(a, w).transpose(0, 1).flatten(2).transpose(0, 1).sort(-1)[0]; q = F.conv2d(b, w)[0].flatten(1).sort(-1)[0]
        l = l + ((p - F.interpolate(q[None], p.shape[-1], mode='linear', align_corners=True))**2).mean()
    return l

if __name__ == '__main__':
    n, tag, names = int(sys.argv[1]), sys.argv[2], sys.argv[3:] or list(ALL); P = len(names); B = 3; torch.manual_seed(1); np.random.seed(1); torch.backends.cudnn.benchmark = True
    T = [torch.tensor(ALL[k]().astype('float32'), device=dev)[None, None] for k in names]; net = Weave(P).to(dev); opt = torch.optim.Adam(net.parameters(), 1e-3, betas=(.9, .95)); sch = torch.optim.lr_scheduler.MultiStepLR(opt, [int(n*.5), int(n*.8)], .3)
    pool = torch.zeros(P, 72, C, S, S, device=dev); yy, xx = torch.meshgrid(torch.arange(S, device=dev), torch.arange(S, device=dev), indexing='ij'); t0 = time.time()
    for it in range(n):
        ix = np.random.choice(72, B, False); x = pool[:, ix]
        if it % 2 == 0: x[:, 0] = 0
        r = np.random.uniform(8, 34); cy, cx = np.random.uniform(0, S, 2); x[:, 1] = x[:, 1] * ((yy - cy)**2 + (xx - cx)**2 > r*r)
        with torch.autocast('cuda', torch.bfloat16):
            for _ in range(np.random.randint(32, 66)): x = net(x)
        x = x.float(); each = torch.stack([distance(x[p, :, :1], T[p]) for p in range(P)]); ink = x[:, :, :1]; l = each.sum() + P * (.1 * (x.abs() - 1.5).clamp(min=0).mean() + .1 * (ink - ink.clamp(0, 1)).abs().mean()); opt.zero_grad(set_to_none=True); l.backward()
        for q in net.parameters(): q.grad /= q.grad.flatten(1).norm(dim=1)[:, None, None] + 1e-8
        opt.step(); sch.step(); pool[:, ix] = x.detach()
        if it % 200 == 199 or it == n - 1:
            torch.save({k: dict(a=net.a[p].detach().cpu(), c=net.c[p].detach().cpu(), b=net.b[p].detach().cpu()) for p, k in enumerate(names)}, here / f'weave_{tag}.pt')
            with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):  # 60 and 400 steps, torn, 80 later, 1500 later, and the example
                s = torch.zeros(P, 1, C, 128, 128, device=dev); fr = []
                for k in range(1, 1901):
                    s = net(s)
                    if k == 401: s[..., 35:90, 35:90] = 0
                    if k in (60, 400, 401, 481, 1900): fr.append(s[:, 0, 0].float().cpu().numpy())
            im = np.concatenate([np.concatenate([f[p] for f in fr] + [T[p][0, 0, :128, :128].cpu().numpy()], 1) for p in range(P)], 0); Image.fromarray(((1 - np.nan_to_num(im).clip(0, 1)) * 255).astype('uint8')).save(here / f'weave_{tag}.png')
            print(it + 1, ' '.join(f'{k}:{v:.4f}' for k, v in zip(names, each.tolist())), f'{(time.time()-t0)/60:.1f} min', flush=True)