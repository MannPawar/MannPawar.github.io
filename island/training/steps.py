"""Second stage: practise walking inside the memory, without drawing anything.
Fresh walks are looked at once, turned into memories, and then walked again and again from memory alone.
usage: steps.py net.pt out.pt minutes [walks]"""
from dream import *
from record import wander

torch.set_float32_matmul_precision('high'); src, out, minutes, N = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 6000
torch.manual_seed(1); net = Dream().cuda().eval(); old = torch.load(src); net.load_state_dict({**net.state_dict(), **{k: v for k, v in old.items() if v.shape == net.state_dict()[k].shape}}); L = 256      # a new size of walking half starts from nothing

@torch.no_grad()
def walks(n, seed):
    torch.manual_seed(seed); E, A, P = [], [], []
    for i in range(0, n, 500):
        p, a = wander(min(500, n - i), L - 1, near=True if i // 500 % 2 else None); q = p.reshape(-1, 3); E.append(torch.cat([net.see(see(q[j:j + 1024], *SMALL)) for j in range(0, len(q), 1024)]).view(len(p), L, Z)); A.append(a); P.append(p)
    return torch.cat(E), torch.cat(A), torch.cat(P)
HE, HA, HP = walks(1000, 99); E, A, _ = walks(N, 5); print('memories', tuple(E.shape), 'one step apart', round(F.mse_loss(E[:, 1:], E[:, :-1]).item(), 4), 'unrelated', round(F.mse_loss(E, E[torch.randperm(N)]).item(), 3), flush=True)

@torch.no_grad()
def test():
    z = HE[:, 0]; r = {}
    for t in range(L - 1):
        if t in (1, 16, 64, 128, 254): r[t] = round(F.mse_loss(z, HE[:, t]).item(), 4)
        z = net.step(z, HA[:, t])
    return r

ps = [p for n, p in net.named_parameters() if n[:2] in ('g1', 'g2', 'g3')]; opt = torch.optim.AdamW(ps, 1e-3, weight_decay=1e-5, betas=(.9, .98), fused=True); B = 1024; t0 = time.time(); it = s = skipped = 0; mild = 1.; usual = 1e9; norms = []
score = lambda r: r[16] + r[64] + r[128] + r[254]; best = test(); keep = copy.deepcopy(net.state_dict()); print('before', best, flush=True); fresh = 6
while True:
    f = (time.time() - t0) / 60 / minutes
    if f >= 1: break
    for g in opt.param_groups: g['lr'] = 1.5e-3 * mild * min(1, (it + 1) / 200) * (.01 + .99 * .5 * (1 + math.cos(math.pi * f)))
    T = int(min(64, 4 + 90 * f)); i = torch.randint(N, (B,), device='cuda'); j = torch.randint(0, L - 1 - T, (B,), device='cuda'); z = E[i, j]; z = hold(z + .05 * torch.randn_like(z)).requires_grad_(); loss = 0
    for t in range(T):
        z = net.step(z, A[i, j + t]); z.register_hook(lambda g: g * .96)      # blame fades with distance, which keeps long walks from blowing up
        loss = loss + F.smooth_l1_loss(z, E[i, j + t + 1], beta=.3)
    loss = loss / T; opt.zero_grad(set_to_none=True); loss.backward(); n = nn.utils.clip_grad_norm_(ps, .5).item(); it += 1
    if not math.isfinite(n) or n > 8 * usual: skipped += 1; continue
    norms = norms[-199:] + [n]; usual = sorted(norms)[len(norms) // 2] if len(norms) > 50 else 1e9; opt.step(); s += loss.item()
    if it % 400 == 0:
        r = test(); print(it, f'{(time.time()-t0)/60:.1f}min T{T} {s/400:.4f} skipped {skipped}', r, flush=True); s = 0
        if score(r) < score(best): best = r; keep = copy.deepcopy(net.state_dict()); torch.save(keep, out)
        elif score(r) > 2.5 * score(best): net.load_state_dict(keep); mild *= .6; opt.state.clear(); print('   went wrong, back to the best', flush=True)
net.load_state_dict(keep); torch.save(keep, out); print('memory', test(), flush=True)
with torch.no_grad():
    z = HE[:200, 0]
    for t in range(255):
        if t in (0, 16, 64, 128, 254): print('views after', t, check(net, HP[:200, t], z), flush=True)
        z = net.step(z, HA[:200, t])