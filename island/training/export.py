"""Fit a small read-out of position from the network's memory, measure each unit, and write what the page needs.
usage: export.py net.pt out_dir"""
import base64, json, numpy as np
from dream import *

net = Dream().cuda().eval(); net.load_state_dict(torch.load(sys.argv[1])); dst = sys.argv[2]; torch.manual_seed(3)
@torch.no_grad()
def seen(n): p = poses(n); return torch.cat([net.see(see(p[i:i + 1024], *SMALL)) for i in range(0, n, 1024)]), p
want = lambda p: torch.stack([p[:, 0] / 10, p[:, 1] / 10, p[:, 2].cos(), p[:, 2].sin()], -1)
tz, tp = seen(400000); hz, hp = seen(20000); tt = want(tp); where = nn.Sequential(nn.Linear(Z, 160), nn.ReLU(), nn.Linear(160, 4)).cuda(); opt = torch.optim.Adam(where.parameters(), 2e-3)
for i in range(6000):
    for g in opt.param_groups: g['lr'] = 2e-3 * (1 - i / 6000)
    j = torch.randint(len(tz), (2048,), device='cuda'); l = F.mse_loss(where(tz[j]), tt[j]); opt.zero_grad(); l.backward(); opt.step()
with torch.no_grad():
    e = (where(hz)[:, :2] - want(hp)[:, :2]).norm(dim=-1) * 10; print('position read from memory: middle error', round(e.median().item(), 2), 'worst tenth', round(e.quantile(.9).item(), 2), 'of an island 34 across')

    # numbers go out as whole bytes, with one scale for each output, in one file
    blob = bytearray()
    def put(a, kind): blob.extend(b'\0' * (-len(blob) % 4)); at = len(blob); blob.extend(a.astype(kind).tobytes()); return at
    def small(w): w = w.flatten(1); s = w.abs().amax(1).clamp(min=1e-9) / 127; q = (w / s[:, None]).round(); return q.cpu().numpy(), s.cpu().numpy(), q * s[:, None]
    def lin(m, exact=False):
        r = {'i': m.in_features, 'o': m.out_features, 'b': put(m.bias.cpu().numpy(), '<f4')}
        if exact: r['f'] = put(m.weight.cpu().numpy(), '<f4')
        else: q, s, back = small(m.weight); r.update(q=put(q, 'i1'), s=put(s, '<f4')); m.weight.copy_(back.view_as(m.weight))
        return r
    def conv(m, up, exact=False):
        if exact: return {'i': m.in_channels, 'o': m.out_channels, 'up': up, 'f': put(m.weight.cpu().numpy(), '<f4'), 'b': put(m.bias.cpu().numpy(), '<f4')}      # the last few layers are tiny, and rounding them blurs depth
        q, s, back = small(m.weight); m.weight.copy_(back.view_as(m.weight)); return {'i': m.in_channels, 'o': m.out_channels, 'up': up, 'q': put(q, 'i1'), 's': put(s, '<f4'), 'b': put(m.bias.cpu().numpy(), '<f4')}
    test = poses(384); print('before packing', check(net, test))
    spots = {'start': START}
    for k in PLACES:                                             # the nearest a visitor can come to it, looking at it
        (x, y), _, back = PLACES[k]; a = math.atan2(y, x); q = torch.tensor([(.72 * x, .72 * y, a) if k != 'blackhole' else view(k, 0)])
        for _ in range(4): q = walk(q, torch.zeros(1, 2))
        spots[k] = tuple(q[0].tolist()); spots[k + 'View'] = view(k)
    mem = {k: net.see(see(torch.tensor([v], device='cuda'), *SMALL)) for k, v in spots.items()}
    D = {'Z': Z, 'BASE': BASE, 'kinds': KINDS, 'g1': lin(net.g1, True), 'g2': lin(net.g2), 'g3': lin(net.g3, True), 'f0': lin(net.f0, True), 'm1': lin(net.m1), 'm2': lin(net.m2), 'fc': lin(net.fc), 'conv': [conv(c, u, i > 5) for i, (c, (_, u)) in enumerate(zip(net.up, UP))] + [conv(net.out, 1, True)], 'tilt': [lin(t) for t in net.tilt], 'w1': lin(where[0], True), 'w2': lin(where[2], True), 'mem': {k: put(v[0].cpu().numpy(), '<f4') for k, v in mem.items()}}
    print('after packing ', check(net, test)); D['params'] = sum(q.numel() for n_, q in net.named_parameters() if not n_.startswith('enc'))
    probe = lambda z: [round(v, 4) for v in net.draw(z)[0, :KN + 6].flatten()[::9973].tolist()]; D['probe'] = {k: probe(m) for k, m in mem.items()}; z = mem['start']
    for i in range(60): z = net.step(z, torch.tensor([[1., .5 if i < 30 else -.5]], device='cuda'))
    D['probe']['walk'] = probe(z); open(dst + '/dream.bin', 'wb').write(blob); open(dst + '/dream-weights.js', 'w').write('const DREAM=' + json.dumps(D, separators=(',', ':')) + ';'); print('MB', round(len(blob) / 1e6, 2), 'numbers', D['params'])

    # each of the 256 units: does place or direction explain when it is active? Nothing here is trained.
    U, Q = [], []
    for _ in range(12): z, p = seen(20000); p2 = scatter(20000, 'cuda'); z = torch.cat([net.see(see(p2[i:i + 1024], *SMALL)) for i in range(0, 20000, 1024)]); U.append(F.relu(net.f0(z))); Q.append(p2)
    U, Q = torch.cat(U), torch.cat(Q); G, H = 20, 24
    def explained(U, b, k):                    # share of a unit's ups and downs that the bin alone accounts for, corrected for chance
        c = torch.zeros(k, device='cuda').index_add_(0, b, torch.ones(len(b), device='cuda')); s = torch.zeros(k, U.shape[1], device='cuda').index_add_(0, b, U); mean = s / c.clamp(min=1)[:, None]
        tot = ((U - U.mean(0)) ** 2).sum(0).clamp(min=1e-9); within = ((U - mean[b]) ** 2).sum(0); return (1 - (within / (len(U) - (c > 0).sum())) / (tot / (len(U) - 1))).clamp(min=0), mean, c
    xy = ((Q[:, :2] / (COURT + 1) + 1) / 2 * G).long().clamp(0, G - 1); pb = xy[:, 1] * G + xy[:, 0]; hb = (Q[:, 2] / (2 * math.pi) * H).long().clamp(0, H - 1)
    place, pm, pc = explained(U, pb, G * G); head, hm, _ = explained(U, hb, H); awake = U.amax(0) > 1e-3; chance, _, _ = explained(U.roll(len(U) // 3, 0), pb, G * G); field = ((pm > pm.amax(0) * .5) & (pc[:, None] > 0)).sum(0) / (pc > 0).sum()
    kind = torch.where(~awake, 3, torch.where((place > .35) & (place > head) & (field < .25), 0, torch.where((head > .35) & (head > place), 1, 2)))
    print('units awake', int(awake.sum()), '| place', int((kind == 0).sum()), '| direction', int((kind == 1).sum()), '| mix', int((kind == 2).sum()), '| best place', round(place.max().item(), 2), 'best direction', round(head.max().item(), 2), 'chance', round(chance.max().item(), 3))
    top = U[::4].kthvalue(int(len(U[::4]) * .995), 0).values.clamp(min=1e-3); maps = (pm / pm.amax(0).clamp(min=1e-6) * 254 + 1).clamp(1, 255); maps[pc == 0] = 0; heads = hm / hm.amax(0).clamp(min=1e-6) * 255
    order = torch.argsort(kind * 10 - torch.where(kind == 1, head, place)); b8 = lambda t: base64.b64encode(t.round().byte().cpu().numpy().tobytes()).decode(); r2 = lambda t: [round(v, 3) for v in t[order].tolist()]
    open(dst + '/dream-units.js', 'w').write('const UNITS=' + json.dumps({'G': G, 'D': H, 'R': COURT + 1, 'order': order.tolist(), 'kind': kind[order].tolist(), 'place': r2(place), 'head': r2(head), 'top': r2(top), 'maps': b8(maps[:, order].T), 'heads': b8(heads[:, order].T)}, separators=(',', ':')) + ';')