"""Pack the trained networks for the page: export.py face_name weave_tag [weave_tag ...] (a later tag replaces the patterns it contains).
Writes weights.js beside index.html, and fixture.json here: a few exact steps of each, to prove the browser gives the same answer."""
import sys, json, base64, numpy as np, torch
from pathlib import Path
face, tags = sys.argv[1], sys.argv[2:]; sys.argv = sys.argv[:1]; here = Path(__file__).parent; sys.path.insert(0, str(here))
import learn as L, weave as V
torch.rand_like = lambda x: torch.zeros_like(x); torch.rand = lambda *s, **k: torch.zeros(*s)  # every cell updates, so the runs are exact
def pack(A, b, B):  # one row of texels per four hidden units: the inputs as mat4s, the bias, then 4 mat4 out (columns first)
    H, I = A.shape; A = np.concatenate([A[:, :64].reshape(H, 16, 4).transpose(0, 2, 1).reshape(H, 64), A[:, 64:]], 1)  # inputs by filter, then channel, then place
    W = np.stack([np.concatenate([A[h:h+4, p:p+4].T.ravel() for p in range(0, I, 4)] + [b[h:h+4]] + [B[o:o+4, h:h+4].T.ravel() for o in range(0, 16, 4)]) for h in range(0, H, 4)]).astype('<f2')
    return dict(H=H, I=I, params=int(A.size + b.size + B.size), data=base64.b64encode(W.tobytes()).decode())
half = lambda d: {k: v if k == 'k' else v.half().float() for k, v in d.items()}; out, fix = {}, {}
w = torch.load(here / f'{face}.pt', map_location='cpu'); n = lambda k: w[k].float().numpy()
out['face'] = pack(n('a.weight')[:, :, 0, 0], n('a.bias'), n('b.weight')[:, :, 0, 0]) | dict(N=L.N, seed=L.SEED)
net = L.CA(out['face']['H']); net.load_state_dict(half(w)); L.dev = 'cpu'; x = L.seed(1)
with torch.no_grad():
    for _ in range(12): x = net(x)
fix['face'] = [round(float(v), 4) for v in x[0, 0, 40:86, 36:82].ravel()]
for tag in tags:
    for name, d in torch.load(here / f'weave_{tag}.pt').items():
        out[name] = pack(d['a'].numpy(), d['c'].numpy()[:, 0], d['b'].numpy()); net = V.Weave(1)
        with torch.no_grad():
            for k in 'acb': getattr(net, k).copy_(d[k][None].half().float())
            x = torch.zeros(1, 1, 16, 40, 40); x[0, 0, :, 20, 20] = 1
            for _ in range(8): x = net(x)
        fix[name] = [round(float(v), 4) for v in x[0, 0, 0, 8:33, 8:33].ravel()]
(here.parent / 'weights.js').write_text('window.NETS=' + json.dumps(out), encoding='utf8'); (here / 'fixture.json').write_text(json.dumps(fix)); (here / 'target.json').write_text(json.dumps([round(float(v), 3) for v in np.load(here / 'target.npy')[0].ravel()]))
print({k: v['params'] for k, v in out.items()}, f"{(here.parent / 'weights.js').stat().st_size // 1024} KB")
