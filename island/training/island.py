"""The real island, used only to teach the network. The page never runs this.

A pose is (x, y, heading). render(poses) returns how much ink each dot carries, 0 to 1.
Eight landmarks stand in a ring, one for each project, each facing the middle.
"""
import math
import torch
import torch.nn.functional as F

W, H, FOV, EYE, R = 160, 96, 78, 1.7, 17.0
MOVE, TURN = 0.2, math.radians(3.3)          # the most one step can do
STATION, KING = (0.0, 12.0), (-9.0, -5.0)
HALF = (5.2, 2.0)                             # half the station's width and depth
# where each landmark stands, how close one can get, how far back to stand to see it
PLACES = {'station': ((0., 12.), None, 13.), 'king': ((-9., -5.), 2.7, 11.3), 'scanner': ((10., 7.2), 3.7, 9.2), 'books': ((12., -.5), 3.3, 8.6), 'joystick': ((9.8, -8.), 3.2, 9.2),
          'chair': ((3.5, -13.3), 2.8, 9.2), 'lighthouse': ((-4.5, -13.), 2.4, 11.), 'hive': ((-11., 4.), 3.2, 8.6)}
# The things Mann loves. Their shapes live in fast.py; here they only need a place to stand.
GLYPH = (36, 28, '78 62 51 50 50 50 50 50 50 50 50 50 50 50 50 50 50 50 50 50 50 50 50 50 50 50 50 50 50 50 50 50 50 52 62 78 61 42 28 25 25 25 25 25 25 25 25 25 25 25 25 25 25 25 25 25 25 25 25 25 25 25 25 25 25 25 25 25 25 28 43 62 51 28 5 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 6 29 52 50 25 -3 -26 -32 -32 -32 -32 -32 -32 -32 -32 -32 -32 -32 -32 -32 -32 -32 -32 -32 -32 -32 -32 -32 -32 -32 -32 -32 -32 -32 -32 -25 -2 26 51 50 25 -4 -31 -47 -48 -48 -48 -48 -48 -48 -48 -48 -48 -48 -48 -48 -48 -48 -48 -48 -50 -55 -58 -54 -49 -48 -48 -48 -48 -48 -47 -30 -3 26 51 50 25 -3 -23 -28 -28 -28 -28 -28 -28 -28 -28 -28 -28 -28 -28 -28 -28 -28 -28 -28 -32 -49 -63 -47 -31 -28 -28 -28 -28 -28 -28 -23 -2 26 51 52 29 8 1 1 1 1 1 1 1 0 0 0 0 1 1 1 1 1 1 -1 -14 -40 -57 -37 -12 0 1 1 1 1 1 1 9 30 53 64 45 32 29 29 29 28 25 19 12 7 4 4 6 11 18 24 27 27 23 12 -11 -39 -56 -36 -8 15 24 28 29 29 29 29 32 46 65 83 67 58 57 54 46 33 17 2 -10 -18 -22 -23 -19 -11 0 13 27 27 12 -3 -19 -42 -58 -39 -16 0 14 31 45 54 57 57 58 68 83 104 92 84 73 55 34 14 -5 -22 -36 -44 -46 -46 -43 -37 -25 -11 5 7 -11 -27 -40 -52 -59 -50 -37 -24 -8 11 31 52 71 82 86 93 105 126 110 89 64 40 17 -5 -26 -44 -50 -44 -36 -34 -37 -42 -43 -33 -17 -14 -31 -46 -47 -41 -38 -41 -47 -45 -28 -8 14 37 61 85 104 117 128 129 105 79 53 27 2 -22 -44 -52 -36 -20 -10 -7 -11 -20 -32 -42 -39 -38 -48 -43 -27 -14 -10 -15 -29 -47 -46 -25 -1 23 49 75 101 126 146 122 98 71 44 17 -9 -35 -54 -43 -19 2 17 21 16 6 -9 -27 -46 -57 -48 -27 -5 11 18 9 -11 -36 -53 -39 -13 13 40 66 93 120 145 117 93 65 38 10 -17 -44 -55 -33 -7 19 40 49 42 27 8 -15 -41 -54 -35 -11 12 34 43 26 0 -27 -52 -48 -21 6 33 61 88 116 141 115 90 62 35 7 -21 -48 -53 -28 0 28 54 67 50 27 2 -23 -46 -45 -22 3 27 51 57 33 5 -23 -50 -51 -25 3 31 59 87 114 140 115 90 62 34 6 -22 -49 -53 -27 1 29 56 61 39 15 -11 -36 -50 -34 -9 16 41 63 59 32 5 -23 -50 -51 -25 3 31 59 87 115 140 117 92 64 37 9 -19 -45 -54 -30 -3 23 46 46 25 1 -23 -47 -46 -22 3 26 46 55 47 25 -1 -28 -52 -46 -20 7 35 62 89 117 142 121 96 69 42 15 -11 -37 -54 -39 -14 9 24 23 8 -13 -37 -55 -47 -23 -3 14 25 29 24 9 -13 -37 -53 -37 -11 15 41 68 95 122 146 127 103 77 51 25 -1 -25 -47 -49 -30 -12 -3 -3 -14 -31 -47 -46 -43 -39 -25 -11 -1 2 -3 -13 -30 -48 -45 -23 1 26 51 76 103 129 153 136 112 87 62 37 13 -10 -31 -48 -47 -37 -31 -31 -38 -46 -40 -23 -21 -36 -42 -36 -29 -27 -30 -38 -47 -45 -28 -7 15 39 63 88 113 138 162 146 124 99 75 52 30 9 -11 -29 -42 -48 -49 -49 -47 -38 -21 -2 1 -16 -32 -43 -47 -48 -49 -48 -40 -26 -8 12 32 54 77 101 125 150 172 159 137 113 91 69 48 29 11 -5 -18 -26 -30 -30 -25 -15 1 18 22 7 -8 -21 -29 -33 -32 -26 -16 -3 14 32 51 72 93 115 139 163 185 173 152 130 108 88 68 50 33 20 9 1 -2 -2 2 11 24 40 44 30 17 6 -2 -5 -4 1 10 22 36 53 71 91 111 132 154 177 198 189 169 147 127 107 89 72 57 45 35 29 26 26 29 36 48 62 67 54 42 32 26 23 24 28 36 47 60 75 92 110 130 150 171 193 213 206 186 166 147 128 111 95 82 71 62 56 54 54 56 63 73 86 90 79 67 59 53 51 52 56 62 72 84 98 114 131 150 169 189 210 230 224 205 186 167 150 134 119 107 97 89 84 81 81 84 90 98 110 115 104 93 86 81 79 80 83 89 98 109 122 136 152 170 189 209 229 247 243 225 206 189 172 157 144 132 123 116 111 109 109 111 116 124 135 139 129 120 113 108 107 107 110 116 124 134 146 160 175 191 209 228 248 266 261 244 226 209 193 179 167 156 147 141 136 134 134 136 141 148 158 162 153 144 138 133 132 132 135 141 148 157 169 181 196 212 228 247 266 284')      # the Marathi letter as distances to its edge, in thousandths of its width
OWN = {'letter': ((-14.2, -.9), 2.4, 7.6), 'stones': ((-11.2, -11.2), 3.5, 8.4), 'gramophone': ((-10., 10.9), 2.9, 7.6), 'poems': ((8.7, -13.), 2.6, 7.4), 'blackhole': ((18.35, 26.2), None, 27.)}
PLACES.update(OWN)
TREES = [(14.9, -4.4, 1.35, 4.8), (14.7, 3.5, 1.3, 4.4), (-.4, -15.3, 1.35, 4.6)]
SUN = torch.tensor([.55, -.62, .56]); SUN = SUN / SUN.norm()
# the king's outline: height, radius
OUTLINE = [(0, 1.7), (.45, 1.7), (.55, 1.35), (.95, 1.3), (1.1, .95), (2.2, .62), (4.1, .5), (4.3, .95), (4.55, .95), (4.7, .62), (5.8, 1.25), (6.1, 1.1), (6.3, .4), (6.5, .0)]


def interp(x, table):
    h = torch.tensor([t[0] for t in table], device=x.device, dtype=x.dtype)
    r = torch.tensor([t[1] for t in table], device=x.device, dtype=x.dtype)
    i = torch.searchsorted(h, x.contiguous()).clamp(1, len(table) - 1)
    t = ((x - h[i - 1]) / (h[i] - h[i - 1])).clamp(0, 1)
    return r[i - 1] + (r[i] - r[i - 1]) * t


def box(p, c, b):
    q = (p - p.new_tensor(c)).abs() - p.new_tensor(b)
    return q.clamp(min=0).norm(dim=-1) + q.amax(-1).clamp(max=0)


def tube(p, c, r, h):                         # an upright cylinder standing at c
    return torch.maximum(torch.hypot(p[:, 0] - c[0], p[:, 1] - c[1]) - r, (p[:, 2] - c[2] - h / 2).abs() - h / 2)


def least(*d):
    m = d[0]
    for q in d[1:]: m = torch.minimum(m, q)
    return m


# Every shape is given in its own frame: x to the side, -y towards the middle of the island, z up.
# Each has a second function saying how dark its material is: 1 solid ink, below 0 left pale, otherwise shaded.
def station(p):
    d = least(box(p, (0, 0, 1.9), (5.2, 2, 1.9)), box(p, (0, 0, 2.5), (2.6, 2.1, 2.5)), box(p, (0, 0, 3.85), (5.4, 2.2, .14)))
    for x, w, h in ((0, 1.25, 2.6), (-3.9, .72, 1.9), (3.9, .72, 1.9)):   # arches cut into the front
        a = torch.maximum((p[:, 0] - x).abs() - w, p[:, 2] - h)
        a = torch.minimum(a, torch.hypot(p[:, 0] - x, p[:, 2] - h) - w)
        d = torch.maximum(d, -torch.maximum(a, p[:, 1] + 1.2))
    return torch.minimum(d, torch.maximum(torch.hypot(p[:, 0], p[:, 2] - 6.5) - 1.55, p[:, 1].abs() - .5))


def station_ink(q, n):
    deep = (q[:, 1] > -1.6) & (q[:, 1] < -1.1) & (n[:, 1] < -.5) & (q[:, 2] < 4); face = (q[:, 1] < -.45) & (q[:, 2] > 5.02) & (n[:, 1] < -.7); r = torch.hypot(q[:, 0], q[:, 2] - 6.5)
    hands = ((q[:, 0].abs() < .17) & (q[:, 2] > 6.33) & (q[:, 2] < 7.6)) | (((q[:, 2] - 6.5).abs() < .17) & (q[:, 0] > 0) & (q[:, 0] < .9))
    return torch.where(deep, 1., torch.where(face, torch.where((r > 1.27) | hands, 1., -1.), 0.))


def king(p):
    rho = torch.hypot(p[:, 0], p[:, 1]); d = torch.maximum((rho - interp(p[:, 2].clamp(0, 6.5), OUTLINE)) * .62, p[:, 2] - 6.5)
    return least(d, box(p, (0, 0, 7.15), (.24, .2, .85)), box(p, (0, 0, 7.3), (.72, .2, .24)))


def person(p):                                # someone lying on the bed, on their way in
    y = p[:, 1] - p[:, 1].clamp(-2.7, -.9); return torch.sqrt((p[:, 0] / 1.35) ** 2 + y ** 2 + (p[:, 2] - 2.45) ** 2) * .8 - .33


def scanner(p):                               # an MRI scanner: a thick ring with a bed sliding into it
    r = torch.hypot(p[:, 0], p[:, 2] - 2.8); ring = torch.maximum(torch.maximum(r - 2.7, 1.3 - r), p[:, 1].abs() - .95)
    return least(ring, box(p, (0, 0, .3), (2.1, 1.2, .3)), box(p, (0, -1.2, 2.0), (.72, 2.3, .16)), box(p, (0, -2.7, .95), (.4, .4, .95)), person(p))


def scanner_ink(q, n):
    r = torch.hypot(q[:, 0], q[:, 2] - 2.8); on = q[:, 1].abs() < .97
    return torch.where(on & (r < 1.36) & (n[:, 1].abs() < .7) & (q[:, 2] > 2.2), .95, torch.where((n[:, 1] < -.7) & (r > 1.3) & (r < 1.62), 1., torch.where((q[:, 1] < -1) & (q[:, 2] > 1.8) & (q[:, 2] < 2.2), 1., 0.)))


SKEP = [(0, 2.15), (1.4, 2.35), (2.8, 2.05), (3.9, 1.45), (4.7, .75), (5.2, .0)]
def hive(p):                                  # a woven beehive with a door
    rho = torch.hypot(p[:, 0], p[:, 1]); return torch.maximum((rho - interp(p[:, 2].clamp(0, 5.2), SKEP) - .16 * (torch.sin(p[:, 2] * math.pi / .7)).abs()) * .5, p[:, 2] - 5.25)


def hive_ink(q, n):
    door = (q[:, 1] < 0) & (torch.hypot(q[:, 0], (q[:, 2] - .3)) < .85); return torch.where(door, 1., torch.where(torch.sin(q[:, 2] * math.pi / .7).abs() < .3, .95, .1))


def chair(p):                                 # an empty waiting-room chair
    legs = box(torch.stack([p[:, 0].abs(), p[:, 1].abs(), p[:, 2]], -1), (1.4, 1.2, 1.1), (.27, .27, 1.1)); posts = box(torch.stack([p[:, 0].abs(), p[:, 1], p[:, 2]], -1), (1.4, 1.27, 3.9), (.26, .2, 2.))
    return least(legs, posts, box(p, (0, 0, 2.35), (1.67, 1.47, .28)), box(p, (0, 1.27, 5.1), (1.6, .16, .85)))


def joystick(p):
    a, b = p.new_tensor([0, 0, 1.2]), p.new_tensor([1.0, 0, 4.7]); k = ((p - a) @ (b - a) / ((b - a) @ (b - a))).clamp(0, 1); stick = (p - a - k[:, None] * (b - a)).norm(dim=-1) - .3
    return least(stick, (p - p.new_tensor([1.12, 0, 5.1])).norm(dim=-1) - 1.05, box(p, (0, 0, .7), (2.2, 2.2, .7)), tube(p, (0, 0, 1.2), .95, .6), tube(p, (-1.35, -1.35, 1.3), .48, .4), tube(p, (1.35, -1.35, 1.3), .48, .4))


def joystick_ink(q, n):
    return torch.where(q[:, 2] > 4.02, .85, torch.where(q[:, 2] > 1.42, torch.where(torch.hypot(q[:, 0], q[:, 1]) > 1.2, 1., .4), .0))


def books(p):                                 # three books and a graduation cap
    c = math.sqrt(.5); t = torch.stack([(p[:, 0] + p[:, 1]) * c, (p[:, 1] - p[:, 0]) * c, p[:, 2]], -1)
    return least(box(p, (0, 0, .55), (2.5, 1.75, .55)), box(p, (.25, .1, 1.6), (2.15, 1.5, .5)), box(p, (-.15, 0, 2.55), (1.9, 1.4, .45)), tube(p, (0, 0, 3.), 1.0, .9), box(t, (0, 0, 4.0), (1.6, 1.6, .11)), box(p, (.95, -1.2, 3.55), (.1, .1, .5)))


def books_ink(q, n):
    z = q[:, 2]; edge = (n[:, 1] < -.7) | (n[:, 0].abs() > .7); band = lambda a, b: (z > a) & (z < b) & edge
    pages = band(.18, .92) | band(1.24, 1.96) | band(2.24, 2.86); return torch.where(z > 3.02, .95, torch.where(pages, torch.where(torch.sin(z * 2 * math.pi / .37) > .2, .1, -1.), .9))


TOWER = [(0, 1.7), (.4, 1.5), (5.2, .95), (5.3, 1.4), (5.55, 1.4), (5.6, .75), (6.7, .75), (6.75, 1.1), (7.7, .0)]
def lighthouse(p):
    return torch.maximum((torch.hypot(p[:, 0], p[:, 1]) - interp(p[:, 2].clamp(0, 7.7), TOWER)) * .55, p[:, 2] - 7.7)


def lighthouse_ink(q, n):
    z = q[:, 2]; return torch.where(z > 6.72, .95, torch.where(z > 5.58, torch.where(torch.sin(torch.atan2(q[:, 1], q[:, 0]) * 6) > .8, 1., -1.), torch.where(z > 5.2, .95, torch.where((z / 1.04).floor() % 2 == 1, 1., -1.))))

def slab(o, d, lo, hi):
    inv = 1 / torch.where(d.abs() < 1e-6, torch.full_like(d, 1e-6), d)
    a, b = (o.new_tensor(lo) - o) * inv, (o.new_tensor(hi) - o) * inv
    return torch.minimum(a, b).amax(-1).clamp(min=0), torch.maximum(a, b).amin(-1)


flat = lambda v: lambda q, n: torch.full_like(q[:, 0], v)
SHAPES = [('station', station, station_ink, (-5.7, -2.3, 0), (5.7, 2.3, 8.1)), ('king', king, flat(.35), (-1.8, -1.8, 0), (1.8, 1.8, 8.05)), ('scanner', scanner, scanner_ink, (-2.75, -3.55, 0), (2.75, 1.25, 5.55)),
          ('hive', hive, hive_ink, (-2.55, -2.55, 0), (2.55, 2.55, 5.3)), ('chair', chair, flat(.7), (-1.7, -1.5, 0), (1.7, 1.5, 6.15)), ('joystick', joystick, joystick_ink, (-2.25, -2.25, 0), (2.25, 2.25, 6.2)),
          ('books', books, books_ink, (-2.55, -2.35, 0), (2.55, 2.35, 4.15)), ('lighthouse', lighthouse, lighthouse_ink, (-1.8, -1.8, 0), (1.8, 1.8, 7.75))]
TWIST = {'gramophone': .35, 'scanner': .62, 'chair': .6, 'joystick': .5, 'books': .45}   # three-quarter views show what a thing is
def facing(name):                             # turned so that its front looks at the middle of the island
    (x, y), _, _ = PLACES[name]; return {'king': -.55, 'hive': math.atan2(y, x) - math.pi / 2, 'station': 0.}.get(name, math.atan2(y, x) - math.pi / 2 + TWIST.get(name, 0.))


def view(name, side=.2):
    """Where to stand to see a landmark well, a little to the left of the middle of the picture."""
    (x, y), _, back = PLACES[name]; a = math.atan2(y, x); L = math.hypot(x, y) - back; return (L * math.cos(a), L * math.sin(a), a - side)

def trace(o, d, steps=56):
    """Nearest solid thing along each ray: distance, normal, how dark its material is."""
    t = torch.full((len(o),), 1e9, device=o.device); n = torch.zeros_like(o); m = torch.zeros_like(t)
    for name, sdf, ink, lo, hi in SHAPES:
        (cx, cy), _, _ = PLACES[name]; f = facing(name); c, s_ = math.cos(f), math.sin(f); M = o.new_tensor([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])   # world = M @ own frame
        ol, dl = (o - o.new_tensor([cx, cy, 0.])) @ M, d @ M; a, b = slab(ol, dl, lo, hi); i = ((b > a) & (a < t)).nonzero()[:, 0]
        if not len(i): continue
        oi, di, s, e = ol[i], dl[i], a[i] + 1e-3, b[i]; g = None
        live = torch.arange(len(s), device=o.device); g = torch.ones_like(s)
        for j in range(steps):                                            # rays that have arrived or missed drop out as we go
            q = sdf(oi[live] + di[live] * s[live, None]); g[live] = q; s[live] = s[live] + q * (s[live] < e[live])
            if j % 4 == 3:
                live = live[(q > .002) & (s[live] < e[live])]
                if not len(live): break
        hit = (g < .03) & (s < e); i, s = i[hit], s[hit]
        if not len(i): continue
        p = ol[i] + dl[i] * s[:, None]; k = .02 * torch.tensor([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1.]], device=o.device)
        nn = F.normalize(sum(k[j] * sdf(p + k[j])[:, None] for j in range(4)), dim=-1)
        near = s < t[i]; i, s, nn, p = i[near], s[near], nn[near], p[near]
        t[i], n[i], m[i] = s, nn @ M.T, ink(p, nn)
    for x, y, r, h in TREES:                                              # trees are stretched spheres
        c, s = o.new_tensor([x, y, h * .64]), o.new_tensor([r, r, h * .36])
        oo, dd = (o - c) / s, d / s; A, B, C = (dd * dd).sum(-1), (oo * dd).sum(-1), (oo * oo).sum(-1) - 1
        q = B * B - A * C; s1 = (-B - q.clamp(min=0).sqrt()) / A; i = ((q > 0) & (s1 > 0) & (s1 < t)).nonzero()[:, 0]
        t[i] = s1[i]; n[i] = F.normalize((o[i] + d[i] * s1[i, None] - c) / s ** 2, dim=-1); m[i] = .5
        X, Y = o[:, 0] - x, o[:, 1] - y; A = (d[:, 0] ** 2 + d[:, 1] ** 2).clamp(min=1e-9); B = X * d[:, 0] + Y * d[:, 1]; q = B * B - A * (X * X + Y * Y - .0625); s1 = (-B - q.clamp(min=0).sqrt()) / A; z = o[:, 2] + d[:, 2] * s1   # and a trunk
        i = ((q > 0) & (s1 > 0) & (s1 < t) & (z > 0) & (z < h * .4)).nonzero()[:, 0]; t[i] = s1[i]; n[i] = torch.stack([(X[i] + d[i, 0] * s1[i]) / .25, (Y[i] + d[i, 1] * s1[i]) / .25, torch.zeros_like(s1[i])], -1); m[i] = 1.
    return t, n, m


_shade = {}
def ground_shadow(dev):
    if dev not in _shade:
        n = 768; g = (torch.arange(n, device=dev) + .5) / n * 40 - 20; y, x = torch.meshgrid(g, g, indexing='ij')
        o = torch.stack([x, y, torch.full_like(x, .02)], -1).view(-1, 3); t, _, _ = trace(o, SUN.to(dev).expand_as(o))
        s = (t < 1e8).float().view(1, 1, n, n); _shade[dev] = F.avg_pool2d(s, 5, 1, 2)
    return _shade[dev]


def render(pose, ss=2):
    dev, B, w, h = pose.device, len(pose), W * ss, H * ss
    f = 1 / math.tan(math.radians(FOV) / 2)
    u = ((torch.arange(w, device=dev) + .5) / w * 2 - 1) / f; v = (.10 - ((torch.arange(h, device=dev) + .5) / h * 2 - 1) * H / W / f) # looking very slightly up
    v, u = torch.meshgrid(v, u, indexing='ij'); u, v = u.reshape(-1), v.reshape(-1)
    c, s = pose[:, 2].cos()[:, None], pose[:, 2].sin()[:, None]
    d = F.normalize(torch.stack([c * 1 + s * u, s * 1 - c * u, v.expand(B, -1)], -1), dim=-1).view(-1, 3)
    o = torch.cat([pose[:, :2], torch.full((B, 1), EYE, device=dev)], 1)[:, None].expand(B, w * h, 3).reshape(-1, 3)
    t, n, m = trace(o, d); ink = torch.zeros(len(o), device=dev)
    az = torch.atan2(d[:, 1], d[:, 0]); el = d[:, 2]                      # sky: a sun, and hills far away on one side
    hills = .07 + .05 * torch.sin(az * 3 + 1) + .03 * torch.sin(az * 7 + 2); ink = torch.where((el > 0) & (el < hills * (torch.cos(az - 2.6) + .35).clamp(0, 1) * 1.5), .15, ink)
    sun = torch.tensor([math.cos(-1.02) * .93, math.sin(-1.02) * .93, .37], device=dev); ink = torch.where((d @ sun) > .9915, .62, ink)
    tg = torch.where(el < -1e-4, -EYE / el.clamp(max=-1e-4), torch.full_like(el, 1e9)); g = o + d * tg.clamp(max=1e5)[:, None]; r = g[:, :2].norm(dim=-1)
    land = .07 + .09 * (torch.sin(r * 2.4) > .55) ; land = torch.where(r > R + .4, .38, land)
    for name, ((ax, ay), _, _) in PLACES.items():                         # paths from the middle to each landmark
        if name == 'station': ay -= 2
        L = math.hypot(ax, ay); along = (g[:, 0] * ax + g[:, 1] * ay) / L; off = (g[:, 0] * ay - g[:, 1] * ax).abs() / L
        land = torch.where((along > 0) & (along < L) & (off < .85), .0, land)
    sh = F.grid_sample(ground_shadow(dev), (g[:, :2] / 20).clamp(-2, 2).view(1, 1, -1, 2), align_corners=False).view(-1); land = land + sh * .42
    wave = .30 + .16 * torch.sin(torch.log(r.clamp(1, 1e4)) * 26); sea = wave * torch.exp(-(tg - 30).clamp(min=0) / 160) + .16
    ink = torch.where(tg < 1e8, torch.where(r > R + 1.1, sea, land), ink)
    lit = (n * SUN.to(dev)).sum(-1).clamp(min=0); solid = .04 + .62 * (1 - lit) + .3 * m.clamp(min=0); solid = torch.where(m >= 1, .98, torch.where(m < 0, .04, solid)); solid = solid * torch.exp(-t.clamp(max=1e3) / 140)
    ink = torch.where(t < torch.minimum(tg, torch.full_like(tg, 1e8)), solid, ink).clamp(0, 1)
    return F.avg_pool2d(ink.view(B, 1, h, w), ss)[:, 0]


# Visitors stay in the open middle of the island, far enough from each thing to see what it is.
COURT, APART = 9.5, {'king': 3.8, 'scanner': 4.8, 'books': 4.6, 'joystick': 4.6, 'chair': 4.6, 'lighthouse': 4.6, 'hive': 4.5}
def walk(pose, act):
    """One step. act is (forward, turn right), each from -1 to 1."""
    th = pose[:, 2] - act[:, 1] * TURN; x = pose[:, 0] + act[:, 0] * MOVE * th.cos(); y = pose[:, 1] + act[:, 0] * MOVE * th.sin()
    dx, dy = x - STATION[0], y - STATION[1]; a, b = HALF[0] + 3., HALF[1] + 3. # slide along solid things
    px, py = a - dx.abs(), b - dy.abs(); inside = (px > 0) & (py > 0)
    x = torch.where(inside & (px < py), STATION[0] + torch.sign(dx) * a, x); y = torch.where(inside & (px >= py), STATION[1] + torch.sign(dy) * b, y)
    for cx, cy, r in [(*PLACES[k][0], r) for k, r in APART.items()]:
        e = torch.hypot(x - cx, y - cy).clamp(min=1e-4); k = (r / e).clamp(min=1); x, y = cx + (x - cx) * k, cy + (y - cy) * k
    k = (COURT / torch.hypot(x, y).clamp(min=1e-4)).clamp(max=1); return torch.stack([x * k, y * k, torch.remainder(th, 2 * math.pi)], -1)


def scatter(n, dev):
    r = COURT * torch.rand(n, device=dev).sqrt(); a = torch.rand(n, device=dev) * 2 * math.pi; p = torch.stack([r * a.cos(), r * a.sin(), torch.rand(n, device=dev) * 2 * math.pi], -1)
    return walk(p, torch.zeros(n, 2, device=dev))


START = (2.5, -8.0, math.radians(112))


def dots(img, cell=5):
    """How the page shows it: burgundy dots on pale gray."""
    from PIL import Image, ImageDraw
    k = 3; im = Image.new('RGB', (W * cell * k, H * cell * k), '#e2e2e2'); dr = ImageDraw.Draw(im)
    for y in range(H):
        for x in range(W):
            r = math.sqrt(max(0, float(img[y, x]))) * .6 * cell * k
            if r > .12 * cell * k: dr.ellipse([(x + .5) * cell * k - r, (y + .5) * cell * k - r, (x + .5) * cell * k + r, (y + .5) * cell * k + r], fill='#7d0c14')
    return im.resize((W * cell, H * cell), Image.LANCZOS)


if __name__ == '__main__':
    import sys, time
    from PIL import Image
    dev = 'cuda'; P = torch.tensor([START, (0, 0, math.radians(150))] + [view(k) for k in PLACES], device=dev)
    with torch.no_grad():
        I = render(P); sheet = Image.new('RGB', (1610, 2430), 'white')
        for i in range(10): sheet.paste(dots(I[i].cpu()), ((i % 2) * 810, (i // 2) * 490))
        sheet.save(sys.argv[1]); p = scatter(128, dev); render(p); torch.cuda.synchronize(); t = time.time()
        for _ in range(4): render(p)
        torch.cuda.synchronize(); print('frames a second', 512 / (time.time() - t), 'GB', torch.cuda.max_memory_allocated() / 1e9)
