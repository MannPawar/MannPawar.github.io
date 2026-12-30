"""One example of each project's pattern, drawn from code (0 = no dot, 1 = biggest dot). Run it to see them all in patterns.png."""
import numpy as np
from pathlib import Path
from scipy import ndimage as nd
S = 256; Y, X = np.mgrid[:S, :S].astype(float); R = np.random.default_rng(4)
step = lambda v, a, b: np.clip((v - a) / (b - a), 0, 1)
def noise(s): z = nd.gaussian_filter(R.standard_normal((S, S)), s, mode='wrap'); return z / z.std()
def folds():  # the folded surface of a brain
    z = R.standard_normal((S, S))
    for _ in range(60): z = nd.gaussian_filter(z, 2.2, mode='wrap') - nd.gaussian_filter(z, 3.7, mode='wrap'); z = np.tanh(1.6 * z / z.std())
    return .04 + .92 * step(z, -.25, .7)
def honeycomb():
    p = 17.; best = np.full((S, S), 1e9); second = best.copy()
    for j in range(-1, int(S / (p * .866)) + 2):
        for i in range(-1, int(S / p) + 2):
            d = np.hypot(X - (i + (j % 2) / 2) * p, Y - j * p * .866); second = np.minimum(second, np.maximum(best, d)); best = np.minimum(best, d)
    return .04 + .92 * (1 - step(second - best, 1.6, 4.2))
def banknote():  # the crossing waves engraved on money
    z = np.zeros((S, S))
    for ph in (0, np.pi): z = np.maximum(z, 1 - step(np.abs((Y + 5.5 * np.sin(X * 2 * np.pi / 32 + ph)) % 16 - 8), .9, 2.8))
    return .04 + .9 * z
def gauze():  # woven bandage
    p = 14; u, v = X % p, Y % p; over = ((X // p + Y // p) % 2).astype(bool); a = np.cos((u - p/2) / p * np.pi) ** .8; b = np.cos((v - p/2) / p * np.pi) ** .8
    return np.where(over, .15 + .8 * a * (np.abs(u - p/2) < 5), .15 + .5 * b * (np.abs(v - p/2) < 5))
def vapor():  # rising steam
    w = 6 * np.sin(Y * 2 * np.pi / 52 + X * .02) + 2.2 * noise(20); return .04 + .9 * step(np.sin((X + w) * 2 * np.pi / 15), -.1, .75)
def bricks():
    h, w = 12, 28; r = Y // h; m = np.minimum(Y % h, (X + (r % 2) * w / 2) % w); tone = R.uniform(.55, .95, (40, 40))[r.astype(int), ((X + (r % 2) * w / 2) // w).astype(int)]; return np.where(m < 2.2, .03, tone)
def chessboard():
    p = 13; u = np.minimum(np.minimum(X % p, p - X % p), np.minimum(Y % p, p - Y % p)); return np.where((X // p + Y // p) % 2 == 0, .35 + .6 * step(u, -.5, 1.5), .04)
def waves():  # the sea at Mumbai, as overlapping scales
    p, z = 36., np.zeros((S, S)); done = np.zeros((S, S), bool)
    for j in range(int(S / 9) + 5, -4, -1):
        for i in range(-1, int(S / p) + 2):
            d = np.hypot(X - (i + (j % 2) / 2) * p, Y - j * 9); inside = (d < p / 2) & ~done; z[inside] = step(np.abs((d[inside] % 7.2) - 3.2), 1.1, 2.7); done |= d < p / 2
    return .04 + .9 * z
ALL = dict(psychosis=folds, grant=banknote, hive=honeycomb, lackey=gauze, steam=vapor, teaching=bricks, valorant=chessboard, about=waves)
if __name__ == '__main__':
    from PIL import Image
    Image.fromarray(np.concatenate([np.concatenate([1 - f()[:128, :128] for f in list(ALL.values())[k:k+4]], 1) for k in (0, 4)], 0).clip(0, 1).__mul__(255).astype('uint8')).resize((1536, 768), Image.NEAREST).save(Path(__file__).parent / 'patterns.png')
