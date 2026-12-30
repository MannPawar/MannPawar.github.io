"""Cut the figure out of portrait.jpg and turn it into ink (how big each dot is). Writes target.npy and preview.png."""
import sys, numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage as nd
here = Path(__file__).parent; N = 120
im = Image.open(sys.argv[1]).convert('RGB')
def poly(p):
    m = Image.new('L', (1600, 1600)); ImageDraw.Draw(m).polygon([(x*4, y*4) for x, y in p], fill=255); return np.asarray(m.resize((400, 400), Image.LANCZOS)) / 255
# Surely the person, and the widest the person could be. In between (loose curls), dark means hair.
inner = poly([(150,120),(185,98),(225,100),(255,125),(268,165),(275,200),(262,232),(258,250),(300,272),(345,298),(362,330),(376,400),(102,400),(108,335),(122,308),(165,285),(163,256),(140,245),(122,215),(120,175),(132,145)])
outer = poly([(140,92),(165,78),(215,76),(250,92),(276,120),(284,165),(288,205),(280,235),(262,250),(305,270),(350,294),(368,330),(384,400),(96,400),(102,335),(116,304),(160,284),(158,262),(130,252),(108,222),(104,180),(112,135)])
rgb = np.asarray(im) / 255.; lum = rgb @ [.299, .587, .114]
dark = 1 / (1 + np.exp((nd.gaussian_filter(lum, .7) - .36) / .03))
a = np.clip(np.maximum(inner, outer * dark), 0, 1)
lab, n = nd.label(a > .5); keep = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1; a = a * nd.binary_dilation(keep, iterations=2)
l = lum + 1.5 * (nd.gaussian_filter(lum, .6) - nd.gaussian_filter(lum, 3.2)) + .1 * (lum - nd.gaussian_filter(lum, 14))
ink = np.interp(np.clip(l, 0, 1), [0, .06, .14, .26, .4, .55, .72, 1], [1, .93, .78, .56, .34, .17, .07, .03])
# the thin frames of the glasses nearly vanish at this size, so bring out dark lines around the eyes
yy, xx = np.mgrid[:400, :400]; near = nd.gaussian_filter(((xx > 136) & (xx < 226) & (yy > 158) & (yy < 198)).astype(float), 2)
line = nd.grey_closing(lum, 7) - lum; ink = np.clip(ink + near * nd.gaussian_filter(np.clip(line * 3.2 - .12, 0, .8), .5), 0, 1)
x0, y0, S = 86, 72, 240
f = lambda z: np.asarray(Image.fromarray((np.clip(z[y0:y0+S, x0:x0+S], 0, 1)*255).astype('uint8')).resize((N, N), Image.LANCZOS)) / 255.
A = f(a); I = np.clip(f(ink) * A, 0, 1); A[A < .06] = 0; I[A < .06] = 0
np.save(here / 'target.npy', np.stack([I, A]).astype('float32'))
def dots(I, k=7):
    p = Image.new('RGB', (N*k*2, N*k*2), '#e2e2e2'); d = ImageDraw.Draw(p)
    for j in range(N):
        for i in range(N):
            r = k*2*.6*np.sqrt(I[j, i])
            if r > .5: x, y = (i+.5)*k*2, (j+.5)*k*2; d.ellipse((x-r, y-r, x+r, y+r), fill='#7d0c14')
    return p.resize((N*k, N*k), Image.LANCZOS)
if __name__ == '__main__': dots(I).save(here / 'preview.png')
