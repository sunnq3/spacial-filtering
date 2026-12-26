"""Measurements for the requirements in tests/REQUIREMENTS.md.

Nothing here uses edge_noise.py, so a mistake there can't hide itself. Every
function takes 8-bit RGB images and treats the filter as a black box.
"""
import io

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.stats import kurtosis as fisher_kurtosis, wasserstein_distance
from skimage.color import rgb2lab
from skimage.metrics import structural_similarity

LUMA = np.array([0.299, 0.587, 0.114])
SIGMAS = (1, 2, 4, 8, 16)        # difference of Gaussians: five octaves and a base


def jpeg(pixels, quality):
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, "JPEG", quality=quality, subsampling=2)
    return np.asarray(Image.open(buf).convert("RGB"))


def half(pixels):
    img = Image.fromarray(pixels)
    return np.asarray(img.resize((img.width // 2, img.height // 2), Image.Resampling.BICUBIC)
                      .resize(img.size, Image.Resampling.BICUBIC))


def luma(pixels):
    return pixels.astype(float) @ LUMA


def blur(x, sigma):
    return gaussian_filter(x, (sigma, sigma) + (0,) * (x.ndim - 2), mode="reflect")


def bands(x):
    """Five octaves of detail, fine to coarse, then the base. They add up to x."""
    steps = [x.astype(float)] + [blur(x.astype(float), s) for s in SIGMAS]
    return [a - b for a, b in zip(steps, steps[1:])] + [steps[-1]]


def spectrum(x, bins=24):
    """Mean amplitude of the detail at 24 sizes, 32 px to 1.4 px, in levels."""
    taper = np.outer(np.hanning(x.shape[0]), np.hanning(x.shape[1]))
    power = np.abs(np.fft.fft2((x - x.mean()) * taper)) ** 2 / (taper**2).sum()
    radius = np.hypot(*np.meshgrid(*map(np.fft.fftfreq, x.shape), indexing="ij"))
    edges = np.linspace(1 / 32, 0.7, bins + 1)
    n = np.digitize(radius, edges) - 1
    return np.array([np.sqrt(power[n == i].mean()) for i in range(bins)])


def sharpness_error(a, b):
    """Largest deviation of the detail strength at any size, in percent.
    Sizes that hold no more than 8-bit rounding noise (0.29 levels) are skipped."""
    a, b = spectrum(luma(a)), spectrum(luma(b))
    return float(100 * np.abs(b / a - 1)[a > 2 * 0.29].max(initial=0))


def kurtosis_error(a, b):
    """Largest deviation of the kurtosis of the three finest octaves, in percent."""
    k = [[fisher_kurtosis(x, axis=None, fisher=False) for x in bands(luma(p))[:3]] for p in (a, b)]
    return float(100 * np.abs(np.divide(k[1], k[0]) - 1).max())


def ela(pixels, quality):
    return float(np.abs(jpeg(pixels, quality).astype(float) - pixels).mean())


def left(made, kept):
    """Share of the change `made` still present in `kept`, in percent: 100 is
    all of it, 0 none. Anything unrelated to the original change counts as 0."""
    return float(100 * (made * kept).sum() / max((made**2).sum(), 1e-9))


def energy(x):
    """Log of the local detail strength."""
    return 0.5 * np.log(blur((x**2).mean(-1) if x.ndim == 3 else x**2, 2) + 0.25)


def tones(a, b):
    """Earth mover's distance between the brightness distributions, in levels."""
    return float(wasserstein_distance(luma(a).ravel(), luma(b).ravel()))


def scale_links(pixels):
    e = [energy(x) for x in bands(pixels)[:5]]
    return np.array([np.corrcoef(p.ravel(), q.ravel())[0, 1] for p, q in zip(e, e[1:])])


def channel_links(pixels):
    """Fisher z of the RG, RB and GB correlation in every octave. Unlike the
    correlation itself, z doesn't saturate close to 1."""
    r = [np.corrcoef(x.reshape(-1, 3).T)[np.triu_indices(3, 1)] for x in bands(pixels)[:5]]
    return np.arctanh(np.clip(np.nan_to_num(np.array(r)), -0.9999, 0.9999)).ravel()


def statistics_moved(a, b):
    """Shift of the global, cross-scale and joint-channel statistics. The channel
    links count from 8 px up: JPEG alone rewrites them in the finer octaves."""
    return (tones(a, b), float(100 * np.abs(scale_links(a) - scale_links(b)).mean()),
            float(100 * np.abs(channel_links(a) - channel_links(b))[6:].mean()))


def smooth_areas(pixels):
    """Pixels at least 8 px away from visible detail: skies, walls, skin."""
    detail = np.sqrt(blur((luma(pixels) - blur(luma(pixels), 2)) ** 2, 4))
    return detail < 2


def visible_change(a, b):
    """CIELAB difference in smooth areas, 99th percentile: grain as the eye blurs
    it (1 px) and blotches or tints (8 px). About 2.3 is just noticeable."""
    mask = smooth_areas(a)
    if mask.mean() < 0.01:
        return 0.0, 0.0
    d = rgb2lab(b) - rgb2lab(a)
    return tuple(float(np.percentile(np.linalg.norm(blur(d, s), axis=-1)[mask], 99)) for s in (1, 8))


def haze(a, b):
    """Change in mean (levels), in contrast (percent) and in black point (levels)."""
    a, b = luma(a), luma(b)
    return (float(abs(b.mean() - a.mean())), float(100 * abs(b.std() / a.std() - 1)),
            float(np.percentile(b, 1) - np.percentile(a, 1)))


def ssim(a, b):
    return float(100 * structural_similarity(luma(a), luma(b), data_range=255, gaussian_weights=True,
                                             sigma=1.5, use_sample_covariance=False))


def moved_half_a_pixel(pixels):
    """The same photo shifted by half a pixel, which nobody can see."""
    img = Image.fromarray(pixels)
    return np.asarray(img.transform(img.size, Image.Transform.AFFINE, (1, 0, 0.5, 0, 1, 0),
                                    Image.Resampling.BICUBIC))


def edge_echoes(a, b):
    """Detail in the clean strip 4-12 px beside strong edges, compared with the
    original (1 = same). Echo lines, halos and ringing all raise it."""
    from scipy.ndimage import distance_transform_edt
    fine = lambda p: ((p.astype(float) - blur(p.astype(float), 2)) ** 2).mean(-1)
    gy, gx = np.gradient(blur(luma(a), 1))
    away = distance_transform_edt(np.hypot(gx, gy) < 12)
    strip = (away >= 4) & (away <= 12) & (np.sqrt(blur(fine(a), 1.5)) < 2.5)
    if strip.sum() < 500:
        return None
    return float(np.sqrt(fine(b)[strip].mean() / fine(a)[strip].mean()))


def grid(pixels):
    """Strength of the 8 px JPEG grid in smooth areas: mean step across block
    borders divided by the mean step elsewhere (1 = no grid)."""
    y, mask, out = luma(pixels), smooth_areas(pixels), []
    for v, m in ((y, mask), (y.T, mask.T)):
        step, use = np.abs(np.diff(v, axis=1)), m[:, 1:] & m[:, :-1]
        border = np.arange(1, v.shape[1]) % 8 == 0
        if min(use[:, border].sum(), use[:, ~border].sum()) < 500:
            return None
        out.append(step[:, border][use[:, border]].mean() / step[:, ~border][use[:, ~border]].mean())
    return float(max(out))
