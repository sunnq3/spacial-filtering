#!/usr/bin/env python3
"""Split an image into red, green and blue, change each on its own, merge them.

Every channel is a greyscale image that goes through the whole chain by itself:
  1. Warp               a smooth, non-rigid displacement field moves everything by
                        a fraction of a pixel; the channels share one field, so
                        they stay in register
  2. Mid-band jitter    the channel is split into five detail layers and a base;
                        in the middle layers the singular values of every 8x8
                        block are scaled at random
  3. Spatial filtering  Gaussian low-pass, Sobel gradient, high-pass residual
  4. Logical masking    edge = (gradient is strong) AND (high-pass is strong)
  5. Sensor noise       the channel is multiplied by its own fine PRNU pattern,
                        stronger at edges and texture
  6. Matching           kurtosis of the fine layers and detail strength at 24
                        sizes go back to what this channel had at the start
Then the channels are merged and saved as <name>_FILTER.jpg. The file is re-saved
and shrunk in memory to measure how much of each layer's change is left.

    python edge_noise.py photo.png            ->  photo_FILTER.jpg
    python edge_noise.py *.png --prnu 1.5 --warp 0.6 --save-mask

Requires:  pip install pillow numpy
Optional:  pip install pillow-heif  (HEIC/HEIF)
           pip install rawpy        (camera RAW)
           pip install cairosvg     (SVG)
"""
import argparse
import io
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

RAW_EXTS = {".arw", ".cr2", ".cr3", ".dng", ".nef", ".nrw", ".orf", ".pef",
            ".raf", ".raw", ".rw2", ".srw"}
LUMA = np.float32([0.299, 0.587, 0.114])

LAYERS = 5          # octaves: details of about 2-4, 4-8, 8-16, 16-32, 32-64 px
SAMPLE = 1024       # largest side of the centre crop used for measurements
CHANNELS = ("Red", "Green", "Blue")
SAVES = 2           # saving twice lets the JPEG settle, which keeps ELA low
KEEP = 16_000_000   # keep grain between runs up to this many pixels, to limit memory


# ------------------------------------------------------------------- filtering

def strips(height, width):
    """Row slices small enough for the CPU cache; much faster on big images."""
    rows = max(2, 65536 // max(width, 1) // 2 * 2)       # even, to keep Bayer order
    return [slice(top, min(top + rows, height)) for top in range(0, height, rows)]


def convolve_1d(img, kernel, axis):
    """Convolve a 2-D array with a 1-D kernel, replicating the borders."""
    r = len(kernel) // 2
    pad = [(0, 0), (0, 0)]
    pad[axis] = (r, r)
    padded = np.pad(img, pad, mode="edge")
    h, w = img.shape
    out = np.zeros_like(img)
    taps = [(i, float(k)) for i, k in enumerate(kernel[::-1]) if k]
    scratch = None
    for part in strips(h, w):
        target = out[part]
        scratch = np.empty_like(target) if scratch is None else scratch[:len(target)]
        for i, weight in taps:
            y, x = (part.start + i, 0) if axis == 0 else (part.start, i)
            np.multiply(padded[y:y + len(target), x:x + w], weight, out=scratch)
            target += scratch
    return out


def separable(img, kernel_y, kernel_x):
    return convolve_1d(convolve_1d(img, kernel_y, 0), kernel_x, 1)


def gaussian_blur(img, sigma):
    r = max(1, int(np.ceil(3 * sigma)))
    x = np.arange(-r, r + 1)
    k = np.exp(-x**2 / (2 * sigma**2))
    k /= k.sum()
    return separable(img, k, k)


def sobel_magnitude(img):
    smooth = np.array([1, 2, 1]) / 4
    # Ordered for true convolution (the kernel is flipped when applied).
    derivative = np.array([1, 0, -1]) / 2
    return np.hypot(separable(img, smooth, derivative),
                    separable(img, derivative, smooth))


def edge_mask(gray, sigma, edge_percent, floor=0.01):
    """Boolean edge mask for a luminance image scaled to 0..1."""
    low = gaussian_blur(gray, sigma)
    gradient = sobel_magnitude(low)
    high = np.abs(gray - low)

    # Keep the strongest gradients; `floor` stops flat areas from qualifying.
    some = gradient.ravel()[::max(1, gradient.size // 1_000_000)]
    strong_gradient = gradient > max(np.percentile(some, 100 - edge_percent), floor)
    # Smoothing the residual closes the zero crossing at the edge's centre.
    high_frequency = gaussian_blur(high, sigma) > floor / 2
    return np.logical_and(strong_gradient, high_frequency)


def busyness(luma, mask):
    """0 in flat areas, towards 1 at edges and texture, given luma in 0..1."""
    mean = gaussian_blur(luma, 2)
    contrast = np.sqrt(np.maximum(gaussian_blur(luma**2, 2) - mean**2, 0))
    texture = contrast / (contrast + 0.04)           # 0 when flat, towards 1 when busy
    return np.maximum(texture, gaussian_blur(mask.astype(np.float32), 1.5))


# ---------------------------------------------------------------------- layers

def resize(planes, shape):
    """Resample a float array (H, W) or (H, W, C) to `shape`."""
    if planes.ndim == 2:
        return np.asarray(Image.fromarray(planes).resize(shape[::-1], Image.Resampling.BICUBIC))
    return np.stack([resize(planes[..., c], shape) for c in range(planes.shape[2])], axis=-1)


def split_layers(img):
    """Laplacian pyramid: LAYERS bands, fine to coarse, then the base.

    Band n is stored at 1/2**n of the full size.
    """
    layers = []
    for _ in range(LAYERS):
        smaller = resize(img, [(n + 1) // 2 for n in img.shape[:2]])
        layers.append(img - resize(smaller, img.shape[:2]))
        img = smaller
    return layers + [img]


def join_layers(layers):
    """Undo split_layers exactly."""
    img = layers[-1]
    for band in reversed(layers[:-1]):
        img = band + resize(img, band.shape[:2])
    return img


def layer_weights(args):
    """Strength of each detail layer, fine to coarse."""
    return np.array(args.layers or [1] * LAYERS, np.float32)


# ----------------------------------------------------------- changes that last

def warp_mesh(size, amount, rng):
    """Mesh for a smooth random displacement field of `amount` pixels RMS.

    Every 32-pixel cell is mapped to a slightly displaced quadrilateral. Cells
    share their corners, so nothing tears, and the field varies over roughly
    100 to 300 pixels, so straight lines stay straight to the eye.
    """
    w, h = size
    if not amount or min(w, h) < 64:
        return None
    cell = 32
    xs, ys = (np.unique(np.append(np.arange(0, n, cell), n)) for n in (w, h))
    shape = len(ys), len(xs)
    field = []
    for _ in range(2):
        plane = sum(resize(rng.standard_normal([-(-n // step) + 1 for n in shape], dtype=np.float32), shape)
                    for step in (3, 8))
        field.append(plane * amount / max(float(np.sqrt((plane**2).mean())), 1e-6))
    dx, dy = field
    dx[:, [0, -1]] = 0                               # corners stay inside the image
    dy[[0, -1]] = 0
    x = np.clip(xs[None] + dx, 0, w)
    y = np.clip(ys[:, None] + dy, 0, h)
    return [((int(xs[c]), int(ys[r]), int(xs[c + 1]), int(ys[r + 1])),
             tuple(float(v[r + a, c + b]) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)) for v in (x, y)))
            for r in range(shape[0] - 1) for c in range(shape[1] - 1)]


def warp(channel, mesh):
    """Apply the mesh to one channel, a greyscale image."""
    if mesh:
        channel = channel.transform(channel.size, Image.Transform.MESH, mesh, Image.Resampling.BICUBIC)
    return np.asarray(channel, np.float32)


def jitter_blocks(layer, amount, rng, size=8):
    """Scale the singular values of every block of a layer at random.

    A block is a matrix A = U S V'.
    With G = A A' = U S^2 U', the result U (S + S j) V' equals A + U j U' A, so
    the eigenvectors of the small G are all that is needed. Existing texture gets
    stronger or weaker along its own directions; no new pattern is added. Two
    overlapping grids fade out at their borders, so no block edges appear.
    """
    out = layer.copy()
    if not amount:
        return out
    ramp = np.sin((np.arange(size) + 0.5) * np.pi / size).astype(np.float32)
    window = np.outer(ramp, ramp)
    for start in (0, size // 2):
        rows, cols = ((n - start) // size for n in layer.shape[:2])
        if rows < 1 or cols < 1:
            continue
        area = np.s_[start:start + rows * size, start:start + cols * size]
        a = layer[area].reshape(rows, size, cols, size).swapaxes(1, 2).reshape(-1, size, size)
        _, u = np.linalg.eigh(a @ a.swapaxes(1, 2))
        j = amount * np.clip(rng.standard_normal((len(a), size, 1), dtype=np.float32), -2, 2)
        change = u @ (j * (u.swapaxes(1, 2) @ a)) * window
        change = 10 * np.tanh(change / 10)           # strong edges move less
        out[area] += change.reshape(rows, cols, size, size).swapaxes(1, 2).reshape(rows * size, cols * size)
    return out


# Share of the jitter for every detail layer, fine to coarse.
JITTER = (0, 1, 0.8, 0.35, 0.15)   # coarse layers show colour drift first


def jitter_layers(channel, args, seed):
    """Jitter the middle layers of one channel.

    Each channel is taken apart along its own singular vectors. The random
    factors are the same in all three, so texture changes strength, not colour.
    """
    if not args.jitter:
        return channel
    layers = split_layers(channel)
    for n, weight in enumerate(layer_weights(args).tolist()):
        if JITTER[n]:
            layers[n] = jitter_blocks(layers[n], args.jitter * weight * JITTER[n], np.random.default_rng([seed, 9, n]))
    return join_layers(layers)


# ---------------------------------------------------------------- sensor noise

# ------------------------------------------------------ whole-image statistics

def tone_curve(planes, amount, rng):
    """Move the global tone distribution along a smooth random curve.

    `amount` is the RMS change in levels. The curve is fitted to this image's
    own histogram so that mean and contrast stay exactly the same: nothing gets
    brighter, darker or hazier. All channels get the same offset at each pixel,
    so colours stay put. Black and white are pinned.
    """
    luma = sum(p * w for p, w in zip(planes, LUMA.tolist()))
    t = np.linspace(0, 1, 256)
    share = np.histogram(luma, 256, (0, 255))[0] / luma.size
    waves = np.sin(np.pi * np.arange(1, 7)[:, None] * t)
    # Weights for the six waves with no effect on the mean or on the contrast.
    limits = np.stack([waves @ share, waves @ (share * (t - (share * t).sum()))])
    free = np.linalg.svd(limits)[2][2:]
    curve = rng.standard_normal(4) @ free @ waves
    curve *= amount / max(float(np.sqrt((curve**2 * share).sum())), 1e-6)
    # Never steeper than half a level per level, which would show as banding.
    curve *= min(1, 0.5 / max(float(np.abs(np.diff(curve)).max()), 1e-6))
    offset = np.interp(luma, t * 255, curve).astype(np.float32)
    return [p + offset for p in planes]


def local_energy(bands):
    """Log of the local detail strength, over all channels of one layer."""
    return np.log(np.sqrt(gaussian_blur(sum(b**2 for b in bands), 1.5)) + 0.5)


def relink_scales(layers, amount, rng):
    """Change how strongly detail at one size predicts detail at the next.

    In photos, places with strong coarse detail also have strong fine detail.
    Each layer is scaled up or down by the local strength of the next coarser
    one, which tightens or loosens that link. The layer's total strength stays.
    """
    start = rng.integers(2)
    for n in range(LAYERS - 1):
        shape = layers[0][n].shape
        energy = resize(local_energy([c[n + 1] for c in layers]), shape)
        z = np.clip((energy - energy.mean()) / max(float(energy.std()), 1e-3), -2, 2)
        gain = np.exp((amount if (n + start) % 2 else -amount) * z)
        for c in layers:
            before = float(np.sqrt((c[n] ** 2).mean()))
            c[n] = c[n] * gain
            c[n] *= before / max(float(np.sqrt((c[n] ** 2).mean())), 1e-6)


# Share of the colour relinking per layer, fine to coarse, and for the base.
# JPEG strips colour changes from the finest layer; coarse ones show as a tint.
RELINK = (1, 2.5, 3, 0.7, 0.1, 0.03)


def relink_channels(layers, amount, rng):
    """Change the correlation between red, green and blue in every layer.

    Each layer gets the 3x3 matrix that reaches the new correlations with the
    smallest possible change to the pixels. Channel strengths stay the same.
    """
    def root(m, power):
        value, vector = np.linalg.eigh(m)
        return vector * np.maximum(value, 1e-6) ** power @ vector.T
    start = rng.integers(2)
    for n in range(LAYERS + 1):
        flat = np.stack([c[n].ravel() for c in layers]).astype(np.float64)
        mean = flat.mean(1, keepdims=True)
        cov = np.cov(flat, bias=True)
        spread = np.sqrt(np.diag(cov))
        if spread.min() < 0.1:                       # flat or single-colour
            continue
        link = np.arctanh(np.clip(cov / np.outer(spread, spread), -0.9995, 0.9995))
        shift = (1 if (n + start) % 2 else -1) * rng.uniform(0.6, 1.4, (3, 3)) * amount
        link += (np.triu(shift, 1) + np.triu(shift, 1).T) * RELINK[n]
        wanted = np.tanh(link)
        np.fill_diagonal(wanted, 1)
        wanted = root(wanted, 1)                     # nearest valid correlations
        size = np.sqrt(np.diag(wanted))
        wanted = wanted / np.outer(size, size) * np.outer(spread, spread)
        half, back = root(cov, 0.5), root(cov, -0.5)
        flat = back @ root(half @ wanted @ half, 0.5) @ back @ (flat - mean) + mean
        for c, x in zip(layers, flat.astype(np.float32)):
            c[n] = x.reshape(c[n].shape)


# ---------------------------------------------------------------- sensor noise

def grain_layer(shape, octave, rng):
    """Soft random grain of one octave with an RMS of 1."""
    small = [(n + 2**octave - 1) >> octave for n in shape]
    grain = rng.standard_normal(small, dtype=np.float32)
    grain -= gaussian_blur(grain, 1.0)
    if octave:
        grain = np.asarray(Image.fromarray(grain).resize(shape[::-1], Image.Resampling.BICUBIC))
    rms = float(np.sqrt(np.mean(grain**2)))
    return grain / rms if rms > 1e-6 else np.zeros(shape, np.float32)


def strength_map(busy, args):
    """How strongly each pixel may change."""
    return args.smooth + (args.edge - args.smooth) * busy


def prnu_pattern(shape, args, seed, c):
    """The sensor pattern of channel `c`: five octaves of soft noise, RMS 1."""
    octave = np.arange(LAYERS) - (LAYERS - 1) / 2
    mix = 2.0 ** (2 * octave * args.size) * layer_weights(args)
    size = float(np.sqrt((mix**2).sum()))
    pattern = np.zeros(shape, np.float32)
    for n, share in enumerate((mix / max(size, 1e-6)).tolist()):
        if share > 0.02:
            layer = grain_layer(shape, n, np.random.default_rng([seed, c, n]))
            for rows in strips(*shape):
                pattern[rows] += layer[rows] * share
    return pattern


def add_prnu(channel, pattern, gain, args):
    """Multiply one channel by its sensor pattern.

    As on a real sensor, each pixel's response is off by a small fixed share, so
    the change grows with brightness and vanishes in black; it fades out near
    white, where pixels clip.
    """
    out = np.empty_like(channel)
    for rows in strips(*channel.shape):
        light = np.clip(channel[rows], 0, 255)
        fade = np.minimum((255 - light) / 16, 1)
        out[rows] = channel[rows] + light * fade * pattern[rows] * gain[rows] * (0.01 * args.prnu)
    return out


# ------------------------------------------------------- JPEG and measurements

def centre_window(shape):
    """A centre crop on JPEG's 16-pixel grid, so big images stay quick."""
    return tuple(slice(max(0, (n - SAMPLE) // 2 // 16 * 16), max(0, (n - SAMPLE) // 2 // 16 * 16) + min(n, SAMPLE))
                 for n in shape)


def to_uint8(rgb):
    return np.uint8(np.clip(np.rint(rgb), 0, 255))


def resave(pixels, *qualities):
    """Pixels after saving as JPEG once per quality, with 4:2:0."""
    for quality in qualities:
        buf = io.BytesIO()
        Image.fromarray(pixels).save(buf, "JPEG", quality=quality, subsampling=2)
        pixels = np.asarray(Image.open(buf).convert("RGB"))
    return pixels


def error_level(pixels, quality):
    """ELA: mean change per channel, in levels, when saved again at `quality`."""
    return float(np.abs(pixels.astype(np.int16) - resave(pixels, quality).astype(np.int16)).mean())


def kurtosis(x):
    """3 for Gaussian noise; natural fine detail is far higher. None if flat."""
    x = x.astype(np.float64) - x.mean()
    variance = (x**2).mean()
    return float((x**4).mean() / variance**2) if variance > 0.05 else None


def survival(original, out, final, args):
    """How much of the whole change is left after a re-save and after shrinking.

    Returns (percent after the re-save, percent after shrinking to half size,
    table), with a row (levels changed, percent left in red, green and blue after
    the re-save) for every layer and the base.
    """
    def shrink(pixels):
        img = Image.fromarray(pixels)
        small = img.resize([max(1, n // 2) for n in img.size], Image.Resampling.BICUBIC)
        return np.asarray(small.resize(img.size, Image.Resampling.BICUBIC))
    # Both sides go through the same steps, so losses to JPEG itself cancel out.
    plain = resave(original, *[args.quality] * SAVES)
    made = split_layers(out - original.astype(np.float32))
    size = np.array([(m**2).mean((0, 1)) for m in made], np.float64)
    if size.sum() < 0.03:
        return None, None, None
    kept = []
    for test in (lambda x: resave(x, args.test_quality), shrink):
        left = split_layers(test(final).astype(np.float32) - test(plain).astype(np.float32))
        kept.append(np.array([(a * b).mean((0, 1)) for a, b in zip(left, made)], np.float64))
    percent = lambda a, b: float(np.clip(100 * a / b, 0, 100)) if b > 1e-3 else None
    table = [(float(np.sqrt(b.mean())), *(percent(x, y) for x, y in zip(a, b)))
             for a, b in zip(kept[0], size)]
    return percent(kept[0].sum(), size.sum()), percent(kept[1].sum(), size.sum()), table


def fine_detail(luma):
    """Each pixel minus the mean of its four neighbours."""
    p = np.pad(luma, 1, mode="edge")
    return luma - (p[1:-1, 2:] + p[1:-1, :-2] + p[2:, 1:-1] + p[:-2, 1:-1]) / 4


def statistics(pixels):
    """Tone quantiles, links between scales and between channels, and grey-level
    co-occurrence."""
    rgb = pixels.astype(np.float32)
    luma = rgb @ LUMA
    tones = np.quantile(luma, np.linspace(0.01, 0.99, 99))
    bands = [split_layers(rgb[..., c])[:LAYERS] for c in range(3)]
    energy = [local_energy([c[n] for c in bands]) for n in range(LAYERS)]
    pairs = [(a, resize(b, a.shape)) for a, b in zip(energy, energy[1:])]
    pairs += [(bands[a][n], bands[b][n]) for n in range(LAYERS) for a, b in ((0, 1), (0, 2), (1, 2))]
    links = np.array([correlation(a, b) for a, b in pairs])

    level = (luma / 256 * 32).astype(int)            # grey-level co-occurrence
    pairs = [level[:, :-1] * 32 + level[:, 1:], (level[:-1] * 32 + level[1:])]
    glcm = sum(np.bincount(p.ravel(), minlength=1024) for p in pairs).astype(float)

    return tones, links[:LAYERS - 1], links[LAYERS - 1:], glcm / max(glcm.sum(), 1)


def moved(before, after):
    """How far each statistic moved: levels, points, points, percent."""
    (tones, *a), (tones_b, *b) = before, after
    return [float(np.abs(tones - tones_b).mean()), float(100 * np.abs(a[0] - b[0]).mean()),
            float(100 * np.abs(a[1] - b[1]).mean()), float(50 * np.abs(a[2] - b[2]).sum())]


def correlation(a, b):
    spread = float(a.std() * b.std())
    return float(((a - a.mean()) * (b - b.mean())).mean()) / spread if spread > 1e-3 else 0


def neighbours(pixels):
    """Correlation of fine detail with the pixel beside, below and diagonal to
    it, and the share of every pair of successive differences (-6..6)."""
    luma = pixels.astype(np.float32) @ LUMA
    fine = fine_detail(luma)
    lags = [correlation(fine[:, 1:], fine[:, :-1]), correlation(fine[1:], fine[:-1]),
            correlation(fine[1:, 1:], fine[:-1, :-1])] if min(luma.shape) > 1 else [0, 0, 0]
    pairs = np.zeros(169)
    for plane in (luma, luma.T):
        step = np.clip(np.rint(np.diff(plane, axis=1)), -6, 6).astype(int) + 6
        pairs += np.bincount((step[:, 1:] * 13 + step[:, :-1]).ravel(), minlength=169)
    return np.array(lags), pairs / max(pairs.sum(), 1)


def structure_change(original, out, args):
    """How far each statistic moved: in the saved file, and after a re-save.

    The original is saved the same way first, so the JPEG itself doesn't count.
    """
    before = resave(original, *[args.quality] * SAVES)
    def compare(a, b):
        (lags_a, pairs_a), (lags_b, pairs_b) = neighbours(a), neighbours(b)
        return moved(statistics(a), statistics(b)) + [
            float(100 * np.abs(lags_a - lags_b).max()), float(50 * np.abs(pairs_a - pairs_b).sum())]
    return list(zip(compare(before, out),
                    compare(resave(before, args.test_quality), resave(out, args.test_quality))))


def similarity(a, b):
    """SSIM of two luma planes in 0..255; 100 means identical."""
    blur = lambda x: gaussian_blur(x, 1.5)
    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a * a) - ma**2, blur(b * b) - mb**2, blur(a * b) - ma * mb
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim = (2 * ma * mb + c1) * (2 * cov + c2) / ((ma**2 + mb**2 + c1) * (va + vb + c2))
    return float(ssim.mean() * 100)


# ------------------------------------------------------- matching the original

def table(function):
    """function(x) for x in 0..1, tabulated; powers are slow on big images."""
    return function(np.linspace(0, 1, 65536)).astype(np.float32)


def lookup(table, x):
    return table[(np.clip(x, 0, 1) * 65535 + 0.5).astype(np.uint16)]


def frequencies(shape):
    """Distance from zero frequency for every value of np.fft.rfft2."""
    return np.hypot(np.fft.fftfreq(shape[0])[:, None], np.fft.rfftfreq(shape[1])[None]).astype(np.float32)


# Detail sizes at which sharpness is measured, as frequencies: 32 px to 1.4 px.
PROFILE = np.linspace(1 / 32, 0.7, 24)


def sharpness_profile(luma):
    """Strength of the detail at every size, coarse to fine, in any direction."""
    taper = np.hanning(luma.shape[0] + 2)[1:-1, None] * np.hanning(luma.shape[1] + 2)[None, 1:-1]
    power = np.abs(np.fft.rfft2((luma - luma.mean()) * taper.astype(np.float32))) ** 2
    nearest = np.rint(np.interp(frequencies(luma.shape), PROFILE, np.arange(len(PROFILE)))).astype(int)
    total = np.bincount(nearest.ravel(), power.ravel(), len(PROFILE))
    count = np.bincount(nearest.ravel(), minlength=len(PROFILE))
    return np.sqrt(total / np.maximum(count, 1) / max((taper**2).sum(), 1e-9))


def apply_profile(luma, gains):
    """Scale the detail of every size by its gain."""
    def quick(n):                                    # next length that is fast to transform
        n += 32
        while True:
            rest = n
            for p in (2, 3, 5):
                while rest % p == 0:
                    rest //= p
            if rest == 1:
                return n
            n += 1
    h, w = luma.shape
    padded = np.pad(luma, ((0, quick(h) - h), (0, quick(w) - w)), mode="symmetric" if min(h, w) > 1 else "edge")
    spectrum = np.fft.rfft2(padded)
    spectrum *= np.interp(frequencies(padded.shape), (0, *PROFILE), (1, *gains)).astype(np.float32)
    return np.fft.irfft2(spectrum, padded.shape)[:h, :w].astype(np.float32)


def match_sharpness(channel, wanted, args, window):
    """Give one channel back the sharpness profile it started with."""
    if min(channel.shape) < 16:
        return channel
    # A setting other than 1 acts fully on detail finer than 4 px.
    wanted = wanted * args.sharpness ** np.minimum(PROFILE * 4, 1)
    part, gains = channel[window], np.ones(len(PROFILE))
    for _ in range(2):
        now = sharpness_profile(apply_profile(part, gains))
        # The small constant leaves sizes alone that hold next to nothing.
        gains = np.clip(gains * (wanted + 0.05) / (now + 0.05), 0.5, 3)
    return apply_profile(channel, gains)


def match_kurtosis(channel, wanted):
    """Reshape one channel's finest layers until they have the `wanted` kurtosis.

    Every value x becomes sign(x) * |x|**p, rescaled to the same RMS. A power
    above 1 sharpens strong detail against weak detail and raises kurtosis.
    """
    layers = split_layers(channel)
    bands = len(wanted)
    usable = [k is not None and kurtosis(x) is not None for k, x in zip(wanted, layers)]

    # A histogram of log|x| gives the kurtosis for any power without redoing
    # the pixels: the n-th moment of |x|**p is the mean of exp(n * p * log|x|).
    histograms = []
    for band in layers[:bands]:
        x = np.abs(band.ravel()[::max(1, band.size // 1_000_000)])
        count, edges = np.histogram(np.log(x[x > 1e-3]), bins=2000, range=(-7, 7))
        histograms.append((count / x.size, (edges[1:] + edges[:-1]) / 2))

    def solve(n, target):
        share, log_x = histograms[n]
        moment = lambda k: (share * np.exp(k * log_x)).sum()
        low, high = 0.7, 1.5
        for _ in range(20):
            p = (low + high) / 2
            low, high = (p, high) if moment(4 * p) / moment(2 * p) ** 2 < target else (low, p)
        return (low + high) / 2

    def reshape(x, power):
        if power == 1:
            return x
        powers = table(lambda t: (256 * t) ** power)
        y = np.empty_like(x)
        for rows in strips(*x.shape):
            y[rows] = np.copysign(lookup(powers, np.abs(x[rows]) / 256), x[rows])
        return y * np.sqrt(np.mean(x**2) / max(np.mean(y**2), 1e-12))

    for n in range(bands):
        if usable[n]:
            layers[n] = reshape(layers[n], solve(n, wanted[n]))
    return join_layers(layers)


# -------------------------------------------------------------------- file I/O

def open_image(path):
    ext = path.suffix.lower()
    if ext == ".svg":
        import cairosvg
        return Image.open(io.BytesIO(cairosvg.svg2png(url=str(path))))
    if ext in RAW_EXTS:
        import rawpy
        with rawpy.imread(str(path)) as raw:
            return Image.fromarray(raw.postprocess())
    return Image.open(path)


def to_rgb(img):
    """8-bit RGB. High bit depths are scaled; transparency goes over white."""
    if img.mode[0] in "IF":
        data = np.nan_to_num(np.array(img).astype(np.float32))
        top = float(data.max())
        if img.mode == "F":
            full = 1.0 if top <= 1 else 255.0 if top <= 255 else top
        else:
            full = max(65535.0, top)
        return Image.fromarray(np.uint8(np.clip(data / full, 0, 1) * 255 + 0.5)).convert("RGB")
    if "A" in img.getbands() or "transparency" in img.info:
        img = img.convert("RGBA")
        return Image.alpha_composite(Image.new("RGBA", img.size, "white"), img).convert("RGB")
    return img.convert("RGB")


def read_source(path):
    """Returns (RGB image, options for saving it as JPEG)."""
    with open_image(path) as src:
        src = ImageOps.exif_transpose(src)           # honour camera rotation
        opts = {}
        if src.info.get("icc_profile") and src.mode in ("RGB", "RGBA", "P"):
            opts["icc_profile"] = src.info["icc_profile"]
        exif = src.info.get("exif")
        if exif and len(exif) < 65000:               # JPEG's limit for EXIF
            opts["exif"] = exif
        return to_rgb(src), opts


# The steps of one channel, with their rough share of the running time.
FIRST = (("warping", 5), ("jittering the middle layers", 22))
SECOND = (("finding edges", 22), ("adding sensor noise", 14), ("matching kurtosis", 14), ("matching sharpness", 12))


def filter_steps(path, args, cache=None):
    """Filter one file. Yields (share done, step name) as each step starts.

    A generator, so a caller can show progress or stop early. Its return value
    is (output path, stats). Pass the same dict as `cache` to reuse the slow
    first half between calls that only change the noise.
    """
    cache = {} if cache is None else cache
    seed = args.seed
    if seed is None:
        seed = int(np.random.SeedSequence().generate_state(1)[0])
    first_key = (str(path), seed, args.warp, args.jitter, str(args.layers))
    base_key = (*first_key, args.tones, args.scales, args.channels)
    noise_key = (str(path), seed, args.size, str(args.layers))
    new_file = cache.get("path") != str(path)
    plan = [("Splitting the channels", 4)] * new_file
    redo_first = cache.get("first", (None,))[0] != first_key
    redo_base = cache.get("base", (None,))[0] != base_key
    plan += [(f"{c}: {name}", share) for c in CHANNELS for name, share in FIRST] * (redo_base and redo_first)
    plan += [("All channels: moving the tones", 8), ("All channels: relinking the scales", 30),
             ("All channels: relinking the colours", 14)] * redo_base
    plan += [(f"{c}: {name}", share) for c in CHANNELS for name, share in SECOND]
    plan += [("Merging and saving", 12), ("Measuring the result", 30)]
    names, shares = zip(*plan)
    starts = np.cumsum((0, *shares)) / sum(shares)

    def step(name):
        return float(starts[names.index(name)]), name

    if new_file:
        cache.clear()
        yield step("Splitting the channels")
        source, opts = read_source(path)
        cache["source"] = source, opts, source.split()
        cache["path"] = str(path)
    source, opts, split = cache["source"]
    shape = source.size[::-1]
    window = centre_window(shape)
    original = np.asarray(source)[window]
    mesh = warp_mesh(source.size, args.warp, np.random.default_rng([seed, 8]))
    merged, maps = np.empty((*shape, 3), np.float32), []

    if redo_base:
        cache.pop("base", None)                      # frees memory
        if redo_first:
            cache.pop("first", None)
            planes = []
            for c, channel in enumerate(CHANNELS):
                yield step(f"{channel}: warping")
                plane = warp(split[c], mesh)
                yield step(f"{channel}: jittering the middle layers")
                planes.append(jitter_layers(plane, args, seed))
            if planes[0].size <= KEEP:
                cache["first"] = first_key, planes
        else:
            planes = cache["first"][1]
        yield step("All channels: moving the tones")
        if args.tones:
            planes = tone_curve(planes, args.tones, np.random.default_rng([seed, 10]))
        yield step("All channels: relinking the scales")
        if args.scales or args.channels:
            layers = [split_layers(p) for p in planes]
            if args.scales:
                relink_scales(layers, args.scales, np.random.default_rng([seed, 11]))
            yield step("All channels: relinking the colours")
            if args.channels:
                relink_channels(layers, args.channels, np.random.default_rng([seed, 12]))
            planes = [join_layers(x) for x in layers]
            del layers
        cache["base"] = base_key, [np.clip(p, 0, 255) for p in planes], []
        del planes
    _, bases, busies = cache["base"]

    for c, channel in enumerate(CHANNELS):
        base = bases[c]
        if len(busies) <= c:
            yield step(f"{channel}: finding edges")
            busies.append(busyness(base / 255, edge_mask(base / 255, 1, args.edge_percent)))
        gain = strength_map(busies[c], args)
        maps.append(gain)

        yield step(f"{channel}: adding sensor noise")
        if cache.get(f"noise {c}", (None,))[0] == noise_key:
            pattern = cache[f"noise {c}"][1]
        else:
            cache.pop(f"noise {c}", None)
            pattern = prnu_pattern(shape, args, seed, c)
            if pattern.size <= KEEP:
                cache[f"noise {c}"] = noise_key, pattern
        plane = add_prnu(base, pattern, gain, args)

        yield step(f"{channel}: matching kurtosis")
        if f"wanted {c}" not in cache:
            whole = np.asarray(split[c], np.float32)
            cache[f"wanted {c}"] = ([kurtosis(band) for band in split_layers(whole)[:3]],
                                    sharpness_profile(whole[window]))
        heavy, profile = cache[f"wanted {c}"]
        plane = match_kurtosis(plane, heavy)
        yield step(f"{channel}: matching sharpness")
        merged[..., c] = match_sharpness(plane, profile, args, window)

    yield step("Merging and saving")
    out = np.clip(merged[window], 0, 255)
    pixels = to_uint8(merged)
    pixels = resave(pixels, *[args.quality] * (SAVES - 1))
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, "JPEG", quality=args.quality, subsampling=2, **opts)
    final = np.asarray(Image.open(buf).convert("RGB"))[window]
    gain = sum(maps) / 3
    saved = path.with_name(f"{path.stem}_FILTER.jpg")
    saved.write_bytes(buf.getvalue())

    yield step("Measuring the result")
    resaved, shrunk, table = survival(original, out, final, args)
    fine = [[kurtosis(band) for band in split_layers(x.astype(np.float32) @ LUMA)[:3]]
            for x in (original, final)]
    stats = {"survival": resaved, "shrunk": shrunk, "layers": table,
             "similarity": similarity(original.astype(np.float32) @ LUMA, final.astype(np.float32) @ LUMA),
             "structure": structure_change(original, final, args),
             "ela": [[error_level(x, q) for x in (original, final)] for q in (95, 90)],
             "kurtosis": list(zip(*fine)),
             "profile": [float(100 * b / a) if a > 0.2 else None for a, b in zip(
                 sharpness_profile(original.astype(np.float32) @ LUMA), sharpness_profile(final.astype(np.float32) @ LUMA))],
             "map": to_uint8(255 * gain / max(args.edge, args.smooth, 1e-6))}
    report(path, saved, stats, args)
    return saved, stats


def report(path, saved, stats, args):
    """Print the result, with every measurement if --verbose is on."""
    kept = "no change applied" if stats["survival"] is None else (
        f"{stats['survival']:.0f}% survives JPEG quality {args.test_quality}, {stats['shrunk']:.0f}% half size")
    print(f"{path} -> {saved}  ({kept}, {stats['similarity']:.1f}% similar to the original)")
    if args.verbose:
        for n, (levels, *left) in enumerate(stats["layers"] or []):
            cells = ["   -" if v is None else f"{v:3.0f}%" for v in left]
            name = "base" if n == LAYERS else f"{2 << n}-{4 << n} px"
            print(f"  {name:>8} changed {levels:.2f} levels, still there: red {cells[0]}  green {cells[1]}  blue {cells[2]}")
        names = ("tone distribution", "links between scales", "links between channels",
                 "co-occurrence (GLCM)", "neighbour correlation", "pixel pairs")
        for name, unit, (now, later) in zip(names, (" levels", " points", " points", "%", " points", "%"), stats["structure"]):
            if now is not None and later is not None:
                print(f"  {name} moved {now:.1f}{unit}, after the re-save {later:.1f}{unit}")
        sizes = [f"{v:.0f}" for v in stats["profile"] if v]
        print(f"  detail strength, coarse to fine, in % of the original: {' '.join(sizes)}")
        for quality, (before, after) in zip((95, 90), stats["ela"]):
            print(f"  error level (ELA {quality}): original {before:.2f}, output {after:.2f}")
        for n, (before, after) in enumerate(stats["kurtosis"]):
            if before and after:
                print(f"  kurtosis {2 << n}-{4 << n} px: original {before:.1f}, output {after:.1f}")
    if args.save_mask:
        mask_path = path.with_name(f"{path.stem}_MASK.png")
        Image.fromarray(stats["map"]).save(mask_path)
        print(f"  strength map -> {mask_path}")


def filter_file(path, args, cache=None, report=lambda done, name: None):
    """Run filter_steps to the end. Returns (output path, stats)."""
    steps = filter_steps(path, args, cache)
    while True:
        try:
            report(*next(steps))
        except StopIteration as end:
            return end.value


def show_progress(done, name):
    """Progress bar on the terminal, wiped again by the next line of output."""
    width = 24
    bar = "#" * round(done * width)
    line = f"  [{bar:<{width}}] {done:4.0%}  {name}"[:shutil.get_terminal_size().columns - 1]
    print(f"\r\033[K{line}", end="\r\033[K" if name == "Measuring the result" else "", file=sys.stderr, flush=True)


def main():
    p = argparse.ArgumentParser(description="Split an image into red, green and blue, change each on its own, merge them.")
    p.add_argument("images", nargs="+", type=Path)
    p.add_argument("--warp", type=float, default=0.4,
                   help="average movement in pixels of the smooth warp (default 0.4)")
    p.add_argument("--jitter", type=float, default=0.25,
                   help="random change of the singular values in the middle layers, 0-1 (default 0.25)")
    p.add_argument("--tones", type=float, default=2,
                   help="change of the global tone distribution in levels (default 2)")
    p.add_argument("--scales", type=float, default=0.15,
                   help="change of the link between neighbouring detail sizes, 0-1 (default 0.15)")
    p.add_argument("--channels", type=float, default=0.2,
                   help="change of the link between red, green and blue, 0-1 (default 0.2)")
    p.add_argument("--prnu", type=float, default=1,
                   help="sensor noise per colour channel, in percent of the brightness (default 1)")
    p.add_argument("--size", type=float, default=-0.5,
                   help="-1 is fine noise, 1 coarse noise, which survives better (default -0.5)")
    p.add_argument("--edge", type=float, default=1.5,
                   help="noise level at edges and busy texture (default 1.5)")
    p.add_argument("--smooth", type=float, default=0.6,
                   help="noise level in smooth areas; 0 leaves them alone (default 0.6)")
    p.add_argument("--edge-percent", type=float, default=10,
                   help="max share of pixels treated as edges (default 10)")
    p.add_argument("--layers", type=float, nargs=LAYERS, metavar="W",
                   help="strength of jitter and noise in the 2-4, 4-8, 8-16, 16-32 and 32-64 px "
                        "layers; put it after the images (default 1 1 1 1 1)")
    p.add_argument("--sharpness", type=float, default=1,
                   help="detail strength relative to the original (default 1)")
    p.add_argument("--quality", type=int, default=95,
                   help="JPEG quality of the output file (default 95)")
    p.add_argument("--test-quality", type=int, default=75,
                   help="JPEG quality used to measure survival (default 75)")
    p.add_argument("--seed", type=int, help="make the pattern repeatable")
    p.add_argument("--save-mask", action="store_true",
                   help="also write the strength map as <name>_MASK.png")
    p.add_argument("--verbose", action="store_true", help="also print every measurement")
    args = p.parse_args()
    limits = {"warp": (0, 3), "jitter": (0, 1), "tones": (0, 10), "scales": (0, 1), "channels": (0, 1), "prnu": (0, 20), "size": (-1, 1), "edge": (0, 10),
              "smooth": (0, 10), "edge_percent": (0, 100), "sharpness": (0.5, 2),
              "quality": (1, 100), "test_quality": (1, 100)}
    for name, (low, high) in limits.items():
        if not low <= getattr(args, name) <= high:
            p.error(f"--{name.replace('_', '-')} must be between {low} and {high}")

    if args.layers and not all(0 <= w <= 4 for w in args.layers):
        p.error("--layers must be between 0 and 4")

    failed = False
    progress = show_progress if sys.stderr.isatty() else lambda done, name: None
    for path in args.images:
        try:
            filter_file(path, args, report=progress)
        except ImportError as e:
            failed = True
            print(f"{path}: needs an extra package: pip install {e.name}", file=sys.stderr)
        except Exception as e:
            failed = True
            print(f"{path}: {e}", file=sys.stderr)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
