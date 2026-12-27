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
import copy
import io
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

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
SAVES = 1           # JPEG saves of the output
HIDE = 0.5          # largest fine change, as a share of the detail around it
COARSE = 4.0        # largest change of coarse detail, in levels
SCALES_MAX = 1.5    # strongest gain across scales
TEXTURE = 0.75      # how much further the warp moves busy areas
WEAKEST = 1.05      # change that must last in every layer, in levels
COLOUR = 0          # chroma subsampling of the output: 0 is full resolution
CAP_MIN = 0.8       # never limit the coarse changes to less than this
ROOM = 0.84         # share of the half-pixel similarity budget to use
TRIALS = 5          # trial versions made to find the sweet spot
EXTRA = 6           # more of them when none is inside every limit
KEEP = 16_000_000   # keep grain between runs up to this many pixels, to limit memory


# ------------------------------------------------------------------- filtering

def strips(height, width):
    """Row slices small enough for the CPU cache; much faster on big images."""
    rows = max(2, 65536 // max(width, 1) // 2 * 2)       # even, to keep Bayer order
    return [slice(top, min(top + rows, height)) for top in range(0, height, rows)]


def convolve_1d(img, kernel, axis):
    """Convolve a 2-D array with a 1-D kernel, mirroring the image at the borders."""
    r = len(kernel) // 2
    pad = [(0, 0), (0, 0)]
    pad[axis] = (r, r)
    padded = np.pad(img, pad, mode="symmetric")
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
    """0 in smooth areas, 1 at edges and in texture, given luma in 0..1.

    Detail of 2 levels RMS counts as smooth and 8 levels as fully busy.
    """
    fine = 255 * (luma - gaussian_blur(luma, 2))
    detail = np.sqrt(gaussian_blur(fine**2, 4)) + 1e-3
    texture = np.clip(np.log(detail / 2) / np.log(4), 0, 1)
    return texture * np.maximum(texture, gaussian_blur(mask.astype(np.float32), 1.5)) ** 0.5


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

def warp_mesh(size, amount, rng, texture=None):
    """Mesh for a smooth random displacement field of `amount` pixels RMS.

    Every 32-pixel cell is mapped to a slightly displaced quadrilateral. Cells
    share their corners, so nothing tears, and the field varies over roughly
    100 to 300 pixels, so straight lines stay straight to the eye. With a map of
    the `texture`, busy areas move further than smooth ones.
    """
    w, h = size
    if not amount or min(w, h) < 64:
        return None
    cell = 32
    xs, ys = (np.unique(np.append(np.arange(0, n, cell), n)) for n in (w, h))
    shape = len(ys), len(xs)
    field = []
    for _ in range(2):
        plane = sum(resize(np.clip(rng.standard_normal([-(-n // step) + 1 for n in shape], dtype=np.float32), -1.5, 1.5), shape)
                    for step in (3, 8))
        if texture is not None:
            plane = plane * resize(texture, shape) ** TEXTURE
        field.append(plane)
    dx, dy = field
    dx[:, [0, -1]] = 0                               # corners stay inside the image
    dy[[0, -1]] = 0
    for plane in field:
        # The field is linear between corners; take its size on a fine grid.
        across = np.stack([np.interp(np.arange(w), xs, line) for line in plane])
        dense = np.stack([np.interp(np.arange(0, h, 4), ys, line) for line in across[:, ::4].T])
        plane *= amount / max(float(np.sqrt((dense**2).mean())), 1e-6)
    x = np.clip(xs[None] + dx, 0, w)
    y = np.clip(ys[:, None] + dy, 0, h)
    return [((int(xs[c]), int(ys[r]), int(xs[c + 1]), int(ys[r + 1])),
             tuple(float(v[r + a, c + b]) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)) for v in (x, y)))
            for r in range(shape[0] - 1) for c in range(shape[1] - 1)]


def warp(channel, mesh):
    """Apply the mesh to one channel, a greyscale image."""
    if mesh:
        channel = channel.convert("F").transform(    # 8-bit images would be rounded down
            channel.size, Image.Transform.MESH, mesh, Image.Resampling.BICUBIC)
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
    amount = 1.49 * amount     # the fading windows and the clipping take the rest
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
    return hide(join_layers(layers), channel, local_activity([channel] * 3), 0)


# ---------------------------------------------------------------- sensor noise

# ------------------------------------------------------ whole-image statistics

def tone_curve(planes, amount, rng):
    """Move the global tone distribution along a smooth random curve.

    `amount` is the RMS change in levels. The curve is fitted to this image's
    own histogram so that mean, contrast, blacks and whites stay the same:
    nothing gets brighter, darker or hazier. All channels get the same offset at each pixel,
    so colours stay put. Black and white are pinned.
    """
    luma = sum(p * w for p, w in zip(planes, LUMA.tolist()))
    share, edges = np.histogram(np.clip(luma, 0, 255), 1024, (0, 255))
    share, t = share / luma.size, (edges[1:] + edges[:-1]) / 510
    waves = np.sin(np.pi * np.arange(1, 11)[:, None] * t)
    middle = t - (share * t).sum()
    ends = [min(np.searchsorted(np.cumsum(share), q), 1023) for q in (0.01, 0.98999)]
    # Combinations of the waves that leave the mean, the contrast, the darkest
    # and the brightest percent alone.
    limits = np.stack([waves @ share, waves @ (share * middle), *waves[:, ends].T])
    free = np.linalg.svd(limits)[2][len(limits):]
    size = lambda c: max(float(np.sqrt((c**2 * share).sum())), 1e-6)
    steepness = lambda c: float(np.abs(np.diff(c)).max()) * 1024 / 255
    # Of 256 random curves, the one that shows least: the smallest peak for the
    # same shift, and not steep. Smoother waves are more likely.
    used = share > 0.02 / 1024
    peak = lambda c: float(np.abs(c[used]).max(initial=0)) / max(float((np.abs(c) * share).sum()), 1e-6)
    odds = np.exp(-np.arange(1, 11) / 3)
    curves = [(rng.standard_normal(10) * odds) @ free.T @ free @ waves for _ in range(256)]
    curves = [c * amount / size(c) for c in curves]
    curve = min(curves, key=lambda c: peak(c) * max(1, steepness(c) / 0.3))
    curve *= min(1, 0.6 / max(steepness(curve), 1e-6))       # beyond this it shows as banding
    # The curve's own variance adds a little contrast; take that out again.
    push = np.linalg.pinv(limits) @ [0, -size(curve) ** 2 / 510, 0, 0]
    curve = curve + push @ waves
    t = np.concatenate([[0], t, [1]])
    curve = np.concatenate([[0], curve, [0]])
    offset = np.interp(luma, t * 255, curve).astype(np.float32)
    return [p + offset for p in planes]


def local_energy(bands):
    """Log of the local detail strength, over all channels of one layer."""
    return np.log(np.sqrt(gaussian_blur(sum(b**2 for b in bands), 1.5)) + 0.5)


RESCALE = (0, 0, 1, 1)


def relink_scales(layers, amount):
    """Change how strongly detail at one size predicts detail at the next.

    In photos, places with strong coarse detail also have strong fine detail.
    Each layer is scaled up or down by the local strength of the next coarser
    one, which tightens or loosens that link. The layer's total strength stays.
    """
    for n in range(LAYERS - 1):
        shape = layers[0][n].shape
        energy = resize(local_energy([c[n + 1] for c in layers]), shape)
        z = np.clip((energy - energy.mean()) / max(float(energy.std()), 1e-3), -2, 2)
        gain = np.exp(amount * RESCALE[n] * z)
        for c in layers:
            before = float(np.sqrt((c[n] ** 2).mean()))
            c[n] = c[n] * gain
            c[n] *= before / max(float(np.sqrt((c[n] ** 2).mean())), 1e-6)


# Share of the colour relinking per layer, fine to coarse, and for the base.
# JPEG strips colour changes from the finest layer; coarse ones show as a tint.
RELINK = (0, 0, 0.7, 1.2, 1.2, 0)


def relink_channels(layers, amount, rng):
    """Change the correlation between red, green and blue in every layer.

    Each layer gets the 3x3 matrix that reaches the new correlations with the
    smallest possible change to the pixels. Channel strengths stay the same.
    """
    def root(m, power):
        value, vector = np.linalg.eigh(m)
        return vector * np.maximum(value, 1e-6) ** power @ vector.T
    for n in range(LAYERS + 1):
        flat = np.stack([c[n].ravel() for c in layers]).astype(np.float64)
        mean = flat.mean(1, keepdims=True)
        cov = np.cov(flat, bias=True)
        spread = np.sqrt(np.diag(cov))
        if spread.min() < 0.1:                       # flat or single-colour
            continue
        link = np.arctanh(np.clip(cov / np.outer(spread, spread), -0.9995, 0.9995))
        shift = rng.uniform(0.6, 1.4, (3, 3)) * amount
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


def links(planes):
    """The three statistics: brightness quantiles, correlation of the local
    strength of neighbouring octaves, and Fisher z of the channel correlations
    in the octaves from 8 px up."""
    luma = sum(p * w for p, w in zip(planes, LUMA.tolist()))
    tones = np.quantile(luma[::2, ::2], np.linspace(0.01, 0.99, 99))
    bands = [octaves(p, (1, 2, 4, 8, 16)) for p in planes]
    energy = [np.log(gaussian_blur(sum(c[n] ** 2 for c in bands) / 3, 2) + 0.25) for n in range(5)]
    scales = [correlation(a, b) for a, b in zip(energy, energy[1:])]
    channels = [correlation(bands[a][n], bands[b][n]) for n in (2, 3, 4) for a, b in ((0, 1), (0, 2), (1, 2))]
    return tones, np.array(scales), np.arctanh(np.clip(channels, -0.9999, 0.9999))


def distance(a, b):
    return [float(np.abs(x - y).mean()) for x, y in zip(a, b)]


def solve_scales(planes, activity, target):
    """A first guess for the gain that moves the links between scales by `target`,
    up or down, whichever moves them more for the same change."""
    before, found = links(planes), []
    for amount in (0.4, -0.4):
        layers = [split_layers(p) for p in planes]
        relink_scales(layers, amount)
        out = [hide(join_layers(x), p, activity) for x, p in zip(layers, planes)]
        found.append((distance(before, links(out))[1], amount))
    moved, amount = max(found)
    return amount * float(np.clip(target / max(moved, 1e-3), 0.1, 1.5))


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


def tables(quality):
    """Standard JPEG quantisation tables; unlike Pillow's setting, `quality` may
    be a fraction, which matters above 90 where a step is large."""
    scale = 5000 / quality if quality < 50 else 200 - 2 * quality
    return [np.clip((np.array(t) * scale + 50) // 100, 1, 255).astype(int).tolist() for t in STANDARD]


def standard_tables():
    """The tables of quality 50, which are the ones in the JPEG standard."""
    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, "JPEG", quality=50)
    found = Image.open(buf).quantization
    return found[0], found[1]


STANDARD = standard_tables()


def resave(pixels, *qualities, colour=2):
    """Pixels after saving as JPEG once per quality, with 4:2:0."""
    for quality in qualities:
        buf = io.BytesIO()
        Image.fromarray(pixels).save(buf, "JPEG", qtables=tables(quality), subsampling=colour)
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
    plain = resave(original, *[args.quality] * SAVES, colour=COLOUR)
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
    before = resave(original, *[args.quality] * SAVES, colour=COLOUR)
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


def hide(changed, plain, activity, free=4, cap=COARSE):
    """Keep changes of fine detail in proportion to the detail that is there.

    Texture hides a change, a clean area beside an edge does not: there it would
    show as an echo of the edge. Changes coarser than about 4 x `free` px pass; with
    0, none do.
    """
    change = changed - plain
    coarse = gaussian_blur(change, free) if free else np.float32(0)
    limit = HIDE * activity
    return plain + cap * np.tanh(coarse / cap) + limit * np.tanh((change - coarse) / limit)


def local_activity(planes):
    """RMS of the fine detail around each pixel, in levels."""
    luma = sum(p * w for p, w in zip(planes, LUMA.tolist()))
    fine = luma - gaussian_blur(luma, 2)
    return np.sqrt(gaussian_blur(fine**2, 1.5) + 0.25)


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
PROFILE = (np.arange(24) + 0.5) * (0.7 - 1 / 32) / 24 + 1 / 32   # cycles per pixel: 32 px to 1.4 px


def sharpness_profile(luma):
    """Strength of the detail at every size, coarse to fine, in any direction."""
    taper = np.hanning(luma.shape[0] + 2)[1:-1, None] * np.hanning(luma.shape[1] + 2)[None, 1:-1]
    power = np.abs(np.fft.rfft2((luma - luma.mean()) * taper.astype(np.float32))) ** 2
    step = PROFILE[1] - PROFILE[0]
    nearest = np.rint((frequencies(luma.shape) - PROFILE[0]) / step).astype(int).ravel()
    inside = (nearest >= 0) & (nearest < len(PROFILE))
    total = np.bincount(nearest[inside], power.ravel()[inside], len(PROFILE))
    count = np.bincount(nearest[inside], minlength=len(PROFILE))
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


def octaves(luma, sigmas=(1, 2, 4)):
    """Octaves of detail, fine to coarse. Kurtosis is measured on the first three."""
    steps = [luma] + [gaussian_blur(luma, sigma) for sigma in sigmas]
    return [a - b for a, b in zip(steps, steps[1:])]


def match_saved(merged, original, args, window):
    """Correct the merged channels, in place, for what saving as JPEG does to the
    kurtosis and the strength of the detail. The correction is found on the
    measuring window, with trial saves, and is the same for all channels."""
    if min(merged.shape[:2]) < 32:
        return
    luma = original.astype(np.float32) @ LUMA
    wanted = sharpness_profile(luma) * args.sharpness ** np.minimum(PROFILE * 4, 1)
    heavy = [kurtosis(b) for b in octaves(luma)]
    part, gains, powers = merged[window], np.ones(len(PROFILE)), np.ones(3)

    def correct(x):
        y = x @ LUMA
        bands = split_layers(y)
        shaped = join_layers([reshape(b, powers[n]) if n < 3 else b for n, b in enumerate(bands)])
        fixed = apply_profile(shaped, gains)
        return x + (hide(fixed, y, local_activity([y] * 3)) - y)[..., None]

    for _ in range(4):
        saved = resave(to_uint8(correct(part)), *[args.quality] * SAVES, colour=COLOUR).astype(np.float32) @ LUMA
        gains = np.clip(gains * (wanted + 0.05) / (sharpness_profile(saved) + 0.05), 0.6, 1.6)
        for n, band in enumerate(octaves(saved)):
            got = kurtosis(band)
            if got and heavy[n]:
                # Kurtosis grows roughly with the square of the power.
                powers[n] = np.clip(powers[n] * (heavy[n] / got) ** 0.5, 0.7, 1.4)
    merged[:] = correct(merged)
    # Contrast last: one straight line through the mean.
    saved = resave(to_uint8(merged[window]), *[args.quality] * SAVES, colour=COLOUR).astype(np.float32) @ LUMA
    extra = float(np.clip(luma.std() / max(saved.std(), 1e-3), 0.97, 1.03)) - 1
    merged += (extra * (merged @ LUMA - saved.mean()) + luma.mean() - saved.mean())[..., None]


def match_kurtosis(channel, wanted, window=np.s_[:, :]):
    """Reshape one channel's finest layers until they have the `wanted` kurtosis.

    Every value x becomes sign(x) * |x|**p, rescaled to the same RMS. A power
    above 1 sharpens strong detail against weak detail and raises kurtosis.
    The powers are found on the measuring window. Splitting the result again
    mixes the layers a little, so a few rounds are needed.
    """
    part = split_layers(channel[window])
    usable = [n for n, k in enumerate(wanted) if k is not None and kurtosis(part[n]) is not None]
    powers, aim = {n: 1.0 for n in usable}, dict(enumerate(wanted))
    curves = {n: moments(part[n]) for n in usable}
    for _ in range(20):
        for n in usable:
            powers[n] = solve_power(curves[n], aim[n])
        got = split_layers(join_layers([reshape(x, powers.get(n, 1)) for n, x in enumerate(part)]))
        got = {n: kurtosis(got[n]) or wanted[n] for n in usable}
        if all(abs(got[n] / wanted[n] - 1) < 0.005 for n in usable):
            break
        for n in usable:
            aim[n] = float(np.clip(aim[n] * wanted[n] / got[n], wanted[n] / 6, wanted[n] * 6))
    return join_layers([reshape(x, powers.get(n, 1)) for n, x in enumerate(split_layers(channel))])


def moments(band):
    """A histogram of log|x|. It gives the kurtosis for any power without going
    back to the pixels: the n-th moment of |x|**p is the mean of exp(n * p * log|x|)."""
    x = np.abs(band.ravel())
    count, edges = np.histogram(np.log(x[x > 1e-3]), bins=2000, range=(-7, 7))
    return count / x.size, (edges[1:] + edges[:-1]) / 2


def solve_power(curve, target):
    share, log_x = (x[curve[0] > 0] for x in curve)      # empty bins would overflow
    moment = lambda k: (share * np.exp(k * log_x)).sum()
    low, high = 0.4, 4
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


# The steps of one build, with their rough share of the running time.
STEPS = [(f"{c}: {n}", t) for c in CHANNELS for n, t in (("warping", 5), ("jittering the middle layers", 25))]
STEPS += [("All channels: moving the tones", 8), ("All channels: relinking scales and colours", 50)]
STEPS += [(f"{c}: {n}", t) for c in CHANNELS for n, t in (("finding edges", 20), ("adding sensor noise", 16),
                                                          ("matching kurtosis", 16), ("matching sharpness", 12))]
STEPS += [("Merging", 25)]


def build(split, original, window, args, amounts, seed, cache):
    """Make the filtered image. Yields the name of each step as it starts and
    returns (merged channels, strength map)."""
    shape = split[0].size[::-1]
    names = iter([n for n, _ in STEPS])
    mesh = warp_mesh(shape[::-1], amounts.warp, np.random.default_rng([seed, 8, amounts.draw]), amounts.texture)
    planes = []
    for c in range(3):
        yield next(names)
        plane = warp(split[c], mesh)
        yield next(names)
        planes.append(jitter_layers(plane, argparse.Namespace(**{**vars(args), "jitter": amounts.jitter}), seed))

    yield next(names)
    if amounts.tones:
        planes = tone_curve(planes, amounts.tones, np.random.default_rng([seed, 10, amounts.draw]))
    yield next(names)
    if amounts.scales or amounts.channels:
        layers = [split_layers(p) for p in planes]
        relink_scales(layers, amounts.scales)
        if amounts.channels:
            relink_channels(layers, amounts.channels, np.random.default_rng([seed, 12, amounts.draw]))
        activity = local_activity(planes)
        planes = [hide(join_layers(x), p, activity, cap=amounts.cap) for x, p in zip(layers, planes)]
        del layers
    planes = [np.clip(p, 0, 255) for p in planes]
    activity = local_activity(planes)

    merged, total = np.empty((*shape, 3), np.float32), 0
    for c, base in enumerate(planes):
        yield next(names)
        gain = amounts.noise * strength_map(
            busyness(base / 255, edge_mask(base / 255, 1, args.edge_percent)), args)
        total = total + gain / 3
        yield next(names)
        key = seed, c, shape, args.size, str(args.layers)
        if key not in cache:
            cache[key] = prnu_pattern(shape, args, seed, c)
        plane = add_prnu(base, cache[key], gain, args)
        yield next(names)
        own = original[..., c].astype(np.float32)
        plane = match_kurtosis(plane, [kurtosis(b) for b in split_layers(own)[:3]], window)
        yield next(names)
        plane = match_sharpness(plane, sharpness_profile(own), args, window)
        merged[..., c] = hide(plane, base, activity, cap=amounts.cap)
    yield next(names)
    if max(amounts.lift) > 1:
        # Strengthen the change itself in the layers where too little would last.
        change = sum((merged[..., c] - np.asarray(split[c], np.float32)) * w for c, w in enumerate(LUMA.tolist()))
        change = split_layers(change)
        merged += join_layers([x * np.float32(k - 1) for x, k in zip(change, amounts.lift)])[..., None]
        del change
    match_saved(merged, original, args, window)
    return merged, total


def visible(a, b):
    """99th percentile of the CIELAB difference in smooth areas, as the eye sees
    it; about 2.3 is just noticeable."""
    def lab(x):
        x = x.astype(np.float32) / 255
        x = np.where(x > 0.04045, ((x + 0.055) / 1.055) ** 2.4, x / 12.92)
        xyz = x @ np.float32([[0.4339, 0.2126, 0.0177], [0.3762, 0.7152, 0.1095], [0.1899, 0.0722, 0.8729]])
        f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
        return np.stack([116 * f[..., 1], 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)
    luma = a.astype(np.float32) @ LUMA
    smooth = gaussian_blur((luma - gaussian_blur(luma, 2)) ** 2, 4) < 4
    if smooth.mean() < 0.01:
        return 0.0
    change = lab(b) - lab(a)
    size = sum(gaussian_blur(change[..., c], 1) ** 2 for c in range(3))
    return float(np.sqrt(np.percentile(size[smooth], 99)))


def clean_strips(pixels):
    """The smooth strips 4 to 12 px beside strong edges, where an echo of the
    edge would show, and the strength of the detail there."""
    y = pixels.astype(np.float32) @ LUMA
    gy, gx = np.gradient(gaussian_blur(y, 1))
    edges = Image.fromarray(np.uint8(np.hypot(gx, gy) >= 12))
    near, far = (np.asarray(edges.filter(ImageFilter.MaxFilter(n))) > 0 for n in (7, 25))
    detail = strip_detail(pixels)
    strip = far & ~near & (np.sqrt(gaussian_blur(detail, 1.5)) < 2.5)
    return strip, float(np.sqrt(detail[strip].mean())) if strip.sum() >= 500 else 0


def strip_detail(pixels):
    planes = np.moveaxis(pixels.astype(np.float32), 2, 0)
    return sum((p - gaussian_blur(p, 2)) ** 2 for p in planes) / 3


def block_grid(pixels, smooth):
    """Mean step across the 8 px JPEG block borders in smooth areas, over the mean
    step elsewhere."""
    y, ratios = pixels.astype(np.float32) @ LUMA, []
    for v, m in ((y, smooth), (y.T, smooth.T)):
        step, use = np.abs(np.diff(v, axis=1)), m[:, 1:] & m[:, :-1]
        border = np.zeros_like(use)
        border[:, 7::8] = True
        if (use & border).sum() < 200:
            return 0
        ratios.append(step[use & border].mean() / max(step[use & ~border].mean(), 1e-6))
    return float(max(ratios))


def sweet_spot(split, original, texture, args, seed, cache):
    """Find the strongest change that stays invisible in this photo.

    Builds trial versions of the centre, saves and measures them, and corrects
    the amounts. Yields once per trial and returns the amounts; also lowers
    `args.quality` where the photo needs it.
    """
    grey = lambda x: x.astype(np.float32) @ LUMA
    planes = lambda x: list(np.moveaxis(x.astype(np.float32), 2, 0))
    again = resave(original, 75)
    before = links(planes(again))
    usual = distance(links(planes(original)), before)       # what a plain save does
    goal = args.tones * usual[0], min(args.scales * usual[1], 0.05), args.channels * usual[2]
    # Nobody can see a photo move by half a pixel: that is the similarity to keep.
    img = Image.fromarray(original)
    shifted = np.asarray(img.transform(img.size, Image.Transform.AFFINE, (1, 0, 0.5, 0, 1, 0), Image.Resampling.BICUBIC))
    allowed = ROOM * (100 - similarity(grey(original), grey(shifted)))
    a = argparse.Namespace(warp=min(args.warp, 0.2), tones=1.25 * goal[0], scales=0, channels=goal[2],
                           cap=COARSE, draw=0, noise=1.0, jitter=args.jitter, lift=np.ones(LAYERS + 1), texture=texture)
    if min(original.shape[:2]) < 32 or grey(original).std() < 0.5:
        return a                                     # too small or too flat to measure
    parts = [Image.fromarray(original[..., c]) for c in range(3)]
    if goal[1]:
        x = planes(original)
        a.scales = solve_scales(x, local_activity(x), goal[1])
    everything = np.s_[:, :]
    own_ela = [(q, error_level(original, q)) for q in (95, 90)]
    best, limit, profile = (np.inf, 0, None, None), SCALES_MAX, sharpness_profile(grey(original))
    heavy = [kurtosis(b) for b in octaves(grey(original))]
    y = grey(original)
    smooth = gaussian_blur((y - gaussian_blur(y, 2)) ** 2, 4) < 4
    plain_grid = block_grid(resave(original, 95), smooth)
    ease, (strip, clean) = 1.0, clean_strips(original)
    for trial in range(TRIALS + EXTRA):
        if trial >= TRIALS and best[0] == 0 and (best[1] == 0 or trial > TRIALS + 3):
            break
        if trial >= TRIALS and trial % 2 and best[0]:            # other random curves may show less
            a.draw += 1
        yield trial
        used = copy.deepcopy(a), args.quality
        steps = build(parts, original, everything, args, a, seed, cache)
        while True:
            try:
                next(steps)
            except StopIteration as end:
                merged = end.value[0]
                break
        out = resave(to_uint8(merged), *[args.quality] * SAVES, colour=COLOUR)
        got = distance(before, links(planes(resave(out, 75))))
        seen = visible(original, out)
        if seen > 2.1 and trial:
            ease = max(0.78, ease - 0.08)            # mostly the colours: settle for less
        if a.tones:
            a.tones *= np.clip(goal[0] / got[0], 0.6, 1.6)
        if a.channels:
            a.channels *= np.clip(ease * goal[2] / got[2], 0.6, 1.6)
        # How far is this trial outside the limits? Each part is 0 when inside.
        now = grey(out)
        sharp = np.abs(sharpness_profile(now) / np.maximum(profile, 1e-3) - 1)[profile > 3].max(initial=0)
        tails = max(abs(kurtosis(b) / k - 1) if k else 0 for b, k in zip(octaves(now), heavy))
        rise = np.percentile(now, 1) - np.percentile(grey(original), 1)
        ela = max(error_level(out, q) - e for q, e in own_ela)
        lost = 100 - similarity(grey(original), now)
        echo = np.sqrt(strip_detail(out)[strip].mean()) / clean if clean else 0
        uneven = max(0, sharp / 0.045 - 1) + max(0, tails / 0.09 - 1) + max(0, rise - 0.9)
        short = sum(max(0, 0.9 - g / max(w, 1e-9)) for g, w in ((got[0], goal[0]), (got[2], 0.85 * goal[2])) if w)
        made, kept = out.astype(np.float32) - original, resave(out, 75).astype(np.float32) - again
        short += max(0, 0.76 - float((made * kept).sum() / max((made**2).sum(), 1e-6))) * 3
        made, kept = split_layers(made @ LUMA), split_layers(kept @ LUMA)
        lasts = [float((x * y).mean() / max(np.sqrt((x**2).mean()), 1e-6)) for x, y in zip(made, kept)]
        short += max(0, 0.9 - min(*lasts[2:LAYERS], lasts[LAYERS] / 0.7))
        if plain_grid:
            short += 2 * max(0, block_grid(out, smooth) / plain_grid - 1.08)
        outside = uneven + 3 * max(0, echo - 1.13) + max(0, seen / 2.2 - 1) + max(0, ela) + 2 * max(0, lost / allowed * ROOM - 0.9) + short
        # The links between scales come last: many photos cannot reach the goal.
        loose = max(0, 0.9 - got[1] / goal[1]) if goal[1] else 0
        if (outside, loose) <= best[:2]:
            best = outside, loose, *used
        crowded = seen > 2.2 or got[2] < 0.76 * goal[2]
        if uneven or (crowded and trial > 3):        # the other controls were not enough
            limit = 0.8 * min(limit, abs(a.scales))
        elif outside == 0:
            limit *= 1.15
        if a.scales:
            a.scales = np.clip(a.scales * np.clip(goal[1] / max(got[1], 1e-3), 0.6, 1.7), -limit, limit)
        if echo > 1.12:
            a.jitter *= 0.6
            a.noise *= 0.7
        # Error level analysis must not show more than it does for the original.
        over = ela + 0.06
        if over > 0:
            args.quality = max(90, args.quality - over)
        if seen > 2:
            a.cap = max(CAP_MIN, a.cap * max(0.5, (1.9 / seen) ** 2))
            a.noise *= max(0.6, (1.9 / seen) ** 1.5)
        for n in range(LAYERS + 1):
            need = WEAKEST * (1 if n < LAYERS else 0.7)
            if n >= 2:
                a.lift[n] = np.clip(a.lift[n] * need / max(lasts[n], 0.1), 1, 3)
        if a.warp:
            mesh = warp_mesh(parts[0].size, a.warp, np.random.default_rng([seed, 8, a.draw]), texture)
            moved = np.stack([warp(p, mesh) for p in parts], -1)
            own = max(100 - similarity(grey(original), moved @ LUMA), 0.05)
            spare = allowed - lost
            a.warp = min(args.warp, a.warp * float(np.clip((own + spare) / own, 0.1, 4)) ** 0.5)
    a, args.quality = best[2:]
    return a


def filter_steps(path, args, cache=None):
    """Filter one file. Yields (share done, step name) as each step starts.

    A generator, so a caller can show progress or stop early. Its return value
    is (output path, stats). Pass the same dict as `cache` between calls on the
    same file to save some time.
    """
    cache = {} if cache is None else cache
    args = argparse.Namespace(**vars(args))          # the search may lower the quality
    seed = args.seed
    if seed is None:
        seed = int(np.random.SeedSequence().generate_state(1)[0])
    if cache.get("path") != str(path):
        cache.clear()
        yield 0.0, "Splitting the channels"
        source, opts = read_source(path)
        grey = np.asarray(source.convert("L"), np.float32)
        small = [max(2, n // 32) for n in grey.shape]
        detail = np.asarray(Image.fromarray((grey - gaussian_blur(grey, 2)) ** 2).resize(small[::-1], Image.Resampling.BOX))
        detail = np.sqrt(gaussian_blur(detail, 1.0))
        cache.update(source=(source, opts, source.split()), path=str(path), patterns={},
                     texture=np.clip(detail / max(float(detail.mean()), 1e-3), 0.2, 3))
    source, opts, split = cache["source"]
    shape = source.size[::-1]
    window = centre_window(shape)
    original = np.asarray(source)[window]
    patterns = cache["patterns"] = {k: v for k, v in cache["patterns"].items() if k[3:] == (args.size, str(args.layers))}

    trial = 270 * min(1, SAMPLE**2 / (shape[0] * shape[1]))
    plan = [t for _, t in STEPS]
    total = TRIALS * trial + sum(plan) + 60
    search = sweet_spot(split, original, cache["texture"], args, seed, patterns)
    while True:
        try:
            k = next(search)
            yield min(k, TRIALS) * trial / total, f"Finding the sweet spot, trial {k + 1}"
        except StopIteration as end:
            amounts = end.value
            break
    steps, done = build(split, original, window, args, amounts, seed, patterns), TRIALS * trial
    while True:
        try:
            name = next(steps)
            yield done / total, name
            done += dict(STEPS)[name]
        except StopIteration as end:
            merged, gain = end.value
            break
    if merged.size > 3 * KEEP:
        patterns.clear()

    yield done / total, "Saving the JPG"
    out = np.clip(merged[window], 0, 255)
    pixels = to_uint8(merged)
    pixels = resave(pixels, *[args.quality] * (SAVES - 1), colour=COLOUR)
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, "JPEG", qtables=tables(args.quality), subsampling=COLOUR, **opts)
    final = np.asarray(Image.open(buf).convert("RGB"))[window]
    saved = path.with_name(f"{path.stem}_FILTER.jpg")
    saved.write_bytes(buf.getvalue())

    yield 1 - 50 / total, "Measuring the result"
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
    p.add_argument("--warp", type=float, default=0.6,
                   help="largest average movement in pixels of the smooth warp; less where it would show (default 0.6)")
    p.add_argument("--jitter", type=float, default=0.25,
                   help="random change of the singular values in the middle layers, 0-1 (default 0.25)")
    p.add_argument("--tones", type=float, default=3.8,
                   help="change of the global tone distribution, in times what a q75 save does (default 3.8)")
    p.add_argument("--scales", type=float, default=3.5,
                   help="change of the link between neighbouring detail sizes, in times what a q75 save does (default 3.5)")
    p.add_argument("--channels", type=float, default=4.2,
                   help="change of the link between red, green and blue, in times what a q75 save does (default 4.2)")
    p.add_argument("--prnu", type=float, default=1,
                   help="sensor noise per colour channel, in percent of the brightness (default 1)")
    p.add_argument("--size", type=float, default=1,
                   help="-1 is fine noise, 1 coarse noise, which survives better (default 1)")
    p.add_argument("--edge", type=float, default=3,
                   help="noise level at edges and busy texture (default 3)")
    p.add_argument("--smooth", type=float, default=0.2,
                   help="noise level in smooth areas; 0 leaves them alone (default 0.2)")
    p.add_argument("--edge-percent", type=float, default=10,
                   help="max share of pixels treated as edges (default 10)")
    p.add_argument("--layers", type=float, nargs=LAYERS, metavar="W",
                   help="strength of jitter and noise in the 2-4, 4-8, 8-16, 16-32 and 32-64 px "
                        "layers; put it after the images (default 1 1 1 1 1)")
    p.add_argument("--sharpness", type=float, default=1,
                   help="detail strength relative to the original (default 1)")
    p.add_argument("--quality", type=float, default=95,
                   help="highest JPEG quality of the output file; lower where the photo needs it (default 95)")
    p.add_argument("--test-quality", type=int, default=75,
                   help="JPEG quality used to measure survival (default 75)")
    p.add_argument("--seed", type=int, help="make the pattern repeatable")
    p.add_argument("--save-mask", action="store_true",
                   help="also write the strength map as <name>_MASK.png")
    p.add_argument("--verbose", action="store_true", help="also print every measurement")
    args = p.parse_args()
    limits = {"warp": (0, 3), "jitter": (0, 1), "tones": (0, 10), "scales": (0, 10), "channels": (0, 10), "prnu": (0, 20), "size": (-1, 1), "edge": (0, 10),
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
