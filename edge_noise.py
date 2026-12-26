#!/usr/bin/env python3
"""Hide tiny changes in every frequency layer of an image, luma and colour.

Pipeline
  1. Resampling         scale up (or down) and back to the original size
  2. Camera colour      Bayer mosaic, demosaic and 3x3 colour-correction matrix,
                        blended with the resampled image
  3. Structure          the image is split into five detail layers and a base;
                        each gets its own channel rotation, rank remapping,
                        directional shift, patch swaps and new neighbour
                        correlation, then all are recombined
  4. Spatial filtering  Gaussian low-pass, Sobel gradient, high-pass residual
  5. Logical masking    edge = (gradient is strong) AND (high-pass is strong)
  6. Layers             soft grain in five octaves, fine to coarse, made at its
                        own size, resampled up and combined in Y, Cb and Cr;
                        stronger at edges and texture, faded near black and white
  7. Sharpness          detail of every size gets back the strength it had in
     and kurtosis       the original, and the three finest layers are reshaped until they are as
                        heavy-tailed as in the original
  8. JPEG output        saved a few times at one quality until it settles, which
                        keeps error levels (ELA) low, as <name>_FILTER.jpg; then
                        re-saved in memory at --test-quality to measure how much
                        of each layer is left

    python edge_noise.py photo.png            ->  photo_FILTER.jpg
    python edge_noise.py *.png --strength 1.5 --balance 0.6 --save-mask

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
SUBSAMPLING = {"full": 0, "half": 2}   # JPEG 4:4:4 and 4:2:0
KEEP = 16_000_000   # keep grain between runs up to this many pixels, to limit memory


# ---------------------------------------------------------------- filtering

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


# ------------------------------------------------------------------ masking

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


# ----------------------------------------------------------- camera pipeline

# Typical camera-RGB to linear-sRGB matrix. Rows sum to 1, so greys stay grey.
CCM = [[1.60, -0.45, -0.15],
       [-0.25, 1.55, -0.30],
       [0.00, -0.55, 1.55]]

# Demosaic kernels, named by where the missing colour's nearest samples sit
# relative to the pixel: "cross" (green at red/blue), "row" (left and right;
# transposed for above and below) and "diagonal" (red at blue, blue at red).
KERNELS = {
    "bilinear": {
        "cross": np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]]) / 4,
        "row": np.array([[0, 0, 0], [1, 0, 1], [0, 0, 0]]) / 2,
        "diagonal": np.array([[1, 0, 1], [0, 0, 0], [1, 0, 1]]) / 4,
    },
    # Malvar, He and Cutler (2004): bilinear plus a Laplacian correction taken
    # from the colour that was measured at the pixel.
    "malvar": {
        "cross": np.array([[0, 0, -1, 0, 0], [0, 0, 2, 0, 0], [-1, 2, 4, 2, -1],
                           [0, 0, 2, 0, 0], [0, 0, -1, 0, 0]]) / 8,
        "row": np.array([[0, 0, 0.5, 0, 0], [0, -1, 0, -1, 0], [-1, 4, 5, 4, -1],
                         [0, -1, 0, -1, 0], [0, 0, 0.5, 0, 0]]) / 8,
        "diagonal": np.array([[0, 0, -1.5, 0, 0], [0, 2, 0, 2, 0], [-1.5, 0, 6, 0, -1.5],
                              [0, 2, 0, 2, 0], [0, 0, -1.5, 0, 0]]) / 8,
    },
}


def convolve_site(padded, kernel, y, x, shape):
    """Convolve with a small symmetric kernel at every second row and column.

    `padded` has 2 extra pixels on each side; (y, x) is the first site.
    """
    r = len(kernel) // 2
    out = np.zeros(shape, padded.dtype)
    for ky, kx in np.argwhere(kernel):
        top, left = y + 2 - r + ky, x + 2 - r + kx
        out += float(kernel[ky, kx]) * padded[top::2, left::2][:shape[0], :shape[1]]
    return out


def bayer_sites(pattern, y, x):
    """Slices of the pixels at offset (y, x) of the 2x2 tile, and their colour."""
    return (slice(y, None, 2), slice(x, None, 2)), "RGB".index(pattern[2 * y + x])


def mosaic(rgb, pattern):
    """Keep one colour per pixel, as a sensor behind a Bayer filter does."""
    raw = np.empty(rgb.shape[:2], rgb.dtype)
    for y, x in np.ndindex(2, 2):
        site, colour = bayer_sites(pattern, y, x)
        raw[site] = rgb[site][..., colour]
    return raw


def demosaic(padded, pattern, method):
    """Interpolate the two missing colours. `padded` has 2 extra pixels a side."""
    k = KERNELS[method]
    raw = padded[2:-2, 2:-2]
    out = np.empty((*raw.shape, 3), raw.dtype)
    for y, x in np.ndindex(2, 2):
        site, colour = bayer_sites(pattern, y, x)
        out[(*site, colour)] = raw[site]
        fill = lambda kernel: convolve_site(padded, kernel, y, x, raw[site].shape)
        if colour == 1:
            beside = "RGB".index(pattern[2 * y + (1 - x)])
            out[(*site, beside)] = fill(k["row"])
            out[(*site, 2 - beside)] = fill(k["row"].T)
        else:
            out[(*site, 1)] = fill(k["cross"])
            out[(*site, 2 - colour)] = fill(k["diagonal"])
    return out


def table(function):
    """function(x) for x in 0..1, tabulated; powers are slow on big images."""
    return function(np.linspace(0, 1, 65536)).astype(np.float32)


def lookup(table, x):
    return table[(np.clip(x, 0, 1) * 65535 + 0.5).astype(np.uint16)]


def to_linear(v):
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def from_linear(v):
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - 0.055)


def camera_colour(rgb, args):
    """sRGB -> camera RGB -> Bayer mosaic -> demosaic -> CCM -> sRGB (0..255)."""
    if args.demosaic == "off" or args.camera == 0:
        return rgb
    # The matrix is undone before the mosaic and applied after it, so overall
    # colours hold while interpolation errors get mixed between the channels.
    ccm = np.eye(3) + args.ccm_strength * (np.reshape(args.ccm or CCM, (3, 3)) - np.eye(3))
    to_camera = np.linalg.inv(ccm).T.astype(np.float32)
    from_camera = ccm.T.astype(np.float32)

    decode, encode = table(to_linear), table(from_linear)
    raw = np.empty(rgb.shape[:2], np.float32)
    for rows in strips(*raw.shape):
        raw[rows] = mosaic(lookup(decode, rgb[rows] / 255) @ to_camera, args.bayer)
    raw = np.pad(raw, 2, mode="reflect")             # reflect keeps Bayer order
    out = np.empty_like(rgb)
    for rows in strips(*rgb.shape[:2]):
        part = raw[rows.start:rows.stop + 4]
        v = lookup(encode, demosaic(part, args.bayer, args.demosaic) @ from_camera)
        out[rows] = rgb[rows] + args.camera * (v * 255 - rgb[rows])
    return out


# ---------------------------------------------------------------- structure

def resize(planes, shape):
    """Resample a float array (H, W) or (H, W, C) to `shape`."""
    if planes.ndim == 2:
        return np.asarray(Image.fromarray(planes).resize(shape[::-1], Image.Resampling.BICUBIC))
    return np.stack([resize(planes[..., c], shape) for c in range(planes.shape[2])], axis=-1)


def smooth_map(plane, sigma):
    """A blur worked out at a quarter of the size, for maps that vary slowly."""
    small = [max(1, -(-n // 4)) for n in plane.shape]
    return np.maximum(resize(gaussian_blur(resize(plane, small), sigma / 4), plane.shape), 0)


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


def rotate_channels(rgb, degrees):
    """Multiply [R, G, B] by a near-identity matrix built from the layer's PCA.

    Rotates around the grey axis, so greys stay grey, and slightly stretches the
    second principal component against the third. Both act around the mean.
    """
    pixels = rgb.reshape(-1, 3)
    if not degrees or len(pixels) < 2:
        return rgb
    pixels = pixels[::max(1, len(pixels) // 200_000)]
    mean = pixels.mean(0)
    _, axes = np.linalg.eigh(np.cov(pixels.T.astype(np.float64)) + 1e-9 * np.eye(3))
    stretch = axes @ np.diag([1 - 0.02 * degrees, 1 + 0.02 * degrees, 1]) @ axes.T

    angle = np.radians(degrees)
    k = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]]) / np.sqrt(3)      # Rodrigues
    rotation = np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k
    matrix = (rotation @ stretch).astype(np.float32)
    out = np.empty_like(rgb)
    for rows in strips(*rgb.shape[:2]):
        out[rows] = (rgb[rows] - mean) @ matrix.T + mean
    return out


def remap_ranks(rgb, amount, rng, base):
    """Local histogram specification towards each window's own, altered CDF.

    A pixel at rank u of its window takes the value found at a nearby rank. In
    the base every rank moves the same way, which shifts tones. In a detail band
    ranks move away from or towards the median, which reshapes texture without
    changing brightness. Windows are blended, so no borders appear.
    """
    if not amount:
        return rgb
    # Detail bands are centred on 0 and small, so give them finer histogram bins.
    tile, scale, offset = (8, 1, 0) if base else (64, 4, 128)
    luma = np.clip((rgb @ LUMA) * scale + offset, 0, 255)
    h, w = luma.shape
    rows, cols = -(-h // tile), -(-w // tile)
    values = np.arange(256)
    moves = np.zeros((rows, cols, 256), np.float32)
    for y, x in np.ndindex(rows, cols):
        window = luma[y * tile:(y + 1) * tile, x * tile:(x + 1) * tile]
        histogram = np.bincount(window.astype(np.uint8).ravel(), minlength=256)
        cdf = np.cumsum(histogram) / window.size
        shift = amount * rng.choice([-1, 1]) * rng.uniform(0.5, 1) * 4 * cdf * (1 - cdf)
        if not base:
            shift *= 2 * (2 * cdf - 1)
        inside = histogram > 0
        target = np.interp(cdf + shift, cdf[inside], values[inside])
        # The cap keeps pixels from jumping across gaps between two tones.
        move = np.where((cdf > 0) & (cdf < 1), np.clip(target - values, -8, 8), 0)
        moves[y, x] = np.convolve(move, np.ones(9) / 9, mode="same")
    if base:                                         # black stays black, white stays white
        moves *= np.clip(np.minimum(values, 255 - values) / 64, 0, 1).astype(np.float32)

    level = luma.astype(np.uint8)
    fy, fx = (np.arange(h) + 0.5) / tile - 0.5, (np.arange(w) + 0.5) / tile - 0.5
    y0, x0 = np.floor(fy).astype(int), np.floor(fx).astype(int)
    wy, wx = (fy - y0).astype(np.float32)[:, None], (fx - x0).astype(np.float32)[None]
    out = np.empty_like(rgb)
    flat = moves.ravel()
    for part in strips(h, w):
        change = np.zeros_like(luma[part])
        for dy, dx in np.ndindex(2, 2):
            weight = (wy[part] if dy else 1 - wy[part]) * (wx if dx else 1 - wx)
            yy, xx = np.clip(y0[part] + dy, 0, rows - 1)[:, None], np.clip(x0 + dx, 0, cols - 1)[None]
            change += weight * flat[(yy * cols + xx) * 256 + level[part]]
        out[part] = rgb[part] + change[..., None] / scale
    return out


def gradients(plane):
    p = np.pad(plane, 1, mode="edge")
    return (p[1:-1, 2:] - p[1:-1, :-2]) / 2, (p[2:, 1:-1] - p[:-2, 1:-1]) / 2


def shift_along_structure(rgb, amount, rng):
    """Move detail by up to about `amount` pixels across the local edge direction.

    The direction comes from the structure tensor (Gxx, Gxy, Gyy). How far and
    which way varies smoothly over the image, so gradients change but lines
    don't break.
    """
    if not amount:
        return rgb
    gx, gy = gradients(rgb @ LUMA)
    # Distances vary smoothly, so half size is enough to work them out.
    full = gx.shape
    half = [(n + 1) // 2 for n in full]
    gxx, gxy, gyy = (gaussian_blur(resize(g, half), 1) for g in (gx * gx, gx * gy, gy * gy))
    across, along = gxx - gyy, 2 * gxy
    size = np.sqrt(across**2 + along**2)
    strength = size / np.maximum(gxx + gyy + 1, 1)                 # 1 on clean edges
    wander = np.clip(grain_layer(half, 3, rng) + grain_layer(half, 2, rng), -2, 2) / 2
    reach = amount * strength * wander
    # Half-angle formulas for the tensor's main direction.
    cosine = np.where(size > 0, across / np.maximum(size, 1e-12), 1)
    dx = resize(reach * np.sqrt(np.maximum(1 + cosine, 0) / 2), full)
    dy = resize(reach * np.sqrt(np.maximum(1 - cosine, 0) / 2) * np.where(along < 0, -1, 1).astype(np.float32), full)
    out = np.empty_like(rgb)
    padded = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode="edge")
    for rows in strips(*full):
        near = padded[rows.start:rows.stop + 2]
        gx, gy = near[1:-1, 2:] - near[1:-1, :-2], near[2:, 1:-1] - near[:-2, 1:-1]
        # First-order sub-pixel shift.
        out[rows] = rgb[rows] + dx[rows][..., None] / 2 * gx + dy[rows][..., None] / 2 * gy
    return out


def relate_pixels(rgb, amount, rng):
    """Change how each pixel of a layer relates to its neighbours and channels.

    Every pixel moves towards its neighbours along one axis and away from them
    along the other, so correlation rises one way and falls the other way
    instead of the layer getting softer or harsher. The share differs per colour
    channel and drifts over the image, which also loosens the channels from each
    other. Each channel keeps its RMS.
    """
    if not amount:
        return rgb
    h, w = rgb.shape[:2]
    padded = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode="edge")
    sign = rng.choice([-1, 1])
    share = [amount * way * np.float32(rng.uniform(0.5, 1, 3)) for way in (sign, -sign, 0.5 * rng.choice([-1, 1]))]
    coarse = [max(2, -(-n // 48)) for n in (h, w)]
    # Flat areas only hold noise, and smearing that would draw streaks.
    level = smooth_map(np.abs(rgb @ LUMA), 2)
    busy = (level / (level + 2))[..., None]
    drift = [resize(rng.uniform(0.4, 1.6, coarse).astype(np.float32), (h, w)) for _ in range(3)]
    out = np.empty_like(rgb)
    for rows in strips(h, w):
        p = padded[rows.start:rows.stop + 2]
        around = ((p[1:-1, 2:] + p[1:-1, :-2]) / 2, (p[2:, 1:-1] + p[:-2, 1:-1]) / 2,
                  (p[2:, 2:] + p[:-2, :-2] + p[2:, :-2] + p[:-2, 2:]) / 4)
        out[rows] = rgb[rows]
        for near, part, field in zip(around, share, drift):
            out[rows] -= near * (part * (field[rows][..., None] * busy[rows]))
    rms = lambda x: np.sqrt((x[::2, ::2] ** 2).mean((0, 1)))
    out *= rms(rgb) / np.maximum(rms(out), 1e-6)
    return out


def swap_patches(rgb, amount, rng, size=8):
    """Swap the texture of small blocks for look-alikes from elsewhere in a layer.

    Only texture with a close match takes part; blocks with one clear edge are
    skipped, because moving a line even slightly shows. Colour stays in place,
    and the swap fades towards the block's border.
    """
    rows, cols = rgb.shape[0] // size, rgb.shape[1] // size
    if not amount or rows * cols < 16:
        return rgb
    def split(plane):
        area = plane[:rows * size, :cols * size]
        return area.reshape(rows, size, cols, size).swapaxes(1, 2).reshape(-1, size, size)

    plane = rgb @ LUMA
    luma = split(plane)
    luma = luma - luma.mean((1, 2), keepdims=True)
    spread = luma.std((1, 2))
    gx, gy = gradients(plane)
    gxx, gxy, gyy = (split(g).mean((1, 2)) for g in (gx * gx, gx * gy, gy * gy))
    one_direction = np.hypot(gxx - gyy, 2 * gxy) / (gxx + gyy + 1e-6)
    textured = np.flatnonzero((spread > 1) & (one_direction < 0.7))
    if len(textured) < 16:
        return rgb

    # Approximate nearest neighbours: after sorting by a random projection,
    # similar blocks sit close together. Several projections catch most of them.
    n = len(textured)
    key = luma[textured].reshape(n, size // 2, 2, size // 2, 2).mean((2, 4)).reshape(n, -1)
    best, donor = np.full(n, np.inf, np.float32), np.zeros(n, int)
    for _ in range(6):
        order = np.argsort(key @ rng.standard_normal(key.shape[1], dtype=np.float32))
        for step in (1, 2, 3, 4):
            a, b = order[:-step], order[step:]
            error = ((key[a] - key[b]) ** 2).mean(1)
            for here, there in ((a, b), (b, a)):
                better = error < best[here]
                best[here[better]], donor[here[better]] = error[better], there[better]

    source = textured[donor]
    error = np.sqrt(((luma[textured] - luma[source]) ** 2).mean((1, 2)))
    chosen = np.argsort(error / spread[textured])[:int(round(amount * n))]
    chosen = chosen[error[chosen] < 5]               # grey levels
    ramp = np.sin((np.arange(size) + 0.5) * np.pi / size).astype(np.float32) ** 0.5
    change = np.zeros_like(luma)
    change[textured[chosen]] = np.outer(ramp, ramp) * (luma[source[chosen]] - luma[textured[chosen]])
    out = rgb.copy()
    out[:rows * size, :cols * size] += (
        change.reshape(rows, cols, size, size).swapaxes(1, 2).reshape(rows * size, cols * size, 1))
    return out


def clear_haze(layers, source, amount):
    """Undo what makes a changed image look hazy, layer by layer.

    Each layer's change is split into a part that follows the original, which is
    lost or gained contrast, and the rest. The first is removed, so contrast is
    exactly the original's. The rest reads as a veil in the coarse layers, so it
    is reduced there; the fine layers keep theirs.
    """
    for n, (layer, original) in enumerate(zip(layers, split_layers(source))):
        some = max(1, layer.shape[0] // 1500), max(1, layer.shape[1] // 1500)
        a, b = (x[::some[0], ::some[1]] for x in (original, layer))
        mean = a.mean((0, 1))
        size = ((a - mean) ** 2).sum((0, 1))
        follows = np.where(size > 0, ((b - a) * (a - mean)).sum((0, 1)) / np.maximum(size, 1e-6), 0).astype(np.float32)
        keep = 1 - amount * (0, 0.1, 0.4, 0.55, 0.65, 0.75)[n]
        new = np.empty_like(layer)
        for rows in strips(*layer.shape[:2]):
            a = original[rows]
            new[rows] = a + keep * (layer[rows] - a - (a - mean) * follows)
        if n < 3:
            # Detail is as strong as in the original in every area, not just overall.
            energy = lambda x: smooth_map((x @ LUMA) ** 2, 3)
            new *= np.clip(np.sqrt((energy(original) + 1) / (energy(new) + 1)), 0.6, 1.6)[..., None]
        layers[n] = new if amount == 1 else layer + amount * (new - layer)
    return layers


def layer_weights(args):
    """Strength of each detail layer, fine to coarse, then of the base."""
    return np.array(args.layers or [1] * (LAYERS + 1), np.float32)


def change_structure(rgb, source, args, step):
    """Run every structure step inside every layer, then recombine them.

    A generator that reports its progress; the image is its return value.
    """
    if not (args.rotate or args.remap or args.shift or args.swap or args.relate or args.clarity):
        return rgb
    seed = np.random.SeedSequence().entropy if args.seed is None else args.seed
    layers = split_layers(rgb)
    for n, weight in enumerate(layer_weights(args).tolist()):
        yield step(f"Changing layer {n + 1} of {LAYERS + 1}")
        # Separate streams, so one slider doesn't reshuffle what the others did.
        rng = [np.random.default_rng([seed, n, stream]) for stream in range(5)]
        base = n == LAYERS
        layer = layers[n]
        layer = rotate_channels(layer, args.rotate * weight * rng[0].uniform(0.5, 1.5))
        layer = remap_ranks(layer, args.remap * weight, rng[1], base)
        # The distance is in full-size pixels, a little longer in coarse layers.
        layer = shift_along_structure(layer, args.shift * weight * (1 + n / 4) / 2**n, rng[2])
        if not base:
            layer = swap_patches(layer, min(1, args.swap * weight), rng[3])
            layer = relate_pixels(layer, args.relate * weight / (1 + n) ** 1.5, rng[4])
        layers[n] = layer
    if args.clarity:
        yield step("Clearing haze")
        layers = clear_haze(layers, np.asarray(source, np.float32), args.clarity)
    return np.clip(join_layers(layers), 0, 255).astype(np.float32)


# ------------------------------------------------------------------- layers

def busyness(luma, mask):
    """0 in flat areas, towards 1 at edges and texture, given luma in 0..1."""
    mean = gaussian_blur(luma, 2)
    contrast = np.sqrt(np.maximum(gaussian_blur(luma**2, 2) - mean**2, 0))
    texture = contrast / (contrast + 0.04)           # 0 when flat, towards 1 when busy
    return np.maximum(texture, gaussian_blur(mask.astype(np.float32), 1.5))


def strength_map(luma, busy, args):
    """How strongly each pixel may change."""
    gain = args.smooth + (args.edge - args.smooth) * busy
    # Fade out near pure black and white, where changes would clip.
    return gain * np.clip(np.minimum(luma, 1 - luma) * 255 / 16, 0, 1)


def grain_layer(shape, octave, rng):
    """Soft random grain of one octave with an RMS of 1."""
    small = [(n + 2**octave - 1) >> octave for n in shape]
    grain = rng.standard_normal(small, dtype=np.float32)
    grain -= gaussian_blur(grain, 1.0)
    if octave:
        grain = np.asarray(Image.fromarray(grain).resize(shape[::-1], Image.Resampling.BICUBIC))
    rms = float(np.sqrt(np.mean(grain**2)))
    return grain / rms if rms > 1e-6 else np.zeros(shape, np.float32)


def layer_levels(args):
    """RMS of every layer for (Y, Cb, Cr), in 0-255 levels."""
    octave = np.arange(LAYERS)[:, None] - (LAYERS - 1) / 2
    # Colour leans a little coarser, because JPEG discards most fine colour.
    tilt = 2.0 ** (octave * (args.balance + np.array([0, 0.3, 0.3])))
    tilt *= np.sqrt(LAYERS / np.sum(tilt**2, axis=0))
    return (args.strength * 0.6 * tilt * np.array([1, args.colour, args.colour])
            * layer_weights(args)[:LAYERS, None])


def add_layers(rgb, gain, args, seed, window, step, cache):
    """Combine all layers into the image. Also returns them inside `window`.

    A generator that reports its progress, like change_structure. The random
    grain is kept in `cache`, since most settings only scale it.
    """
    levels = layer_levels(args)
    out = rgb.copy()
    kept = np.zeros((LAYERS, 3, *gain[window].shape), np.float32)
    to_rgb_mix = [(1, 1, 1), (0, -0.344136, 1.772), (1.402, -0.714136, 0)]   # Y, Cb, Cr
    for c in range(3):
        yield step(f"Adding grain {c + 1} of 3")
        size = float(np.sqrt(np.sum(levels[:, c] ** 2)))
        if not size:
            continue
        mix = (levels[:, c] / size).round(6).tolist()
        found = cache.get(f"grain {c}")
        if found and found[0] == mix:
            _, grain, parts = found
        else:
            cache.pop(f"grain {c}", None)
            grain = np.zeros_like(gain)
            parts = np.zeros((LAYERS, *kept.shape[2:]), np.float32)
            for octave in range(LAYERS):
                if mix[octave]:
                    layer = grain_layer(gain.shape, octave, np.random.default_rng([seed, c, octave]))
                    for rows in strips(*gain.shape):
                        layer[rows] *= mix[octave]
                        grain[rows] += layer[rows]
                    parts[octave] = layer[window]
            if gain.size <= KEEP:
                cache[f"grain {c}"] = mix, grain, parts
        kept[:, c] = parts * gain[window] * size
        for rows in strips(*gain.shape):
            out[rows] += (grain[rows] * gain[rows] * size)[..., None] * np.float32(to_rgb_mix[c])
    return out, kept


# -------------------------------------------------------------- measurements

def centre_window(shape):
    """A centre crop on JPEG's 16-pixel grid, so big images stay quick."""
    return tuple(slice(max(0, (n - SAMPLE) // 2 // 16 * 16), max(0, (n - SAMPLE) // 2 // 16 * 16) + min(n, SAMPLE))
                 for n in shape)


def to_uint8(rgb):
    return np.uint8(np.clip(np.rint(rgb), 0, 255))


def resave(pixels, *qualities, subsampling=2):
    """Pixels after saving as JPEG once per quality, by default with 4:2:0."""
    for quality in qualities:
        buf = io.BytesIO()
        Image.fromarray(pixels).save(buf, "JPEG", quality=quality, subsampling=subsampling)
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


def survival(before, settled, layers, args):
    """Percent of the change left after a re-save: (overall, per layer)."""
    def planes(pixels, *qualities):
        img = Image.fromarray(resave(pixels, *qualities)).convert("YCbCr")
        return np.asarray(img, np.float32).transpose(2, 0, 1)
    left = (planes(settled, args.test_quality)
            - planes(before, *[args.quality] * args.settle, args.test_quality))
    # Projecting onto each layer finds how much of it is still in the picture.
    found = np.einsum("chw,lchw->lc", left, layers, dtype=np.float64)
    made = np.einsum("lchw,lchw->lc", layers, layers, dtype=np.float64)
    if made.sum() < 1:
        return None, None
    percent = lambda f, m: float(np.clip(100 * f / m, 0, 100)) if m > 0 else None
    table = [[percent(f[0], m[0]), percent(f[1:].sum(), m[1:].sum())] for f, m in zip(found, made)]
    return percent(found.sum(), made.sum()), table


def statistics(pixels):
    """The four statistics that the structure step is meant to move."""
    rgb = pixels.astype(np.float32)
    luma = rgb @ LUMA
    covariance = np.cov(rgb.reshape(-1, 3).T.astype(np.float64), bias=True)

    level = (luma / 256 * 32).astype(int)            # grey-level co-occurrence
    pairs = [level[:, :-1] * 32 + level[:, 1:], (level[:-1] * 32 + level[1:])]
    glcm = sum(np.bincount(p.ravel(), minlength=1024) for p in pairs).astype(float)

    gx, gy = gradients(luma)
    tensor = np.array([(gx * gx).mean(), (gx * gy).mean(), (gy * gy).mean()], np.float64)

    h, w = (n // 32 * 32 for n in luma.shape)
    tiles = luma[:h, :w].reshape(h // 32, 32, w // 32, 32).swapaxes(1, 2).reshape(-1, 1024)
    ranks = np.sort(tiles, axis=1)[:, 64::128] if len(tiles) else np.zeros((1, 8))
    return covariance, glcm / max(glcm.sum(), 1), tensor, ranks


def moved(before, after):
    """How far each statistic moved: percent, and grey levels for the last."""
    def relative(a, b):                              # None on flat images
        size = np.linalg.norm(a)
        return float(100 * np.linalg.norm(a - b) / size) if size > 0.5 else None
    return [relative(before[0], after[0]), float(50 * np.abs(before[1] - after[1]).sum()),
            relative(before[2], after[2]), float(np.abs(before[3] - after[3]).mean())]


def fine_detail(luma):
    """Each pixel minus the mean of its four neighbours."""
    p = np.pad(luma, 1, mode="edge")
    return luma - (p[1:-1, 2:] + p[1:-1, :-2] + p[2:, 1:-1] + p[:-2, 1:-1]) / 4


def sharpness(original, out):
    """RMS of the finest detail as a percentage of the original's."""
    a, b = (float(np.sqrt((fine_detail(x.astype(np.float32) @ LUMA) ** 2).mean())) for x in (original, out))
    return 100 * b / a if a > 0.2 else None


def fine_contrast(original, out):
    """Percent of the original's own 2-4 px detail that is still there.

    Unlike sharpness, this doesn't count texture that was added.
    """
    a, b = (split_layers(x.astype(np.float32) @ LUMA)[0] for x in (original, out))
    size = float((a * a).mean())
    return 100 * float((a * b).mean()) / size if size > 0.05 else None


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


def match_sharpness(rgb, wanted, args, window):
    """Give the image the original's sharpness profile, as it will be once saved."""
    if not args.sharpness or min(rgb.shape[:2]) < 16:
        return rgb
    # A setting other than 1 acts fully on detail finer than 4 px.
    wanted = wanted * args.sharpness ** np.minimum(PROFILE * 4, 1)
    part, gains = rgb[window], np.ones(len(PROFILE))
    luma = part @ LUMA
    for _ in range(3):
        trial = part + (apply_profile(luma, gains) - luma)[..., None]
        saved = resave(to_uint8(trial), *[args.quality] * args.settle, subsampling=SUBSAMPLING[args.chroma])
        now = sharpness_profile(saved.astype(np.float32) @ LUMA)
        # The small constant leaves sizes alone that hold next to nothing.
        gains = np.clip(gains * (wanted + 0.05) / (now + 0.05), 0.5, 2)
    luma = rgb @ LUMA
    return rgb + (apply_profile(luma, gains) - luma)[..., None]


def match_kurtosis(rgb, wanted, args, window):
    """Reshape the finest layers until they have the `wanted` kurtosis.

    Every value x becomes sign(x) * |x|**p, rescaled to the same RMS. A power
    above 1 sharpens strong detail against weak detail and raises kurtosis.
    """
    if not args.kurtosis:
        return rgb
    luma = rgb @ LUMA
    layers = split_layers(luma)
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
        return 1 + args.kurtosis * ((low + high) / 2 - 1)

    def reshape(x, power):
        if power == 1:
            return x
        powers = table(lambda t: (256 * t) ** power)
        y = np.empty_like(x)
        for rows in strips(*x.shape):
            y[rows] = np.copysign(lookup(powers, np.abs(x[rows]) / 256), x[rows])
        return y * np.sqrt(np.mean(x**2) / max(np.mean(y**2), 1e-12))

    def apply(rgb, luma, layers, powers):
        new = [reshape(band, p) for band, p in zip(layers, powers)]
        return rgb + (join_layers(new + layers[bands:]) - luma)[..., None]

    powers = [solve(n, wanted[n]) if usable[n] else 1 for n in range(bands)]
    # Saving as JPEG shifts kurtosis a little, so aim off by that much.
    part = apply(rgb[window], luma[window], split_layers(luma[window]), powers)
    saved = resave(to_uint8(part), *[args.quality] * args.settle, subsampling=SUBSAMPLING[args.chroma]).astype(np.float32)
    before, after = (split_layers(x @ LUMA)[:bands] for x in (part, saved))
    for n in range(bands):
        a, b = kurtosis(before[n]), kurtosis(after[n])
        if usable[n] and a and b:
            powers[n] = solve(n, wanted[n] * np.clip(a / b, 0.7, 1.4))
    return apply(rgb, luma, layers, powers)


def neighbours(pixels):
    """Correlation of fine detail with the pixel beside, below and diagonal to
    it, and the share of every pair of successive differences (-6..6)."""
    luma = pixels.astype(np.float32) @ LUMA
    fine = fine_detail(luma)
    def correlation(a, b):
        spread = float(a.std() * b.std())
        return float(((a - a.mean()) * (b - b.mean())).mean()) / spread if spread > 1e-3 else 0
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
    before = resave(original, *[args.quality] * args.settle, subsampling=SUBSAMPLING[args.chroma])
    def compare(a, b):
        (lags_a, pairs_a), (lags_b, pairs_b) = neighbours(a), neighbours(b)
        return moved(statistics(a), statistics(b)) + [
            float(100 * np.abs(lags_a - lags_b).max()), float(50 * np.abs(pairs_a - pairs_b).sum())]
    return list(zip(compare(before, out),
                    compare(resave(before, args.test_quality), resave(out, args.test_quality))))


def layer_change(original, out):
    """RMS change of every layer and the base, in 0-255 levels."""
    return [float(np.sqrt(np.mean(band**2)))
            for band in split_layers(out.astype(np.float32) - original.astype(np.float32))]


def similarity(a, b):
    """SSIM of two luma planes in 0..255; 100 means identical."""
    blur = lambda x: gaussian_blur(x, 1.5)
    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a * a) - ma**2, blur(b * b) - mb**2, blur(a * b) - ma * mb
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim = (2 * ma * mb + c1) * (2 * cov + c2) / ((ma**2 + mb**2 + c1) * (va + vb + c2))
    return float(ssim.mean() * 100)


# ----------------------------------------------------------------- file I/O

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


def resample(img, scale):
    """Scale up or down and back, so every pixel is interpolated anew."""
    if scale == 1:
        return img
    small = [max(1, round(n * scale)) for n in img.size]
    return img.resize(small, Image.Resampling.LANCZOS).resize(img.size, Image.Resampling.LANCZOS)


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


# Every step in order, with its rough share of the running time.
READ = [("Reading the image", 2)]
PREPARE = [("Resampling", 8), ("Simulating the camera", 28)] + [
    (f"Changing layer {n + 1} of {LAYERS + 1}", share) for n, share in enumerate((45, 11, 3, 1, 1, 2))] + [("Clearing haze", 35)]
FINISH = [("Finding edges", 25), ("Adding grain 1 of 3", 16), ("Adding grain 2 of 3", 16), ("Adding grain 3 of 3", 16),
          ("Matching kurtosis", 17), ("Matching sharpness", 20), ("Saving the JPG", 9), ("Measuring the result", 22)]


def filter_steps(path, args, cache=None):
    """Filter one file. Yields (share done, step name) as each step starts.

    A generator, so a caller can show progress or stop early. Its return value
    is (output path, stats). Pass the same dict as `cache` to reuse the slow
    first half between calls that only change the grain.
    """
    cache = {} if cache is None else cache
    key = (str(path), args.seed, args.resample, args.demosaic, args.bayer, args.camera,
           args.ccm_strength, str(args.ccm), args.rotate, args.remap, args.shift, args.swap, args.relate, args.clarity,
           str(args.layers))
    new_file, new_base = cache.get("path") != str(path), cache.get("key") != key
    edges = (key, args.sigma, args.edge_percent)
    new_edges = cache.get("edges") != edges
    ready = {"Finding edges"} if not new_edges else set()
    ready |= {f"Adding grain {c + 1} of 3" for c in range(3) if f"grain {c}" in cache and not new_file}
    plan = READ * new_file + PREPARE * new_base + [(name, 4 if name in ready else share) for name, share in FINISH]
    names, shares = zip(*plan)
    starts = np.cumsum((0, *shares)) / sum(shares)

    def step(name):
        return float(starts[names.index(name)]), name

    if new_file:
        cache.clear()
        yield step("Reading the image")
        cache["source"] = read_source(path)
        cache["path"] = str(path)
    source, opts = cache["source"]
    if new_base:
        for name in ("key", "base", "edges", "busy"):    # frees memory
            cache.pop(name, None)
        yield step("Resampling")
        base = np.asarray(resample(source, args.resample), np.float32)
        yield step("Simulating the camera")
        base = camera_colour(base, args)
        cache["base"] = yield from change_structure(base, source, args, step)
        cache["key"] = key
    base = cache["base"]
    luma = base @ LUMA / 255
    seed = np.random.SeedSequence().entropy if args.seed is None else args.seed + 1

    yield step("Finding edges")
    if new_edges:
        cache["busy"] = busyness(luma, edge_mask(luma, args.sigma, args.edge_percent))
        cache["edges"] = edges
    gain = strength_map(luma, cache["busy"], args)
    window = centre_window(gain.shape)
    out, layers = yield from add_layers(base, gain, args, seed, window, step, cache)
    yield step("Matching kurtosis")
    if "wanted" not in cache:
        cache["profile"] = sharpness_profile(np.asarray(source)[window].astype(np.float32) @ LUMA)
        cache["wanted"] = [kurtosis(band) for band in split_layers(np.asarray(source, np.float32) @ LUMA)[:3]]
    out = match_kurtosis(out, cache["wanted"], args, window)
    yield step("Matching sharpness")
    out = to_uint8(match_sharpness(out, cache["profile"], args, window))

    yield step("Saving the JPG")
    out = resave(out, *[args.quality] * (args.settle - 1), subsampling=SUBSAMPLING[args.chroma])
    buf = io.BytesIO()
    Image.fromarray(out).save(buf, "JPEG", quality=args.quality, subsampling=SUBSAMPLING[args.chroma], **opts)
    saved = path.with_name(f"{path.stem}_FILTER.jpg")
    saved.write_bytes(buf.getvalue())

    yield step("Measuring the result")
    final = np.asarray(Image.open(buf).convert("RGB"))[window]
    original = np.asarray(source)[window]
    overall, table = survival(to_uint8(base[window]), final, layers, args)
    fine = [[kurtosis(band) for band in split_layers(x.astype(np.float32) @ LUMA)[:3]]
            for x in (original, final)]
    stats = {"survival": overall, "layers": table,
             "similarity": similarity(original.astype(np.float32) @ LUMA, final.astype(np.float32) @ LUMA),
             "structure": structure_change(original, final, args),
             "ela": [[error_level(x, q) for x in (original, final)] for q in (95, 90)],
             "kurtosis": list(zip(*fine)),
             "sharpness": sharpness(original, final),
             "contrast": fine_contrast(original, final),
             "profile": [float(100 * b / a) if a > 0.2 else None for a, b in zip(
                 cache["profile"], sharpness_profile(final.astype(np.float32) @ LUMA))],
             "layer_change": layer_change(original, final),
             "map": to_uint8(255 * gain / max(args.edge, args.smooth, 1e-6))}
    kept = "no change applied" if overall is None else (
        f"{overall:.0f}% survives JPEG quality {args.test_quality}")
    print(f"{path} -> {saved}  ({kept}, {stats['similarity']:.1f}% similar to the original)")
    if table and args.verbose:
        for octave, row in enumerate(table):
            cells = ["   -" if v is None else f"{v:3.0f}%" for v in row]
            print(f"  {2 << octave:2d}-{4 << octave:2d} px layer changed {stats['layer_change'][octave]:.2f} levels, "
                  f"grain survives: luma {cells[0]}  colour {cells[1]}")
        print(f"  base changed {stats['layer_change'][-1]:.2f} levels")
    if args.verbose:
        if stats["sharpness"]:
            print(f"  sharpness: {stats['sharpness']:.0f}% of the original")
        if stats["contrast"]:
            sizes = [f"{v:.0f}" for v in stats["profile"] if v]
            print(f"  detail strength, coarse to fine, in % of the original: {' '.join(sizes)}")
            print(f"  fine contrast: {stats['contrast']:.0f}% of the original")
        names = ("channel covariance", "co-occurrence (GLCM)", "gradient covariance", "local tones",
                 "neighbour correlation", "pixel pairs")
        units = ("%", "%", "%", " levels", " points", "%")
        for name, unit, (now, later) in zip(names, units, stats["structure"]):
            if now is not None and later is not None:
                print(f"  {name} moved {now:.1f}{unit}, after the re-save {later:.1f}{unit}")
        for quality, (before, after) in zip((95, 90), stats["ela"]):
            print(f"  error level (ELA {quality}): original {before:.2f}, output {after:.2f}")
        for octave, (before, after) in enumerate(stats["kurtosis"]):
            if before and after:
                print(f"  kurtosis {2 << octave}-{4 << octave} px: original {before:.1f}, output {after:.1f}")
    if args.save_mask:
        mask_path = path.with_name(f"{path.stem}_MASK.png")
        Image.fromarray(stats["map"]).save(mask_path)
        print(f"  strength map -> {mask_path}")
    return saved, stats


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
    p = argparse.ArgumentParser(
        description="Hide tiny changes in every frequency layer, luma and colour.")
    p.add_argument("images", nargs="+", type=Path)
    p.add_argument("--strength", type=float, default=1,
                   help="overall size of the change (default 1)")
    p.add_argument("--balance", type=float, default=0.3,
                   help="-1 favours fine layers, 1 coarse layers, which survive better (default 0.3)")
    p.add_argument("--colour", type=float, default=0.4,
                   help="colour change relative to luma; 0 is luma only (default 0.4)")
    p.add_argument("--edge", type=float, default=2,
                   help="level at edges and busy texture (default 2)")
    p.add_argument("--smooth", type=float, default=0.6,
                   help="level in smooth areas; 0 leaves them alone (default 0.6)")
    p.add_argument("--test-quality", type=int, default=75,
                   help="JPEG quality used to measure survival (default 75)")
    p.add_argument("--resample", type=float, default=1.1,
                   help="scale to resample through before returning to full size; "
                        "below 1 loses detail, 1 turns it off (default 1.1)")
    p.add_argument("--demosaic", choices=["malvar", "bilinear", "off"], default="malvar",
                   help="interpolation after the Bayer mosaic; off skips the mosaic "
                        "and the colour matrix (default malvar)")
    p.add_argument("--bayer", choices=["RGGB", "BGGR", "GRBG", "GBRG"], default="RGGB",
                   help="Bayer pattern (default RGGB)")
    p.add_argument("--camera", type=float, default=0.3,
                   help="how much of the camera step to blend in, 0-1 (default 0.3)")
    p.add_argument("--ccm-strength", type=float, default=1,
                   help="0 is no colour matrix, 1 the full matrix (default 1)")
    p.add_argument("--ccm", type=float, nargs=9, metavar="M",
                   help="your own camera-to-sRGB matrix, row by row; put it after the images")
    p.add_argument("--layers", type=float, nargs=LAYERS + 1, metavar="W",
                   help="strength of the 2-4, 4-8, 8-16, 16-32 and 32-64 px layers and the "
                        "base; put it after the images (default 1 1 1 1 1 1)")
    p.add_argument("--rotate", type=float, default=2,
                   help="channel-space rotation in degrees (default 2)")
    p.add_argument("--remap", type=float, default=0.04,
                   help="rank shift for local histogram remapping, 0-0.3 (default 0.04)")
    p.add_argument("--shift", type=float, default=0.3,
                   help="directional shift across edges in pixels, 0-1 (default 0.3)")
    p.add_argument("--swap", type=float, default=0.5,
                   help="share of textured 8x8 blocks to swap for look-alikes, 0-1 (default 0.5)")
    p.add_argument("--relate", type=float, default=0.5,
                   help="how far to change the correlation between neighbouring pixels "
                        "in every layer, 0-1 (default 0.5)")
    p.add_argument("--clarity", type=float, default=1,
                   help="how far to undo haze: lost contrast and coarse blotches, 0-1 (default 1)")
    p.add_argument("--edge-percent", type=float, default=10,
                   help="max share of pixels treated as edges (default 10)")
    p.add_argument("--sigma", type=float, default=1.0,
                   help="Gaussian sigma; higher ignores finer detail (default 1.0)")
    p.add_argument("--kurtosis", type=float, default=1,
                   help="how far to restore the original kurtosis, 0-1 (default 1)")
    p.add_argument("--sharpness", type=float, default=1,
                   help="fine detail relative to the original; 0 leaves it as filtered (default 1)")
    p.add_argument("--chroma", choices=list(SUBSAMPLING), default="half",
                   help="colour resolution of the JPEG; full keeps changes between channels "
                        "but raises ELA (default half)")
    p.add_argument("--quality", type=int, default=90,
                   help="JPEG quality of the output file (default 90)")
    p.add_argument("--settle", type=int, default=3,
                   help="how often to save at that quality; more lowers ELA (default 3)")
    p.add_argument("--seed", type=int, help="make the pattern repeatable")
    p.add_argument("--save-mask", action="store_true",
                   help="also write the strength map as <name>_MASK.png")
    p.add_argument("--verbose", action="store_true",
                   help="also print how much of each layer survives")
    args = p.parse_args()
    limits = {"strength": (0, 20), "balance": (-1, 1), "colour": (0, 5), "edge": (0, 10),
              "smooth": (0, 10), "test_quality": (1, 100), "quality": (1, 100), "settle": (1, 10), "kurtosis": (0, 1),
              "resample": (0.1, 2), "relate": (0, 1), "clarity": (0, 1), "sharpness": (0, 2), "camera": (0, 1), "ccm_strength": (0, 1),
              "rotate": (-20, 20), "remap": (0, 0.3), "shift": (0, 1), "swap": (0, 1),
              "edge_percent": (0, 100), "sigma": (0.1, 20)}
    for name, (low, high) in limits.items():
        if not low <= getattr(args, name) <= high:
            p.error(f"--{name.replace('_', '-')} must be between {low} and {high}")

    if args.layers and not all(0 <= w <= 4 for w in args.layers):
        p.error("--layers must be between 0 and 4")

    failed = False
    report = show_progress if sys.stderr.isatty() else lambda done, name: None
    for path in args.images:
        try:
            filter_file(path, args, report=report)
        except ImportError as e:
            failed = True
            print(f"{path}: needs an extra package: pip install {e.name}", file=sys.stderr)
        except Exception as e:
            failed = True
            print(f"{path}: {e}", file=sys.stderr)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
