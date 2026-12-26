#!/usr/bin/env python3
"""Hide tiny changes in every frequency layer of an image, luma and colour.

Pipeline
  1. Resampling         scale down and back to the original size
  2. Camera colour      Bayer mosaic, demosaic and 3x3 colour-correction matrix,
                        blended with the resampled image
  3. Spatial filtering  Gaussian low-pass, Sobel gradient, high-pass residual
  4. Logical masking    edge = (gradient is strong) AND (high-pass is strong)
  5. Layers             soft grain in five octaves, fine to coarse, made at its
                        own size, resampled up and combined in Y, Cb and Cr;
                        stronger at edges and texture, faded near black and white
  6. JPEG output        saved as <name>_FILTER.jpg, then re-saved in memory at
                        --test-quality to measure how much of each layer is left

    python edge_noise.py photo.png            ->  photo_FILTER.jpg
    python edge_noise.py *.png --strength 1.5 --balance 0.6 --save-mask

Requires:  pip install pillow numpy
Optional:  pip install pillow-heif  (HEIC/HEIF)
           pip install rawpy        (camera RAW)
           pip install cairosvg     (SVG)
"""
import argparse
import io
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
SAMPLE = 1536       # largest side of the centre crop used for measurements


# ---------------------------------------------------------------- filtering

def convolve_1d(img, kernel, axis):
    """Convolve a 2-D array with a 1-D kernel, replicating the borders."""
    r = len(kernel) // 2
    pad = [(0, 0), (0, 0)]
    pad[axis] = (r, r)
    padded = np.pad(img, pad, mode="edge")
    h, w = img.shape
    out = np.zeros_like(img)
    taps = [(i, float(k)) for i, k in enumerate(kernel[::-1]) if k]
    # Strips small enough for the CPU cache are much faster on large images.
    strip = max(1, 65536 // max(w, 1))
    part = np.empty((strip, w), img.dtype)
    for top in range(0, h, strip):
        rows = min(strip, h - top)
        target, scratch = out[top:top + rows], part[:rows]
        for i, weight in taps:
            y, x = (top + i, 0) if axis == 0 else (top, i)
            np.multiply(padded[y:y + rows, x:x + w], weight, out=scratch)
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
    strong_gradient = gradient > max(np.percentile(gradient, 100 - edge_percent), floor)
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


def convolve_2d(img, kernel):
    """Convolve with a small symmetric kernel."""
    r = len(kernel) // 2
    h, w = img.shape
    padded = np.pad(img, r, mode="reflect")          # reflect keeps Bayer order
    out = np.zeros_like(img)
    for y, x in np.argwhere(kernel):
        out += float(kernel[y, x]) * padded[y:y + h, x:x + w]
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


def demosaic(raw, pattern, method):
    """Interpolate the two missing colours at every pixel."""
    k = KERNELS[method]
    cross, diagonal = convolve_2d(raw, k["cross"]), convolve_2d(raw, k["diagonal"])
    row, column = convolve_2d(raw, k["row"]), convolve_2d(raw, k["row"].T)
    out = np.empty((*raw.shape, 3), raw.dtype)
    for y, x in np.ndindex(2, 2):
        site, colour = bayer_sites(pattern, y, x)
        out[(*site, colour)] = raw[site]
        if colour == 1:
            beside = "RGB".index(pattern[2 * y + (1 - x)])
            out[(*site, beside)] = row[site]
            out[(*site, 2 - beside)] = column[site]
        else:
            out[(*site, 1)] = cross[site]
            out[(*site, 2 - colour)] = diagonal[site]
    return out


def camera_colour(rgb, args):
    """sRGB -> camera RGB -> Bayer mosaic -> demosaic -> CCM -> sRGB (0..255)."""
    if args.demosaic == "off" or args.camera == 0:
        return rgb
    # The matrix is undone before the mosaic and applied after it, so overall
    # colours hold while interpolation errors get mixed between the channels.
    ccm = np.eye(3) + args.ccm_strength * (np.reshape(args.ccm or CCM, (3, 3)) - np.eye(3))
    to_camera = np.linalg.inv(ccm).T.astype(np.float32)
    from_camera = ccm.T.astype(np.float32)

    v = rgb / 255
    linear = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    raw = mosaic(linear @ to_camera, args.bayer)
    linear = np.clip(demosaic(raw, args.bayer, args.demosaic) @ from_camera, 0, 1)
    v = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)
    return (rgb + args.camera * (v * 255 - rgb)).astype(np.float32)


# ------------------------------------------------------------------- layers

def strength_map(luma, mask, args):
    """How strongly each pixel may change, given luma in 0..1."""
    mean = gaussian_blur(luma, 2)
    contrast = np.sqrt(np.maximum(gaussian_blur(luma**2, 2) - mean**2, 0))
    texture = contrast / (contrast + 0.04)           # 0 when flat, towards 1 when busy
    busy = np.maximum(texture, gaussian_blur(mask.astype(np.float32), 1.5))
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
    return args.strength * 0.6 * tilt * np.array([1, args.colour, args.colour])


def add_layers(rgb, gain, args, rng, window):
    """Combine all layers into the image. Also returns them inside `window`."""
    levels = layer_levels(args)
    out = rgb.copy()
    kept = np.zeros((LAYERS, 3, *gain[window].shape), np.float32)
    to_rgb_mix = [(1, 1, 1), (0, -0.344136, 1.772), (1.402, -0.714136, 0)]   # Y, Cb, Cr
    for c in range(3):
        change = np.zeros_like(gain)
        for octave in range(LAYERS):
            if levels[octave, c]:
                layer = grain_layer(gain.shape, octave, rng) * gain * float(levels[octave, c])
                kept[octave, c] = layer[window]
                change += layer
        for channel, mix in enumerate(to_rgb_mix[c]):
            if mix:
                out[..., channel] += mix * change
    return out, kept


# -------------------------------------------------------------- measurements

def centre_window(shape):
    """A centre crop on JPEG's 16-pixel grid, so big images stay quick."""
    return tuple(slice(max(0, (n - SAMPLE) // 2 // 16 * 16), max(0, (n - SAMPLE) // 2 // 16 * 16) + min(n, SAMPLE))
                 for n in shape)


def to_uint8(rgb):
    return np.uint8(np.clip(np.rint(rgb), 0, 255))


def resave(pixels, *qualities):
    """Pixels after saving as JPEG once per quality, as float YCbCr planes."""
    img = Image.fromarray(pixels)
    for i, quality in enumerate(qualities):
        buf = io.BytesIO()
        # The first save matches the output file; later ones use the usual 4:2:0.
        img.save(buf, "JPEG", quality=quality, subsampling=0 if i == 0 else 2)
        img = Image.open(buf).convert("RGB")
    return np.asarray(img.convert("YCbCr"), np.float32).transpose(2, 0, 1)


def survival(before, after, layers, args):
    """Percent of the change left after a re-save: (overall, per layer)."""
    left = (resave(after, args.quality, args.test_quality)
            - resave(before, args.quality, args.test_quality))
    # Projecting onto each layer finds how much of it is still in the picture.
    found = np.einsum("chw,lchw->lc", left, layers, dtype=np.float64)
    made = np.einsum("lchw,lchw->lc", layers, layers, dtype=np.float64)
    if made.sum() < 1:
        return None, None
    percent = lambda f, m: float(np.clip(100 * f / m, 0, 100)) if m > 0 else None
    table = [[percent(f[0], m[0]), percent(f[1:].sum(), m[1:].sum())] for f, m in zip(found, made)]
    return percent(found.sum(), made.sum()), table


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
    """Scale down and back up, so every pixel is interpolated anew."""
    if scale == 1:
        return img
    small = [max(1, round(n * scale)) for n in img.size]
    return img.resize(small, Image.Resampling.LANCZOS).resize(img.size, Image.Resampling.LANCZOS)


def filter_file(path, args):
    """Filter one file. Returns (output path, stats)."""
    rng = np.random.default_rng(args.seed)
    with open_image(path) as src:
        src = ImageOps.exif_transpose(src)           # honour camera rotation
        opts = {}
        if src.info.get("icc_profile") and src.mode in ("RGB", "RGBA", "P"):
            opts["icc_profile"] = src.info["icc_profile"]
        exif = src.info.get("exif")
        if exif and len(exif) < 65000:               # JPEG's limit for EXIF
            opts["exif"] = exif
        source = to_rgb(src)

    base = camera_colour(np.asarray(resample(source, args.resample), np.float32), args)
    luma = base @ LUMA / 255
    gain = strength_map(luma, edge_mask(luma, args.sigma, args.edge_percent), args)
    window = centre_window(gain.shape)
    out, layers = add_layers(base, gain, args, rng, window)
    out = to_uint8(out)

    buf = io.BytesIO()
    Image.fromarray(out).save(buf, "JPEG", quality=args.quality, subsampling=0, **opts)
    saved = path.with_name(f"{path.stem}_FILTER.jpg")
    saved.write_bytes(buf.getvalue())

    overall, table = survival(to_uint8(base[window]), out[window], layers, args)
    original = np.asarray(source, np.float32)[window]
    stats = {"survival": overall, "layers": table,
             "similarity": similarity(original @ LUMA, out[window].astype(np.float32) @ LUMA),
             "source": source, "pixels": out,
             "map": to_uint8(255 * gain / max(args.edge, args.smooth, 1e-6))}
    kept = "no change applied" if overall is None else (
        f"{overall:.0f}% survives JPEG quality {args.test_quality}")
    print(f"{path} -> {saved}  ({kept}, {stats['similarity']:.1f}% similar to the original)")
    if table and args.verbose:
        for octave, row in enumerate(table):
            cells = ["   -" if v is None else f"{v:3.0f}%" for v in row]
            print(f"  {2 << octave:2d}-{4 << octave:2d} px layer survives: luma {cells[0]}  colour {cells[1]}")
    if args.save_mask:
        mask_path = path.with_name(f"{path.stem}_MASK.png")
        Image.fromarray(stats["map"]).save(mask_path)
        print(f"  strength map -> {mask_path}")
    return saved, stats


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
    p.add_argument("--resample", type=float, default=0.9,
                   help="scale to resample through before returning to full size; "
                        "1 turns it off (default 0.9)")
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
    p.add_argument("--edge-percent", type=float, default=10,
                   help="max share of pixels treated as edges (default 10)")
    p.add_argument("--sigma", type=float, default=1.0,
                   help="Gaussian sigma; higher ignores finer detail (default 1.0)")
    p.add_argument("--quality", type=int, default=95,
                   help="JPEG quality of the output file (default 95)")
    p.add_argument("--seed", type=int, help="make the pattern repeatable")
    p.add_argument("--save-mask", action="store_true",
                   help="also write the strength map as <name>_MASK.png")
    p.add_argument("--verbose", action="store_true",
                   help="also print how much of each layer survives")
    args = p.parse_args()
    limits = {"strength": (0, 20), "balance": (-1, 1), "colour": (0, 5), "edge": (0, 10),
              "smooth": (0, 10), "test_quality": (1, 100), "quality": (1, 100),
              "resample": (0.1, 1), "camera": (0, 1), "ccm_strength": (0, 1),
              "edge_percent": (0, 100), "sigma": (0.1, 20)}
    for name, (low, high) in limits.items():
        if not low <= getattr(args, name) <= high:
            p.error(f"--{name.replace('_', '-')} must be between {low} and {high}")

    failed = False
    for path in args.images:
        try:
            filter_file(path, args)
        except ImportError as e:
            failed = True
            print(f"{path}: needs an extra package: pip install {e.name}", file=sys.stderr)
        except Exception as e:
            failed = True
            print(f"{path}: {e}", file=sys.stderr)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
