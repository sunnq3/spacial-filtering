#!/usr/bin/env python3
"""Apply noise strictly to the high-frequency edge regions of an image.

Pipeline
  1. Spatial filtering  Gaussian low-pass, Sobel gradient, high-pass residual
  2. Logical masking    edge = (gradient is strong) AND (high-pass is strong)
  3. Localized noise    output = noisy where edge is True, original elsewhere

    python edge_noise.py photo.jpg            ->  photo_FILTER.jpg
    python edge_noise.py *.png --strength 60 --edge-percent 15 --save-mask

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
from PIL import Image, ImageOps, ImageSequence

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

RAW_EXTS = {".arw", ".cr2", ".cr3", ".dng", ".nef", ".nrw", ".orf", ".pef",
            ".raf", ".raw", ".rw2", ".srw"}
ANIMATED = {"GIF", "WEBP", "PNG", "TIFF"}
HIGH_DEPTH = {"I", "F", "I;16", "I;16L", "I;16B", "I;16N"}


# ---------------------------------------------------------------- filtering

def convolve_1d(img, kernel, axis):
    """Convolve a 2-D array with a 1-D kernel, replicating the borders."""
    r = len(kernel) // 2
    pad = [(0, 0), (0, 0)]
    pad[axis] = (r, r)
    padded = np.pad(img, pad, mode="edge")
    n = img.shape[axis]
    out = np.zeros_like(img)
    for i, weight in enumerate(kernel[::-1]):
        window = [slice(None), slice(None)]
        window[axis] = slice(i, i + n)
        out += float(weight) * padded[tuple(window)]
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


# -------------------------------------------------------------------- noise

def add_noise(colour, mask, strength, scale, kind, mono, rng):
    """Return `colour` (H, W, C) with noise added only where mask is True."""
    n, channels = int(mask.sum()), colour.shape[2]
    shape = (n, 1 if mono else channels)
    amplitude = strength / 255 * scale
    original = colour[mask].astype(np.float64)

    if kind == "gaussian":
        noisy = original + rng.normal(0, amplitude, shape)
    elif kind == "uniform":
        noisy = original + rng.uniform(-amplitude, amplitude, shape)
    else:  # salt & pepper: strength is the share of edge pixels replaced
        hit = rng.random(shape) < min(strength / 255, 1)
        noisy = np.where(hit, np.where(rng.random(shape) < 0.5, 0, scale), original)

    if np.issubdtype(colour.dtype, np.integer):
        noisy = np.rint(np.clip(noisy, 0, scale))
    out = colour.copy()
    out[mask] = noisy.astype(colour.dtype)   # pixels outside the mask untouched
    return out


def process(img, args, rng):
    """Filter one frame. Returns (output image, boolean mask)."""
    if img.mode in HIGH_DEPTH:                       # 16/32-bit greyscale
        data, colours = np.array(img)[..., None], 1
        if data.dtype.kind == "f":
            scale = float(np.nanmax(np.abs(data))) or 1.0
        else:
            scale = max(65535, int(data.max()))
    else:
        has_alpha = "A" in img.getbands() or "transparency" in img.info
        base = "L" if img.mode in ("1", "L", "LA") else "RGB"
        mode = {"L": "LA", "RGB": "RGBA"}[base] if has_alpha else base
        img = img.convert(mode)
        data = np.array(img).reshape(img.height, img.width, -1)
        colours, scale = len(base), 255

    colour = data[..., :colours]
    weights = np.float32([0.299, 0.587, 0.114] if colours == 3 else [1.0])
    gray = np.nan_to_num(colour.astype(np.float32) @ weights / scale)
    mask = edge_mask(gray, args.sigma, args.edge_percent)
    if data.shape[2] > colours:                      # skip invisible pixels
        mask = np.logical_and(mask, data[..., colours] > 0)

    data = data.copy()
    data[..., :colours] = add_noise(colour, mask, args.strength, scale,
                                    args.noise, args.mono, rng)
    out = Image.fromarray(data[..., 0] if data.shape[2] == 1 else data)
    return out, mask


# ----------------------------------------------------------------- file I/O

def open_image(path):
    ext = path.suffix.lower()
    if ext == ".svg":
        import cairosvg
        return Image.open(io.BytesIO(cairosvg.svg2png(url=str(path)))), None
    if ext in RAW_EXTS:
        import rawpy
        with rawpy.imread(str(path)) as raw:
            return Image.fromarray(raw.postprocess()), None
    img = Image.open(path)
    return img, "JPEG" if img.format == "MPO" else img.format


def save_image(frames, durations, src, fmt, path):
    """Save in the source format, or as PNG if that format can't be written."""
    first = frames[0]
    opts = {}
    if src.info.get("icc_profile") and src.mode != "CMYK":
        opts["icc_profile"] = src.info["icc_profile"]
    if src.info.get("exif"):
        opts["exif"] = src.info["exif"]
    if src.info.get("dpi"):
        opts["dpi"] = src.info["dpi"]
    if len(frames) > 1:
        opts.update(save_all=True, append_images=frames[1:])
        if fmt != "TIFF":
            opts.update(duration=durations, loop=src.info.get("loop", 1 if fmt != "GIF" else None))
            if opts["loop"] is None:
                del opts["loop"]
        if fmt == "GIF":
            opts["disposal"] = 2

    extra = {"JPEG": {"quality": 95, "subsampling": 0},
             "WEBP": {"lossless": True},
             "JPEG2000": {"irreversible": False},
             "AVIF": {"quality": 95},
             "HEIF": {"quality": 95},
             "ICO": {"sizes": [first.size]}}.get(fmt, {})

    Image.init()
    if fmt in Image.SAVE:
        # Encode in memory so a failed attempt never leaves a broken file.
        for image in (first, first.convert("1") if first.mode == "L" else None):
            if image is None:
                continue
            try:
                buf = io.BytesIO()
                image.save(buf, format=fmt, **opts, **extra)
                path.write_bytes(buf.getvalue())
                return path
            except (OSError, ValueError, KeyError, TypeError):
                pass
    path = path.with_suffix(".png")
    if first.mode == "F":
        path = path.with_suffix(".tiff")
    first.save(path)
    return path


def filter_file(path, args):
    rng = np.random.default_rng(args.seed)
    src, fmt = open_image(path)
    with src:
        if fmt in ANIMATED and getattr(src, "n_frames", 1) > 1:
            frames, masks, durations = [], [], []
            for frame in ImageSequence.Iterator(src):
                out, mask = process(frame, args, rng)
                frames.append(out)
                masks.append(mask)
                durations.append(frame.info.get("duration", 100))
            src.seek(0)
        else:
            src = ImageOps.exif_transpose(src)       # honour camera rotation
            out, mask = process(src, args, rng)
            frames, masks, durations = [out], [mask], None

        target = path.with_name(f"{path.stem}_FILTER{path.suffix}")
        saved = save_image(frames, durations, src, fmt, target)

    coverage = 100 * np.mean([m.mean() for m in masks])
    print(f"{path} -> {saved}  (noise on {coverage:.1f}% of pixels)")
    if args.save_mask:
        mask_path = path.with_name(f"{path.stem}_MASK.png")
        Image.fromarray(masks[0].astype(np.uint8) * 255).save(mask_path)
        print(f"  edge mask -> {mask_path}")
    return saved


def main():
    p = argparse.ArgumentParser(description="Apply noise only to the edges of an image.")
    p.add_argument("images", nargs="+", type=Path)
    p.add_argument("--strength", type=float, default=40,
                   help="noise level on a 0-255 scale (default 40)")
    p.add_argument("--edge-percent", type=float, default=10,
                   help="max share of pixels treated as edges (default 10)")
    p.add_argument("--sigma", type=float, default=1.0,
                   help="Gaussian sigma; higher ignores finer detail (default 1.0)")
    p.add_argument("--noise", choices=["gaussian", "uniform", "salt-pepper"],
                   default="gaussian")
    p.add_argument("--mono", action="store_true",
                   help="same noise value on every colour channel")
    p.add_argument("--seed", type=int, help="make the noise repeatable")
    p.add_argument("--save-mask", action="store_true",
                   help="also write the edge mask as <name>_MASK.png")
    args = p.parse_args()
    if args.sigma <= 0 or args.strength < 0 or not 0 <= args.edge_percent <= 100:
        p.error("need sigma > 0, strength >= 0 and edge-percent within 0-100")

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
