#!/usr/bin/env python3
"""Modify the mid-frequency 8x8 DCT coefficients of an image, guided by edges.

Pipeline
  1. Resampling         scale down and back to the original size
  2. Camera colour      Bayer mosaic, demosaic and 3x3 colour-correction matrix,
                        which ties fine detail in R, G and B together
  3. Spatial filtering  Gaussian low-pass, Sobel gradient, high-pass residual
  4. Logical masking    edge = (gradient is strong) AND (high-pass is strong)
  5. DCT modification   shift a few mid-frequency luma coefficients per 8x8 block,
                        with one level for edge blocks and one for smooth blocks
  6. JPEG output        saved as <name>_FILTER.jpg

Shifts are multiples of the JPEG quantization step at --survive quality, on
JPEG's own 8x8 grid, so recompressing at that quality doesn't round them away.

    python edge_noise.py photo.png            ->  photo_FILTER.jpg
    python edge_noise.py *.png --count 4 --smooth 1 --save-mask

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

# Standard JPEG luminance quantization table (quality 50).
Q50 = np.array([[16, 11, 10, 16, 24, 40, 51, 61],
                [12, 12, 14, 19, 26, 58, 60, 55],
                [14, 13, 16, 24, 40, 57, 69, 56],
                [14, 17, 22, 29, 51, 87, 80, 62],
                [18, 22, 37, 56, 68, 109, 103, 77],
                [24, 35, 55, 64, 81, 104, 113, 92],
                [49, 64, 78, 87, 103, 121, 120, 101],
                [72, 92, 95, 98, 112, 100, 103, 99]])

# Mid band: diagonals 3-5 of the 8x8 block (0 is the average, 14 the finest).
# Row 0 and column 0 are left out: they draw straight stripes, which the eye
# picks up more easily than the diagonal patterns of the other nine.
_v, _u = np.mgrid[:8, :8]
MID = (_u + _v >= 3) & (_u + _v <= 5) & (_u > 0) & (_v > 0)

# Orthonormal DCT-II matrix: coefficients = D @ block @ D.T
DCT = np.sqrt(2 / 8) * np.cos((2 * _u + 1) * _v * np.pi / 16)
DCT[0] /= np.sqrt(2)
DCT = DCT.astype(np.float32)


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
    if args.demosaic == "off":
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
    return (v * 255).astype(np.float32)


# ---------------------------------------------------------------------- DCT

def to_blocks(plane):
    """Split a 2-D array into (rows, cols, 8, 8), replicating the borders."""
    h, w = plane.shape
    p = np.pad(plane, ((0, -h % 8), (0, -w % 8)), mode="edge")
    return p.reshape(p.shape[0] // 8, 8, p.shape[1] // 8, 8).swapaxes(1, 2)


def from_blocks(blocks, shape):
    rows, cols = blocks.shape[:2]
    return blocks.swapaxes(1, 2).reshape(rows * 8, cols * 8)[:shape[0], :shape[1]]


def forward_dct(plane):
    return DCT @ to_blocks(plane) @ DCT.T


def inverse_dct(coefficients, shape):
    return from_blocks(DCT.T @ coefficients @ DCT, shape)


def quant_steps(quality):
    """JPEG luminance quantization steps at a quality from 1 to 100."""
    scale = 5000 / quality if quality < 50 else 200 - 2 * quality
    return np.clip((Q50 * scale + 50) // 100, 1, 255).astype(np.float32)


def modify_mid_band(rgb, edge_blocks, args, rng):
    """Shift mid-band coefficients. Returns (rgb, original DCT, shifts)."""
    steps = quant_steps(args.survive) * MID
    count = min(args.count, int(MID.sum()))
    # Pure white, black and saturated colours would clip half of each change,
    # so leave headroom of three times its RMS size in smooth areas.
    room = min(3 * args.smooth * float(np.sqrt((steps**2).sum() / MID.sum() * count / 64)), 100)
    rgb = np.clip(rgb, room, 255 - room)
    luma = rgb @ LUMA
    coefficients = forward_dct(luma)

    # Survival depends on the size of each shift, visibility on how many there
    # are, so change only `count` positions, picked at random in every block.
    order = np.where(MID, rng.random(coefficients.shape, dtype=np.float32), 2)
    order = order.reshape(*order.shape[:2], 64)
    picked = np.zeros(order.shape, bool)
    np.put_along_axis(picked, np.argpartition(order, count - 1)[..., :count], True, -1)
    picked = picked.reshape(coefficients.shape)

    signs = rng.integers(0, 2, coefficients.shape, dtype=np.int8) * 2 - 1
    level = np.where(edge_blocks, args.edge, args.smooth).astype(np.float32)
    shifts = signs * level[..., None, None] * steps * picked

    changed = inverse_dct(coefficients + shifts, luma.shape)
    # Adding the same amount to R, G and B changes luma and leaves chroma alone.
    return rgb + (changed - luma)[..., None], coefficients, shifts


def survival(jpeg, quality, coefficients, shifts):
    """Percent of shifts still at half size or more after recompression."""
    moved = shifts != 0
    if not moved.any():
        return None
    buf = io.BytesIO()
    with Image.open(io.BytesIO(jpeg)) as img:
        img.save(buf, "JPEG", quality=quality)
    with Image.open(buf) as img:
        after = forward_dct(np.asarray(img.convert("RGB"), np.float32) @ LUMA)
    return float(np.mean((after - coefficients)[moved] / shifts[moved] >= 0.5) * 100)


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
        img = resample(to_rgb(src), args.resample)

    rgb = camera_colour(np.asarray(img, np.float32), args)
    mask = edge_mask(rgb @ LUMA / 255, args.sigma, args.edge_percent)
    edge_blocks = to_blocks(mask).mean(axis=(2, 3)) >= 1 / 16
    out, coefficients, shifts = modify_mid_band(rgb, edge_blocks, args, rng)
    out = Image.fromarray(np.uint8(np.clip(np.rint(out), 0, 255)))

    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=args.quality, subsampling=0, **opts)
    saved = path.with_name(f"{path.stem}_FILTER.jpg")
    saved.write_bytes(buf.getvalue())

    stats = {"edge_blocks": float(edge_blocks.mean() * 100),
             "survival": survival(buf.getvalue(), args.survive, coefficients, shifts)}
    kept = "no change applied" if stats["survival"] is None else (
        f"{stats['survival']:.0f}% of changes survive JPEG quality {args.survive}")
    print(f"{path} -> {saved}  ({stats['edge_blocks']:.1f}% edge blocks, {kept})")
    if args.save_mask:
        mask_path = path.with_name(f"{path.stem}_MASK.png")
        big = np.repeat(np.repeat(edge_blocks, 8, 0), 8, 1)[:mask.shape[0], :mask.shape[1]]
        Image.fromarray(big.astype(np.uint8) * 255).save(mask_path)
        print(f"  edge blocks -> {mask_path}")
    return saved, stats


def main():
    p = argparse.ArgumentParser(
        description="Modify mid-frequency DCT coefficients, guided by an edge mask.")
    p.add_argument("images", nargs="+", type=Path)
    p.add_argument("--count", type=int, default=3,
                   help="coefficients changed per 8x8 block, 1-9; fewer is less visible (default 3)")
    p.add_argument("--edge", type=float, default=1.25,
                   help="level in edge blocks, in quantization steps (default 1.25)")
    p.add_argument("--smooth", type=float, default=0.75,
                   help="level everywhere else; 0 limits changes to edges, and below about "
                        "0.6 changes stop surviving (default 0.75)")
    p.add_argument("--survive", type=int, default=75,
                   help="JPEG quality the changes should survive (default 75)")
    p.add_argument("--resample", type=float, default=0.9,
                   help="scale to resample through before returning to full size; "
                        "1 turns it off (default 0.9)")
    p.add_argument("--demosaic", choices=["malvar", "bilinear", "off"], default="malvar",
                   help="interpolation after the Bayer mosaic; off skips the mosaic "
                        "and the colour matrix (default malvar)")
    p.add_argument("--bayer", choices=["RGGB", "BGGR", "GRBG", "GBRG"], default="RGGB",
                   help="Bayer pattern (default RGGB)")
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
                   help="also write the edge blocks as <name>_MASK.png")
    args = p.parse_args()
    if (args.sigma <= 0 or args.edge < 0 or args.smooth < 0 or not 0 < args.resample <= 1
            or not 1 <= args.count <= 9
            or not 0 <= args.edge_percent <= 100
            or not 0 <= args.ccm_strength <= 1
            or not 1 <= args.survive <= 100 or not 1 <= args.quality <= 100):
        p.error("need sigma > 0, levels >= 0, count in 1-9, resample and ccm-strength in 0-1, edge-percent in 0-100, "
                "and qualities in 1-100")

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
