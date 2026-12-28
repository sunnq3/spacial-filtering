"""Clean up JPEG block edges and colour splotches. Unfinished: functions only,
there is no command to run yet.

JPEG cuts each plane into 8x8 blocks and rounds every block on its own, so
neighbouring blocks get slightly different colours.
  find_grid    where the blocks start and how coarsely they were rounded,
               measured from the pixels
  clean_plane  cleans on 8x8 blocks in every possible position and averages; no
               value moves further than the rounding could have moved it
  find_shift   how far each part of an image sits from the same part of another
               version of it, for lining the two up before comparing them;
               `sample` applies it

Requires:  pip install pillow numpy
"""
import numpy as np

from edge_noise import gaussian_blur, tables

DCT = np.float32([[np.sqrt((1 if k == 0 else 2) / 8) * np.cos(np.pi * (2 * n + 1) * k / 16)
                   for n in range(8)] for k in range(8)])
THRESHOLD = 0.5      # detail below this share of a rounding step is treated as an error
GUESS = 85           # JPEG quality assumed when a grid shows but its steps can't be read


# ---------------------------------------------------------------- colour planes

def to_planes(rgb):
    """Brightness and the two colour differences, as JPEG stores them."""
    r, g, b = np.moveaxis(rgb.astype(np.float32), 2, 0)
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return [y, (b - y) * np.float32(0.5 / 0.886), (r - y) * np.float32(0.5 / 0.701)]


def to_rgb(planes):
    y, cb, cr = planes
    r, b = y + 1.402 * cr, y + 1.772 * cb
    return np.stack([r, (y - 0.299 * r - 0.114 * b) / 0.587, b], -1)


def halve(plane):
    """Colour at half size, undoing the smooth enlargement JPEG readers use."""
    h, w = plane.shape
    p = np.pad(plane, ((0, h % 2), (0, w % 2)), mode="edge")
    small = (p[::2, ::2] + p[1::2, ::2] + p[::2, 1::2] + p[1::2, 1::2]) / 4
    out = small
    for _ in range(12):
        out = out + small - _spread(out)
    return out


def _spread(p):
    """What enlarging smoothly and averaging back does to a plane."""
    for axis in (0, 1):
        q = np.pad(p, [(1, 1) if a == axis else (0, 0) for a in (0, 1)], mode="edge")
        lo, hi = (q[:-2], q[2:]) if axis == 0 else (q[:, :-2], q[:, 2:])
        p = 0.75 * p + 0.125 * (lo + hi)
    return p


def double(small, shape):
    """The smooth enlargement itself."""
    for axis in (0, 1):
        q = np.pad(small, [(1, 1) if a == axis else (0, 0) for a in (0, 1)], mode="edge")
        q = np.moveaxis(q, axis, 0)
        out = np.empty((2 * (len(q) - 2), q.shape[1]), np.float32)
        out[::2] = 0.75 * q[1:-1] + 0.25 * q[:-2]
        out[1::2] = 0.75 * q[1:-1] + 0.25 * q[2:]
        small = np.moveaxis(out, 0, axis)
    return small[:shape[0], :shape[1]]


# --------------------------------------------------------------- finding the grid

def blocks(plane, y=0, x=0):
    """All whole 8x8 blocks of a grid that starts at (y, x), as an (n, 8, 8) array."""
    rows, cols = (plane.shape[0] - y) // 8, (plane.shape[1] - x) // 8
    cut = plane[y:y + rows * 8, x:x + cols * 8]
    return cut.reshape(rows, 8, cols, 8).swapaxes(1, 2).reshape(-1, 8, 8), rows, cols


def comb(values, step):
    """1 when all values are multiples of `step`, about 0 when they are unrelated."""
    use = values[np.abs(values) > step / 2]
    return float(np.cos(2 * np.pi * use / step).mean()) if len(use) >= 40 else 0.0


def read_steps(plane, y, x):
    """Rounding step of every frequency, measured from the pixels; 0 if unknown."""
    found = DCT @ blocks(plane, y, x)[0] @ DCT.T
    steps = np.zeros((8, 8), np.float32)
    for v in range(8):
        for u in range(8):
            values = found[:, v, u]
            scores = np.array([comb(values, s) for s in range(2, 65)])
            if scores.max() > 0.45:
                steps[v, u] = 2 + np.flatnonzero(scores > 0.7 * scores.max())[-1]
    return steps


def fit_quality(steps, kind):
    """The standard table closest to the steps that could be read, as a quality."""
    known = steps > 0
    if known.sum() < 3:
        return None
    error = lambda q: np.abs(np.log(table(q, kind)[known] / steps[known])).mean()
    return min(range(20, 100), key=error)


def table(quality, kind):
    return np.float32(tables(quality)[kind]).reshape(8, 8)


def find_phase(plane):
    """Where the 8x8 grid starts: (y, x, how clearly the borders stand out)."""
    start, clear = [], []
    for axis in (0, 1):
        p = np.moveaxis(plane, axis, 0)
        # A border is a step that the pixels on either side don't lead up to.
        jump = np.abs(3 * (p[2:-1] - p[1:-2]) - (p[3:] - p[:-3]))
        line = np.minimum(jump, 12).mean(1)
        mean = np.array([line[k::8].mean() for k in range(8)])
        k = int(mean.argmax())
        rest = np.delete(mean, k)
        start.append((k + 2) % 8)
        clear.append((mean[k] - rest.mean()) / max(float(rest.std()), 0.01 * float(rest.mean()), 1e-4))
    return *start, min(clear)


def find_grid(plane, kind):
    """(y, x, steps) of the JPEG grid in a plane, or None if there is none."""
    if min(plane.shape) < 32:
        return None
    y, x, clear = find_phase(plane)
    middle = tuple(slice(max(0, (n - 1024) // 2 // 8 * 8), None) for n in plane.shape)
    steps = read_steps(plane[middle][:1032, :1032], y, x)
    quality = fit_quality(steps, kind)
    if quality is None:
        return (y, x, table(GUESS, kind), None) if clear > 8 else None
    return y, x, np.where(steps > 0, steps, table(quality, kind)), quality


# -------------------------------------------------------------- cleaning a plane

def smooth_blocks(plane, limit, offsets):
    """Drop detail weaker than `limit` in 8x8 blocks at every offset, and average.

    Blocks that need few frequencies count for more: those are the smooth ones,
    where an error shows, and blocks that hold a hard edge would add echoes.
    """
    h, w = plane.shape
    p = np.pad(plane, 8, mode="symmetric" if min(h, w) >= 8 else "edge")
    p = np.pad(p, ((0, -p.shape[0] % 8 + 8), (0, -p.shape[1] % 8 + 8)), mode="edge")
    total, weight = np.zeros_like(p), np.zeros_like(p)
    for y, x in offsets:
        b, rows, cols = blocks(p, y, x)
        f = DCT @ b @ DCT.T
        keep = np.abs(f) > limit
        keep[:, 0, 0] = True
        share = 1 / keep.sum((1, 2), dtype=np.float32)[:, None, None]
        b = (DCT.T @ (f * keep) @ DCT) * share
        area = np.s_[y:y + rows * 8, x:x + cols * 8]
        total[area] += b.reshape(rows, cols, 8, 8).swapaxes(1, 2).reshape(rows * 8, cols * 8)
        weight[area] += np.broadcast_to(share, b.shape).reshape(rows, cols, 8, 8).swapaxes(1, 2).reshape(rows * 8, cols * 8)
    return (total / weight)[8:8 + h, 8:8 + w]


def hold(clean, plane, grid, room=0.5):
    """Keep every value within the rounding JPEG did: half a step either way."""
    y, x, steps = grid[:3]
    pad = [(8 - n if n else 0, 8) for n in (y, x)]
    a, b = (np.pad(p, pad, mode="edge") for p in (clean, plane))
    change, rows, cols = blocks(a - b)
    f = np.clip(DCT @ change @ DCT.T, -room * steps - 0.5, room * steps + 0.5)
    out = b
    out[:rows * 8, :cols * 8] += (DCT.T @ f @ DCT).reshape(rows, cols, 8, 8).swapaxes(1, 2).reshape(rows * 8, cols * 8)
    return out[pad[0][0]:pad[0][0] + plane.shape[0], pad[1][0]:pad[1][0] + plane.shape[1]]


OFFSETS = [(y, x) for y in range(8) for x in range(8)]


def clean_plane(plane, grid, amount=1.0, offsets=OFFSETS):
    if grid is None:
        return plane
    limit = THRESHOLD * amount * grid[2]
    return hold(smooth_blocks(plane, limit, offsets), plane, grid)


# ------------------------------------------------------- undoing a small shift

def sample(plane, dy, dx):
    """The plane read at (y + dy, x + dx), with bicubic interpolation."""
    h, w = plane.shape
    out = np.empty_like(plane)
    p = np.pad(plane, 2, mode="edge")
    rows = max(8, 262144 // w)
    curve = lambda t: ((-0.5 * t + 1) * t - 0.5) * t                  # Catmull-Rom weights
    middle = lambda t: (1.5 * t - 2.5) * t * t + 1
    for top in range(0, h, rows):
        part = np.s_[top:min(top + rows, h)]
        y = np.clip(np.arange(h, dtype=np.float32)[part, None] + dy[part], 0, h - 1)
        x = np.clip(np.arange(w, dtype=np.float32)[None] + dx[part], 0, w - 1)
        iy, ix = y.astype(np.int32), x.astype(np.int32)
        ty, tx = y - iy, x - ix
        wy, wx = ([curve(t), middle(t), middle(1 - t), curve(1 - t)] for t in (ty, tx))
        base = (iy + 1) * p.shape[1] + ix + 1
        flat, total = p.ravel(), 0
        for a in range(4):
            line = sum(flat[base + a * p.shape[1] + b] * wx[b] for b in range(4))
            total = total + line * wy[a]
        out[part] = total
    return out


def find_shift(moved, original):
    """How far every part of `moved` sits from the same part of `original`.

    Compares fine detail in a soft window around each pixel, wide windows first.
    Flat areas have nothing to compare and take the shift of what is near them.
    """
    detail = lambda p: gaussian_blur(p, 0.7) - gaussian_blur(p, 6)
    fixed, dy, dx = detail(original), *np.zeros((2, *original.shape), np.float32)
    for sigma in SHIFT_WINDOWS:
        now = detail(sample(moved, dy, dx))
        gy, gx = np.gradient((now + fixed) / 2)
        miss = fixed - now
        soft = lambda p: gaussian_blur(p, sigma)
        yy, xx, xy = soft(gy * gy), soft(gx * gx), soft(gx * gy)
        ry, rx = soft(gy * miss), soft(gx * miss)
        few = 0.5 + 0.02 * (yy + xx)              # keeps the last shift where detail is weak
        yy, xx = yy + few, xx + few
        det = yy * xx - xy * xy
        dy = dy + np.clip((xx * ry - xy * rx) / det, -1, 1)
        dx = dx + np.clip((yy * rx - xy * ry) / det, -1, 1)
    return dy, dx


SHIFT_WINDOWS = (24, 24, 12, 12, 8, 8, 5, 5)
