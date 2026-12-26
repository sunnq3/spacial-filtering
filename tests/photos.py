"""Run the filter on every photo and seed and judge it by REQUIREMENTS.md.

    python tests/photos.py [options for edge_noise.py]

Uses the command line, as a black box. Prints the worst case of every row and
returns 1 if any fails. Results go to tests/results.json.
"""
import json
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")   # one per process
import shutil
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

import measure as m

HERE = Path(__file__).parent
SEEDS = range(1, 6)
NOISE_ONLY = "--warp 0 --jitter 0 --tones 0 --scales 0 --channels 0".split()

# ID: (name, unit, limit in words, True if higher is better)
ROWS = {
    "A1": ("Sharpness, over the limit by", "%", "0", False),
    "A2": ("Grain in smooth areas", "dE", "2.3", False),
    "A3": ("Blotches and tints", "dE", "2.3", False),
    "A4": ("Echo lines beside edges", "x", "1.15", False),
    "A5": ("8x8 grid against a plain save", "x", "1.1", False),
    "A6": ("Brightness", "levels", "1", False),
    "A7": ("Contrast", "%", "1", False),
    "A8": ("Black point", "levels", "1", False),
    "A9": ("Similarity above a half-pixel move", "points", "0", True),
    "B1": ("Kurtosis", "%", "10", False),
    "B2": ("ELA 95 above the original", "levels", "0", False),
    "B3": ("ELA 90 above the original", "levels", "0", False),
    "C1": ("Change left after the re-save", "%", "75", True),
    "C2": ("Change left at half size, 4 px up", "%", "75", True),
    "C3": ("Weakest layer after the re-save", "levels", "0.5", True),
    "C4": ("Sensor noise left after the re-save", "%", "50", True),
    "C5": ("Global tones against a plain save", "x", "3", True),
    "C6": ("Across scales against a plain save", "x", "3", True),
    "C6b": ("Across scales, at most", "points", "5.8", False),
    "C7": ("Between channels against a plain save", "x", "3", True),
    "C7b": ("Between channels, at most", "points", "46", False),
}


def passes(row, value):
    limit = float(ROWS[row][2])
    return value is None or (value >= limit if ROWS[row][3] else value <= limit)


def run(photo, seed, options, folder):
    """The filter's output for one photo, through the command line."""
    path = Path(shutil.copy(photo, folder))
    subprocess.run([sys.executable, "-B", HERE.parent / "edge_noise.py", path, "--seed", str(seed), *options],
                   check=True, capture_output=True, text=True)
    return np.asarray(Image.open(path.with_name(f"{path.stem}_FILTER.jpg")).convert("RGB"))


def judge(job):
    photo, options = job
    a = np.asarray(Image.open(photo).convert("RGB"))
    plain, a75 = m.jpeg(a, 95), m.jpeg(a, 75)
    luma, usual = m.luma(a), m.statistics_moved(a, a75)
    sharp = m.spectrum(luma)
    own = 100 * np.abs(m.spectrum(m.luma(plain)) / sharp - 1)
    still, grid = m.ssim(a, m.moved_half_a_pixel(a)), m.grid(plain)
    ela = m.ela(a, 95), m.ela(a, 90)
    out = []
    for seed in SEEDS:
        with tempfile.TemporaryDirectory() as folder:
            f = run(photo, seed, options, folder)
            noise = [run(photo, seed, [*options, *NOISE_ONLY, *extra], folder) for extra in ((), ("--prnu", "0"))]
        f75 = m.jpeg(f, 75)
        off = 100 * np.abs(m.spectrum(m.luma(f)) / sharp - 1)
        made, kept = f.astype(float) - a, f75.astype(float) - a75
        made_bands, kept_bands = m.bands(m.luma(f) - luma), m.bands(m.luma(f75) - m.luma(a75))
        # Only what still matches the original change counts as left.
        layers = [float((x * y).mean() / max(np.sqrt((x**2).mean()), 1e-9)) for x, y in zip(made_bands, kept_bands)]
        small = m.half(f).astype(float) - m.half(a)
        n0, n75 = (np.subtract(*(x.astype(float) for x in pair))
                   for pair in (noise, [m.jpeg(x, 75) for x in noise]))
        moved, (grain, tint) = m.statistics_moved(a75, f75), m.visible_change(a, f)
        mean, contrast, black = m.haze(a, f)
        own_grid = m.grid(f)
        r = {"A1": float((off - np.maximum(own, 5))[sharp > 3].max(initial=0)), "A2": grain, "A3": tint,
             "A4": m.edge_echoes(a, f), "A5": own_grid / grid if grid and own_grid else None,
             "A6": mean, "A7": contrast, "A8": black, "A9": m.ssim(a, f) - still,
             "B1": m.kurtosis_error(a, f), "B2": m.ela(f, 95) - ela[0], "B3": m.ela(f, 90) - ela[1],
             "C1": m.left(made, kept), "C2": m.left(sum(m.bands(made)[1:]), sum(m.bands(small)[1:])),
             "C3": min(layers), "C4": m.left(n0, n75) if n0.any() else 0.0,
             "C5": moved[0] / usual[0], "C6": moved[1] / usual[1], "C6b": moved[1],
             "C7": moved[2] / usual[2], "C7b": moved[2]}
        out.append({"photo": photo.stem, "seed": seed, "rows": r, "ssim": m.ssim(a, f), "layers": layers,
                    "levels_left": float(np.sqrt(sum(x**2 for x in layers))),
                    "sharp": float(off[sharp > 3].max(initial=0))})
    return out


def judge_all(options=()):
    photos = sorted((HERE / "photos").glob("*.png"))
    assert len(photos) >= 20, "run tests/get_photos.sh first"
    with Pool() as pool:
        return [x for result in pool.imap(judge, [(p, list(options)) for p in photos]) for x in result]


def report(results):
    """Print the worst case per row. Returns the rows that fail."""
    failed = []
    print(f"{'':4} {'':38} {'worst':>8} {'median':>8} {'limit':>7}         runs failing  worst photo/seed")
    for row, (name, unit, limit, high) in ROWS.items():
        known = [(x["rows"][row], x["photo"], x["seed"]) for x in results if x["rows"][row] is not None]
        worst = (min if high else max)(known)
        bad = sum(not passes(row, v[0]) for v in known)
        failed += [row] * bool(bad)
        print(f"{row:4} {name:38} {worst[0]:8.2f} {np.median([v[0] for v in known]):8.2f} "
              f"{'>=' if high else '<='}{limit:>5} {unit:7} {'FAIL' if bad else 'pass'} {bad:3}/{len(known)}  {worst[1]}/{worst[2]}")
    left = [x["levels_left"] for x in results]
    print(f"Change left after the re-save: worst {min(left):.2f}, median {np.median(left):.2f} levels")
    return failed


if __name__ == "__main__":
    found = judge_all(sys.argv[1:])
    (HERE / "results.json").write_text(json.dumps(found))
    failing = report(found)
    print("FAILED: " + ", ".join(failing) if failing else "All passed")
    sys.exit(bool(failing))
