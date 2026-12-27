"""Rows D1-D12 of REQUIREMENTS.md: every formula against a known answer."""
import re
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy.ndimage import binary_dilation, gaussian_filter

import measure as m

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
import edge_noise as e  # noqa: E402

SHAPE = (512, 768)
SEEDS = range(1, 6)
ARGS = dict(layers=None, size=-0.5, prnu=1, jitter=0.25, sharpness=1)


def natural(seed=0, contrast=45.0, shape=SHAPE):
    """Noise with the 1/f spectrum of photos, 8 to 247."""
    rng = np.random.default_rng(seed)
    f = np.hypot(np.fft.fftfreq(shape[0])[:, None], np.fft.rfftfreq(shape[1])[None])
    x = np.fft.irfft2(np.fft.rfft2(rng.standard_normal(shape)) / np.maximum(f, 1 / 256), shape)
    return np.clip(128 + contrast * x / x.std(), 8, 247).astype(np.float32)


def colour(seed=0):
    """Three channels that are related but not the same."""
    base = natural(seed, 35)
    return [np.clip(base + natural(seed + k, 14) - 128, 0, 255) for k in (100, 200, 300)]


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, float) ** 2)))


def test_D1_layers_add_up():
    x = natural()
    assert np.abs(e.join_layers(e.split_layers(x)) - x).max() < 0.001


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("amount", (0.4, 1.0))
def test_D2_warp_moves_by_the_requested_amount(seed, amount):
    mesh = e.warp_mesh(SHAPE[::-1], amount, np.random.default_rng(seed))
    ramps = np.meshgrid(*(np.arange(n, dtype=np.float32) for n in SHAPE[::-1]))
    # On a ramp of one level per pixel, the change is the displacement.
    moved = [(e.warp(Image.fromarray(r), mesh) - r)[4:-4, 4:-4] for r in ramps]
    size = [rms(d) for d in moved]
    assert size == pytest.approx([amount] * 2, rel=0.10)
    assert max(np.abs(d).max() for d in moved) < 4 * amount


def test_D2_warp_keeps_the_brightness_of_8_bit_images():
    grey = np.uint8(natural())
    out = e.warp(Image.fromarray(grey), e.warp_mesh(SHAPE[::-1], 0.4, np.random.default_rng(1)))
    assert abs(out.mean() - grey.mean()) < 0.05


@pytest.mark.parametrize("seed", SEEDS)
def test_D3_jitter_changes_by_the_requested_share(seed):
    layer = np.random.default_rng(50 + seed).standard_normal(SHAPE).astype(np.float32) * 2
    got = rms(e.jitter_blocks(layer, 0.2, np.random.default_rng(seed)) - layer)
    assert got == pytest.approx(0.2 * rms(layer), rel=0.15)


@pytest.mark.parametrize("seed", SEEDS)
def test_D3_jitter_leaves_clean_areas_clean(seed):
    y, x = np.mgrid[:256, :256]
    edge = np.float32(60 + 140 / (1 + np.exp(-(x * 0.9 + y * 0.35 - 160))))    # one slanted edge
    out = e.jitter_layers(edge, Namespace(**ARGS), seed)
    near = binary_dilation(np.abs(edge - gaussian_filter(edge, 2)) > 1, iterations=2)
    assert np.abs(out - edge)[~near].max() < 0.5


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("amount", (2, 4))
def test_D4_tone_curve(seed, amount):
    grey = natural(seed)
    grey[:4], grey[-4:] = 0, 255
    out = e.tone_curve([grey] * 3, amount, np.random.default_rng(seed))[0]
    assert rms(out - grey) == pytest.approx(amount, rel=0.05)
    assert abs(out.mean() - grey.mean()) < 0.1
    assert out.std() == pytest.approx(grey.std(), rel=0.001)
    assert np.abs(out[:4]).max() < 0.01 and np.abs(out[-4:] - 255).max() < 0.01
    order = np.argsort(grey, axis=None)
    assert np.diff(out.ravel()[order]).min() > -0.01


def test_D4_tone_curve_takes_values_outside_the_range():
    # Warping with a bicubic filter overshoots at clipped edges.
    grey = natural()
    grey[:200] = 262
    grey[-20:] = -6
    assert np.isfinite(e.tone_curve([grey] * 3, 2, np.random.default_rng(1))[0]).all()


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("gain", (0.3, -0.3))
def test_D5_scale_links(seed, gain):
    planes = colour(seed)
    # Real texture comes in patches; without them there is no link to change.
    patches = np.exp(gaussian_filter(np.random.default_rng(seed).standard_normal(SHAPE), 24) * 40)
    before = [e.split_layers(128 + (p - 128) * np.clip(patches, 0.1, 3)) for p in planes]
    after = [list(c) for c in before]
    e.relink_scales(after, gain)
    links = lambda layers, n: np.corrcoef(
        e.local_energy([c[n] for c in layers]).ravel(),
        e.resize(e.local_energy([c[n + 1] for c in before]), before[0][n].shape).ravel())[0, 1]
    for n in range(e.LAYERS - 1):
        for a, b in zip(before, after):
            assert rms(b[n]) == pytest.approx(rms(a[n]), rel=0.01)
        if e.RESCALE[n]:
            assert (links(after, n) > links(before, n)) == (gain > 0)
        else:
            assert links(after, n) == pytest.approx(links(before, n), abs=1e-4)


@pytest.mark.parametrize("seed", SEEDS)
def test_D6_channel_links(seed):
    before = [e.split_layers(p) for p in colour(seed)]
    after = [list(c) for c in before]
    e.relink_channels(after, 0.2, np.random.default_rng(seed))
    # Follow the documented recipe with the same random numbers.
    rng = np.random.default_rng(seed)
    pick = np.triu_indices(3, 1)
    for n in range(e.LAYERS + 1):
        a, b = (np.stack([c[n].ravel() for c in x]).astype(float) for x in (before, after))
        shift = rng.uniform(0.6, 1.4, (3, 3)) * 0.2 * e.RELINK[n]
        target = np.tanh(np.arctanh(np.corrcoef(a)[pick]) + shift[pick])
        assert np.abs(np.corrcoef(b)[pick] - target).max() < 0.005
        assert b.std(1) == pytest.approx(a.std(1), rel=0.01)


@pytest.mark.parametrize("seed", SEEDS)
def test_D7_sensor_noise_strength(seed):
    args, one = Namespace(**ARGS), np.ones(SHAPE, np.float32)
    patterns = [e.prnu_pattern(SHAPE, args, seed, c) for c in range(3)]
    for level in (50, 100, 200):
        flat = one * level
        assert rms(e.add_prnu(flat, patterns[0], one, args) - flat) == pytest.approx(level * 0.01, rel=0.05)
    assert not e.add_prnu(one * 0, patterns[0], one, args).any()
    r = np.corrcoef([p.ravel() for p in patterns])[np.triu_indices(3, 1)]
    assert np.abs(r).max() < 0.05


def test_D7_sensor_noise_has_no_lines():
    # Averaged over the seeds: one image has too few coarse waves to judge.
    power = np.mean([np.abs(np.fft.fft2(e.prnu_pattern((512, 512), Namespace(**ARGS), seed, 0)
                                        * np.outer(*[np.hanning(512)] * 2))) ** 2 for seed in SEEDS], 0)
    fy, fx = np.meshgrid(*[np.fft.fftfreq(512)] * 2, indexing="ij")
    radius, angle = np.hypot(fy, fx), np.degrees(np.arctan2(fy, fx)) % 180
    for low, high in ((1 / 32, 1 / 16), (1 / 16, 1 / 8), (1 / 8, 1 / 4), (1 / 4, 1 / 2)):
        ring = (radius >= low) & (radius < high)
        sectors = [power[ring & (np.abs((angle - a + 90) % 180 - 90) < 15)].mean() for a in range(0, 180, 30)]
        assert max(sectors) / np.mean(sectors) < 1.25, f"{1 / high:.0f}-{1 / low:.0f} px: {np.round(sectors / np.mean(sectors), 2)}"


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("shape", (SHAPE, (1300, 1500)))
def test_D8_sharpness_match_undoes_a_blur(seed, shape):
    # This blur takes a gain of up to 2.4 to undo; the filter stops at 3.
    x = natural(seed, shape=shape)
    window = e.centre_window(shape)
    out = e.match_sharpness(gaussian_filter(x, 0.3), e.sharpness_profile(x[window]), Namespace(**ARGS), window)
    a, b = m.spectrum(x[window]), m.spectrum(out[window])
    assert (100 * np.abs(b / a - 1)[a > 3]).max() < 2


@pytest.mark.parametrize("target", (5, 8, 14))
def test_D9_kurtosis_match(target):
    x = np.random.default_rng(1).laplace(size=SHAPE).astype(np.float32) * 6 + 128
    out = e.match_kurtosis(x, [target] * 3)
    got = [e.kurtosis(b) for b in e.split_layers(out)[:3]]
    assert got == pytest.approx([target] * 3, rel=0.02)


def test_D10_numbers_shown_are_right():
    a = np.uint8(np.stack(colour(), -1))
    b = m.jpeg(a, 60)
    assert e.similarity(np.float32(a @ m.LUMA), np.float32(b @ m.LUMA)) == pytest.approx(m.ssim(a, b), abs=1)
    for quality in (95, 90):
        assert e.error_level(b, quality) == pytest.approx(m.ela(b, quality), abs=0.02)


def test_D11_page_and_command_line_have_the_same_defaults():
    page = dict(re.findall(r'<input type="range" id="(\w+)"[^>]* value="([-\d.]+)"', (ROOT / "index.html").read_text()))
    text = " ".join(subprocess.run([sys.executable, ROOT / "edge_noise.py", "--help"], capture_output=True,
                                   text=True, check=True).stdout.split())
    percent = re.search(r"PERCENT = new Set\(\[(.*?)\]\)", (ROOT / "app.js").read_text())[1]
    checked = 0
    for name, value in page.items():
        found = re.search(rf"--{name.replace('_', '-')} [A-Z_]+ (?:(?!--).)*?\(default ([-\d.]+)\)", text)
        if found:
            assert float(value) / (100 if f'"{name}"' in percent else 1) == float(found[1]), name
            checked += 1
    assert checked == 12


def test_D12_measurements_give_known_answers():
    a = np.uint8(np.stack(colour(), -1))
    assert m.sharpness_error(a, a) == m.kurtosis_error(a, a) == m.tones(a, a) == 0
    assert m.ssim(a, a) == pytest.approx(100)
    assert np.abs(sum(m.bands(a.astype(float))) - a).max() < 1e-6
    assert m.left(np.ones((4, 4)), np.full((4, 4), 0.25)) == pytest.approx(25)
    low = np.uint8(np.clip(a, 0, 245))
    assert m.tones(low, low + 5) == pytest.approx(5)
    assert m.haze(low, low + 5) == pytest.approx((5, 0, 5), abs=1e-6)
    # Detail made 10% stronger must read as 10%.
    x = natural(contrast=30)
    assert m.spectrum(128 + (x - 128) * 1.1) / m.spectrum(x) == pytest.approx(np.full(24, 1.1), abs=1e-3)
    # A grey photo with one lightness step: dE equals the change in L*.
    flat = np.full((64, 64, 3), 119, np.uint8)
    assert m.visible_change(flat, flat + 3)[1] == pytest.approx(m.rgb2lab(flat + 3)[0, 0, 0] - m.rgb2lab(flat)[0, 0, 0], abs=0.01)
    # An echo line drawn beside a clean edge must raise the echo measure.
    edge = np.random.default_rng(0).normal(80, 1, (256, 256))
    edge[:, 128:] += 120
    echo = edge.copy()
    echo[:, 120:122] += 8
    edge, echo = (np.uint8(np.repeat(np.clip(v, 0, 255)[..., None], 3, -1)) for v in (edge, echo))
    assert m.edge_echoes(edge, edge) == 1 and m.edge_echoes(edge, echo) > 1.5


@pytest.mark.parametrize("size", ((1, 1), (2, 3), (31, 200), (32, 32), (33, 500)))
@pytest.mark.parametrize("kind", ("flat", "noise", "ramp"))
def test_D13_odd_images_go_through(tmp_path, size, kind):
    rng, (h, w) = np.random.default_rng(1), size
    pixels = {"flat": np.full((h, w, 3), 90), "noise": rng.integers(0, 256, (h, w, 3)),
              "ramp": np.repeat(np.linspace(0, 255, w).round()[None, :, None], h, 0).repeat(3, 2)}[kind]
    Image.fromarray(np.uint8(pixels)).save(tmp_path / "x.png")
    subprocess.run([sys.executable, "-B", ROOT / "edge_noise.py", tmp_path / "x.png", "--seed", "1"],
                   check=True, capture_output=True)
    assert Image.open(tmp_path / "x_FILTER.jpg").size == (w, h)
