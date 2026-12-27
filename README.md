# spacial-filtering

Splits an image into its red, green and blue channels, changes each one on its own,
changes how they relate to each other, merges them, and saves the result as `<name>_FILTER.jpg`.

Except for step 3, every channel is treated as a greyscale image by itself:

1. A smooth, non-rigid warp moves everything by a fraction of a pixel. The channels
   share one displacement field, so they stay in register.
2. The channel is split into five detail layers and a base. In the middle layers the
   singular values of every 8x8 block are scaled at random, which makes existing
   texture stronger or weaker without adding a pattern.
3. All three channels together, over the whole image:
   - global: a smooth curve reshapes the tone distribution without changing the mean
     or the contrast;
   - across scales: each layer is scaled by the local strength of the next coarser one,
     which tightens or loosens the link between detail sizes;
   - between channels: a 3x3 matrix per layer moves the correlation between red, green
     and blue, with the smallest change to the pixels that gets there.
4. Spatial filtering (Gaussian, Sobel, high-pass), local contrast and a logical edge
   mask decide how strong the sensor noise is at each pixel of a channel.
5. Each channel is multiplied by its own fine PRNU pattern.
6. The kurtosis of its three finest layers and the strength of its detail at 24
   sizes, both measured before any change, are put back.

Before the real run, five trial versions of the centre are built, saved and measured.
They set how strong each change may be in this photo: as strong as possible, aiming for a
result that is closer to the original than the same photo moved by half a pixel, grain in
smooth areas under the visible limit, and error level analysis (ELA) that reads no
higher than for the original. The JPG keeps full colour resolution.

The result is then re-saved at lower quality, and shrunk to half size and back, to measure how
much of each layer's change is still there in every channel.

## Browser

https://sunnq3.github.io/spacial-filtering/

The page runs `edge_noise.py` itself through Pyodide, so images never leave the
device. Camera RAW is command line only, and so is JPEG 2000 in most browsers.

A progress bar shows the current step and the time left. Changing a setting stops the
running job and starts again from the last step that is still valid.

Every slider has a number box and a tick at its default. Double-clicking a slider resets
it, as does the arrow that appears once it is moved. Each panel and the whole page can
be reset too.

The RGB, Red, Green and Blue buttons switch every window and the histogram between the
merged image and one greyscale channel.

The original, filtered and difference windows zoom and pan together: scroll to zoom,
drag to pan, `0` to fit. The interface font is IBM Plex (SIL Open Font License).

To run it locally: `python -m http.server`, then open http://localhost:8000

## Command line

    pip install pillow numpy
    python edge_noise.py photo.png --verbose

- `--warp 0.6` is the largest average movement in pixels; less is used where it would show
- `--jitter 0.25` is the random change of the singular values in the middle layers
- `--tones 3.8`, `--scales 3.5` and `--channels 4.2` change the tone distribution and the
  links between detail sizes and between the colour channels, in times what an ordinary
  JPEG save at quality 75 does to the same photo
- `--prnu 1` is the sensor noise in percent of the brightness; `--size` runs from -1
  (fine) to 1 (coarse), and `--edge 3` and `--smooth 0.2` set where it goes
- `--layers 1 1 1 1 1` scales jitter and noise per layer, fine to coarse
- `--sharpness 1` keeps the original's detail strength
- `--quality 95` is the highest JPEG quality of the output file, `--test-quality 75` the one used
  to measure what is left

## Tests

[tests/REQUIREMENTS.md](tests/REQUIREMENTS.md) lists what is measured, the formulas and
the limits.

    pip install pytest scipy scikit-image
    tests/get_photos.sh                 # 24 Kodak photos
    python -m pytest tests/test_formulas.py
    python tests/photos.py              # 24 photos x 5 seeds, prints the worst case
