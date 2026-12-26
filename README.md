# spacial-filtering

Hides small changes that last in every frequency layer of an image, and always
saves the result as `<name>_FILTER.jpg`.

1. A smooth, non-rigid warp moves everything by a fraction of a pixel.
2. The image is split into five detail layers and a base. In the middle layers the
   singular values of every 8x8 RGB block are scaled at random, which makes existing
   texture stronger or weaker without adding a pattern.
3. Spatial filtering (Gaussian, Sobel, high-pass), local contrast and a logical edge
   mask decide how strong the sensor noise is at each pixel.
4. Red, green and blue are each multiplied by their own PRNU pattern, made in five
   octaves from 2-4 px to 32-64 px, and merged again.
5. The kurtosis of the three finest layers and the strength of detail at 24 sizes,
   both measured before any change, are put back.
6. The JPG is saved three times with random rounding in YCbCr. The repeats keep error
   level analysis (ELA) low; the rounding keeps values from settling on one lattice.
7. The result is re-saved at lower quality, and shrunk to half size and back, to
   measure how much of each layer's change is still there.

## Browser

https://sunnq3.github.io/spacial-filtering/

The page runs `edge_noise.py` itself through Pyodide, so images never leave the
device. Camera RAW is command line only, and so is JPEG 2000 in most browsers.

A progress bar shows the current step and the time left. Changing a setting stops the
running job and starts again from the last step that is still valid.

The original, filtered and difference windows zoom and pan together: scroll to zoom,
drag to pan, `0` to fit. The interface font is IBM Plex (SIL Open Font License).

To run it locally: `python -m http.server`, then open http://localhost:8000

## Command line

    pip install pillow numpy
    python edge_noise.py photo.png --verbose

- `--warp 0.4` is the average movement in pixels
- `--jitter 0.25` is the random change of the singular values in the middle layers
- `--prnu 1` is the sensor noise in percent of the brightness; `--size` runs from -1
  (fine) to 1 (coarse), and `--edge 2` and `--smooth 0.6` set where it goes
- `--layers 1 1 1 1 1` scales jitter and noise per layer, fine to coarse
- `--sharpness 1` keeps the original's detail strength
- `--quality 90` is the output file's JPEG quality, `--test-quality 75` the one used
  to measure what is left
