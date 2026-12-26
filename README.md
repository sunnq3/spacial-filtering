# spacial-filtering

Shifts a few mid-frequency 8x8 DCT coefficients per block of an image. Spatial filtering
(Gaussian, Sobel, high-pass) and a logical mask find the edges, which get a
stronger change than smooth areas. The image is resampled first, and the result
is always saved as `<name>_FILTER.jpg`.

The shifts are multiples of JPEG's quantization steps on JPEG's own 8x8 grid, so
they survive recompression at the chosen quality.

## Browser

https://sunnq3.github.io/spacial-filtering/

The page runs `edge_noise.py` itself through Pyodide, so images never leave the
device. Camera RAW is command line only, and so is JPEG 2000 in most browsers.

To run it locally: `python -m http.server`, then open http://localhost:8000

## Command line

    pip install pillow numpy
    python edge_noise.py photo.png --save-mask

- `--count 3` sets how many coefficients change per block; fewer is less visible
- `--edge 1.25` and `--smooth 0.75` set the levels; `--smooth 0` limits changes to edges
- `--survive 75` sets the JPEG quality the changes should survive
- `--resample 0.9` sets the resampling scale; the output keeps the original size
