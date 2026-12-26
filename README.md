# spacial-filtering

Shifts a few mid-frequency 8x8 DCT coefficients per block of an image. Spatial filtering
(Gaussian, Sobel, high-pass) and a logical mask find the edges, which get a
stronger change than smooth areas. The result is always saved as
`<name>_FILTER.jpg`.

Before that, the image is resampled and put through a simulated camera colour
pipeline: a Bayer mosaic, Malvar-He-Cutler or bilinear demosaicing, and a 3x3
colour-correction matrix. Two of the three colours at every
pixel are then computed from neighbouring samples, which ties R, G and B
together. With Malvar-He-Cutler,
channels that differ in fine detail become more alike, while channels that
already match closely become slightly less so. Bilinear lowers the correlation.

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
- `--demosaic malvar|bilinear|off`, `--bayer RGGB` and `--ccm-strength 1` control the
  camera step; `--ccm` takes your own nine matrix values
- `--resample 0.9` sets the resampling scale; the output keeps the original size
