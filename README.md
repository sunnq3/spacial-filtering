# spacial-filtering

Hides tiny changes in every frequency layer of an image, in luma and colour, and
always saves the result as `<name>_FILTER.jpg`.

1. The image is resampled, then partly blended with a simulated camera colour
   pipeline: Bayer mosaic, Malvar-He-Cutler or bilinear demosaicing, and a 3x3
   colour-correction matrix.
2. Spatial filtering (Gaussian, Sobel, high-pass), local contrast and a logical
   edge mask decide how strongly each pixel may change.
3. Soft grain is made in five layers, from 2-4 px to 32-64 px detail. Each is
   resampled to full size, and all are combined in Y, Cb and Cr.
4. The JPG is re-saved in memory at lower quality to measure how much of every
   layer is left. Coarse layers survive best; JPEG removes most fine colour.

## Browser

https://sunnq3.github.io/spacial-filtering/

The page runs `edge_noise.py` itself through Pyodide, so images never leave the
device. Camera RAW is command line only, and so is JPEG 2000 in most browsers.

To run it locally: `python -m http.server`, then open http://localhost:8000

## Command line

    pip install pillow numpy
    python edge_noise.py photo.png --verbose

- `--strength 1` sets the overall size of the change
- `--balance 0.3` runs from -1 (fine) to 1 (coarse); coarse survives better
- `--colour 0.4`, `--edge 2` and `--smooth 0.6` set where the change goes
- `--test-quality 75` sets the JPEG quality used to measure survival
- `--camera 0.3`, `--demosaic`, `--bayer`, `--ccm-strength` and `--ccm` control the
  camera step, and `--resample 0.9` the resampling
