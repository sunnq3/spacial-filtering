# spacial-filtering

Hides tiny changes in every frequency layer of an image, in luma and colour, and
always saves the result as `<name>_FILTER.jpg`.

1. The image is resampled, then partly blended with a simulated camera colour
   pipeline: Bayer mosaic, Malvar-He-Cutler or bilinear demosaicing, and a 3x3
   colour-correction matrix.
2. The image is split into five detail layers and a base. Inside each one, five
   structure steps move statistics rather than add noise: a near-identity PCA
   rotation of the colour channels, local rank remapping, sub-pixel shifts along
   the structure tensor, swaps of small texture patches, and a directional change
   in the correlation between neighbouring pixels. A clarity pass then restores each
   layer's own contrast and calms the coarse layers, which would look hazy.
3. Spatial filtering (Gaussian, Sobel, high-pass), local contrast and a logical
   edge mask decide how strongly each pixel may change.
4. Soft grain is made in five layers, from 2-4 px to 32-64 px detail. Each is
   resampled to full size, and all are combined in Y, Cb and Cr.
5. The three finest layers are reshaped so their kurtosis matches the original. Then
   the sharpness profile, the strength of detail at 24 sizes measured before any
   change, is put back, including what saving as JPG takes away.
6. The JPG is saved three times at quality 90 with 4:2:0 colour, so it barely
   changes when saved again. That keeps error level analysis (ELA) low.
7. The JPG is re-saved in memory at lower quality to measure how much of every
   layer is left, and how far channel covariance, GLCM co-occurrence, gradient
   covariance and local tones moved from the original.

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

- `--strength 1` sets the overall size of the change
- `--balance 0.3` runs from -1 (fine) to 1 (coarse); coarse survives better
- `--colour 0.4`, `--edge 2` and `--smooth 0.6` set where the change goes
- `--layers 1 1 1 1 1 1` scales everything per layer, fine to coarse, then the base
- `--rotate 2`, `--remap 0.04`, `--shift 0.3` and `--swap 0.5` set the structure steps
- `--relate 0.5` changes the correlation between neighbouring pixels: up along one
  axis, down along the other
- `--clarity 1` removes haze; lower lets tones and colours move further
- `--sharpness 1` holds fine detail at the original's level
- `--chroma full` keeps fine colour changes in the JPG, but raises ELA
- `--quality 90`, `--settle 3` and `--kurtosis 1` control the output file
- `--test-quality 75` sets the JPEG quality used to measure survival
- `--camera 0.3`, `--demosaic`, `--bayer`, `--ccm-strength` and `--ccm` control the
  camera step, and `--resample 1.1` the resampling
