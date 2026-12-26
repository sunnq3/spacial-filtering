# spacial-filtering

Adds noise only to the high-frequency edge regions of an image, using spatial
filtering (Gaussian, Sobel, high-pass) and a logical edge mask. The result is
saved as `<name>_FILTER`.

## Browser

https://sunnq3.github.io/spacial-filtering/

The page runs `edge_noise.py` itself through Pyodide, so images never leave the
device. Camera RAW is command line only, and so is JPEG 2000 in most browsers.

To run it locally: `python -m http.server`, then open http://localhost:8000

## Command line

    pip install pillow numpy
    python edge_noise.py photo.jpg --save-mask

`python edge_noise.py --help` lists the options.
