# Requirements

Written before the first run. O is the original, F the output file at the default
settings, "plain" is O saved once as JPEG quality 95. "After the re-save" means saved
again at quality 75. Every limit applies to the **worst** of 24 photos x 5 seeds.

The goal is a sweet spot: of all settings that pass every row, take the one that leaves
the most change behind after the re-save.

## Must not be visible

| ID | Measured | Formula | Limit | Why this limit |
|---|---|---|---|---|
| A1 | Sharpness | largest abs(F/O - 1) of the mean spectrum amplitude over 24 sizes, 32 to 1.4 px, for sizes holding over 3 levels | 5%, or plain's own deviation at that size if larger | People start to see contrast differences at about 10%; half of that counts as equal |
| A2 | Grain in smooth areas | 99th percentile of CIELAB dE after a 1 px blur | 2.3 | Just noticeable difference in CIELAB (Mahy 1994). A plain save reaches 1.8 |
| A3 | Blotches and tints | same after an 8 px blur | 2.3 | Same. A plain save reaches 0.8 |
| A4 | Echo lines beside edges | RMS detail 4-12 px from strong edges, where O is clean, F / O | 1.15 | The worst plain save reaches 1.14 |
| A5 | 8x8 grid | step across block borders / step elsewhere, in smooth areas | 1.1 x plain | No more grid than saving a JPG once gives |
| A6 | Brightness | abs(mean F - mean O) | 1 level | One step of an 8-bit image |
| A7 | Contrast | abs(std F / std O - 1) | 1% | Haze lowers contrast; the detection threshold is about 1% |
| A8 | Black point | 1st percentile of F - of O | 1 level | Haze lifts blacks; one step |
| A9 | Similarity | SSIM(O, F) | SSIM(O, O moved by half a pixel) | Nobody can see a photo move by half a pixel |

## Forensic measurements

| ID | Measured | Formula | Limit | Why this limit |
|---|---|---|---|---|
| B1 | Kurtosis | largest abs(F/O - 1) over the three finest octaves | 10% | A plain save at quality 75 moves it by up to 8.7% |
| B2 | ELA at 95 | mean abs(x - save(x, 95)) | not above O | "Low" means not above the photo it came from |
| B3 | ELA at 90 | same at 90 | not above O | Same |

## Must last

| ID | Measured | Formula | Limit | Why this limit |
|---|---|---|---|---|
| C1 | Whole change after the re-save | projection of the change after onto the change before | 75% | Three quarters kept: most of it |
| C2 | Change from 4 px up after half size and back | same | 75% | Same. Finer detail can't exist at half size |
| C3 | Every layer changed | RMS luma change left after the re-save, weakest octave or base | 0.5 levels | Below half a level, rounding to 8 bits can erase it |
| C4 | Sensor noise by itself after the re-save | projection, with every other step off | 50% | More kept than lost |
| C5 | Global tones | earth mover's distance after the re-save | 3 x what a quality 75 save does to O | Beyond ordinary handling, by the usual factor of 3 |
| C6 | Links across scales | mean change of the correlation of log local energy between octaves | 3 x the same, at most 5.8 points | 5.8 is the spread (1 SD) between these photos, so it stays a normal photo |
| C7 | Links between channels | mean change of Fisher z of RG, RB, GB from 8 px up | 3 x the same, at most 46 points | Same, spread 46 |

## Formulas, on synthetic images with known answers

| ID | Step | Must hold |
|---|---|---|
| D1 | Layers | split and join gives the image back within 0.001 levels |
| D2 | Warp | RMS displacement is the requested one within 10%, never over 4 x it |
| D3 | Jitter | a layer changes by the requested share within 15%; nothing appears 3 px or more outside existing detail |
| D4 | Global tones | RMS change is the requested one within 5%; mean within 0.1 level; contrast within 0.1%; black and white fixed; never reverses tones |
| D5 | Across scales | layer strength within 1%; correlation moves the way the gain says |
| D6 | Between channels | correlations land on the target within 0.5 points; channel strength within 1% |
| D7 | Sensor noise | strength is the requested percentage of brightness within 5%; 0 in black; channels unrelated (abs(r) < 0.05); no direction or period stands out (< 1.25 x) |
| D8 | Sharpness match | undoes a known blur within 2% |
| D9 | Kurtosis match | lands on the target within 2% |
| D10 | Numbers shown in the tool | similarity within 1 point and ELA within 0.02 of the independent versions |
| D11 | Page and command line | same defaults |
| D12 | The measurements themselves | give the known answer on synthetic changes |
| D13 | Odd images | 1x1, tiny, narrow, flat and pure noise images go through |
