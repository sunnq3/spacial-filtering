# Baseline: commit 62343fb, before any fix

```
                                               worst   median   limit         runs failing  worst photo/seed
A1   Sharpness, over the limit by               9.75     0.00 <=    0 %       FAIL  37/120  18/5
A2   Grain in smooth areas                      3.25     2.10 <=  2.3 dE      FAIL  34/120  04/4
A3   Blotches and tints                         2.75     1.25 <=  2.3 dE      FAIL   3/120  09/4
A4   Echo lines beside edges                    1.57     1.15 <= 1.15 x       FAIL  64/120  14/3
A5   8x8 grid against a plain save              1.18     1.01 <=  1.1 x       FAIL   5/96  08/4
A6   Brightness                                 0.84     0.53 <=    1 levels  pass   0/120  24/3
A7   Contrast                                   1.90     0.37 <=    1 %       FAIL  10/120  02/2
A8   Black point                                7.72    -0.39 <=    1 levels  FAIL  32/120  02/4
A9   Similarity above a half-pixel move        -8.32    -2.47 >=    0 points  FAIL 120/120  06/5
B1   Kurtosis                                  19.22     4.94 <=   10 %       FAIL  10/120  02/5
B2   ELA 95 above the original                 -1.21    -1.55 <=    0 levels  pass   0/120  03/3
B3   ELA 90 above the original                  0.32    -0.03 <=    0 levels  FAIL  49/120  06/5
C1   Change left after the re-save             70.43    84.77 >=   75 %       FAIL   7/120  02/3
C2   Change left at half size, 4 px up         76.50    87.23 >=   75 %       pass   0/120  19/5
C3   Weakest layer after the re-save            0.35     0.59 >=  0.5 levels  FAIL  27/120  02/3
C4   Sensor noise left after the re-save       26.24    31.51 >=   50 %       FAIL 120/120  09/4
C5   Global tones against a plain save          3.05     6.78 >=    3 x       pass   0/120  02/3
C6   Across scales against a plain save         0.18     1.48 >=    3 x       FAIL  93/120  20/2
C6b  Across scales, at most                     2.18     0.80 <=  5.8 points  pass   0/120  13/5
C7   Between channels against a plain save      0.71     1.73 >=    3 x       FAIL 118/120  24/4
C7b  Between channels, at most                 14.13     7.28 <=   46 points  pass   0/120  02/5
Change left after the re-save: worst 3.07, median 5.22 levels
FAILED: A1, A2, A3, A4, A5, A7, A8, A9, B1, B3, C1, C3, C4, C6, C7
```

Formula tests failing: D2 warp size, D3 jitter share and spill, D4 tone curve at 4 levels, D9 kurtosis match.
