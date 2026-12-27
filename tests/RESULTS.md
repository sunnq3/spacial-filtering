# Current results

24 Kodak photos x 5 seeds, worst case per row, against the limits in
[REQUIREMENTS.md](REQUIREMENTS.md). [BASELINE.md](BASELINE.md) has the version before.

```
                                               worst   median   limit         runs failing  worst photo/seed
A1   Sharpness, over the limit by               0.00     0.00 <=    0 %       pass   0/120  24/5
A2   Grain in smooth areas                      2.50     1.90 <=  2.3 dE      FAIL   3/120  02/2
A3   Blotches and tints                         1.75     1.23 <=  2.3 dE      pass   0/120  02/2
A4   Echo lines beside edges                    1.13     1.02 <= 1.15 x       pass   0/120  05/5
A5   8x8 grid against a plain save              1.08     1.03 <=  1.1 x       pass   0/96  06/5
A6   Brightness                                 0.07     0.00 <=    1 levels  pass   0/120  20/2
A7   Contrast                                   0.37     0.04 <=    1 %       pass   0/120  24/5
A8   Black point                                0.88    -0.85 <=    1 levels  pass   0/120  09/3
A9   Similarity above a half-pixel move         0.08     0.65 >=    0 points  pass   0/120  03/1
B1   Kurtosis                                   3.61     1.23 <=   10 %       pass   0/120  15/4
B2   ELA 95 above the original                 -0.34    -0.55 <=    0 levels  pass   0/120  13/5
B3   ELA 90 above the original                 -0.00    -0.06 <=    0 levels  pass   0/120  24/5
C1   Change left after the re-save             73.67    85.71 >=   75 %       FAIL   1/120  02/3
C2   Change left at half size, 4 px up         77.95    91.19 >=   75 %       pass   0/120  19/5
C3   Weakest layer after the re-save            0.52     0.62 >=  0.5 levels  pass   0/120  04/5
C4   Sensor noise left after the re-save       70.35    75.85 >=   50 %       pass   0/120  18/3
C5   Global tones against a plain save          3.07     3.74 >=    3 x       pass   0/120  04/2
C6   Across scales against a plain save         0.14     2.83 >=    3 x       FAIL  63/120  09/5
C6b  Across scales, at most                     3.00     1.14 <=  5.8 points  pass   0/120  13/3
C7   Between channels against a plain save      2.37     3.52 >=    3 x       FAIL   5/120  02/4
C7b  Between channels, at most                 26.58    15.00 <=   46 points  pass   0/120  13/5
Change left after the re-save: worst 2.11, median 4.25 levels
FAILED: A2, C1, C6, C7
```

## What does not pass, and why

**C6, across scales.** Eight photos reach 3x on every seed (01, 05, 11, 12, 13, 14, 16,
18), eight on none (02, 03, 04, 07, 09, 15, 20, 23). It competes with C7. Forcing the gain to -1.5
on the 16 photos that miss 3x on some seed (seed 1):

| | C6 reached | C7 left (needs 3x) |
|---|---|---|
| 20 | 0.63 | 2.44 |
| 15 | 1.35 | 2.25 |
| 23 | 2.10 | 2.29 |
| 07 | 2.97 | 1.82 |
| the other twelve | 3.07 to 25.98 | 1.03 to 2.50 |

On 08 and 19 a gain of -0.6 reaches 12x and 17x with every other row passing (seed 1),
so there the search stops short; that part can still be improved.

**A2, C1 and C7 on photo 02** (red door). Colour shift costs visible grain:

| Seed | C7 (needs 3x) | A2 (limit 2.3) |
|---|---|---|
| 1 | 2.43 | 2.17 |
| 1 | 3.20 | 2.60 |
| 2 | 1.64 | 2.29 |
| 2 | 3.02 | 2.89 |
