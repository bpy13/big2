# Task 56: history weighting in the PUCT grader

| cards left | spots | n | grader | right move | mean loss | EV error (mean) | EV error (mean abs) | s a decision (median / mean) |
|---|---|---|---|---|---|---|---|---|
| up to 12 | all | 300 | network | 87.7 % | 0.14 ± 0.06 | +0.02 ± 0.19 | 0.96 |  |
| up to 12 | all | 300 | belief net | 92.3 % | 0.07 ± 0.04 | +0.07 ± 0.14 | 0.71 | 0.05 / 0.09 |
| up to 12 | all | 300 | history | 94.3 % | 0.03 ± 0.03 | +0.01 ± 0.04 | 0.10 | 0.13 / 0.40 |
| up to 12 | split does not matter (A) | 200 | network | 97.0 % | 0.01 ± 0.02 | -0.09 ± 0.18 | 0.67 |  |
| up to 12 | split does not matter (A) | 200 | belief net | 98.5 % | 0.01 ± 0.01 | +0.05 ± 0.13 | 0.43 | 0.03 / 0.06 |
| up to 12 | split does not matter (A) | 200 | history | 97.5 % | 0.01 ± 0.01 | -0.03 ± 0.04 | 0.06 | 0.08 / 0.33 |
| up to 12 | split matters (C) | 100 | network | 69.0 % | 0.39 ± 0.18 | +0.23 ± 0.43 | 1.53 |  |
| up to 12 | split matters (C) | 100 | belief net | 80.0 % | 0.21 ± 0.12 | +0.09 ± 0.34 | 1.28 | 0.13 / 0.15 |
| up to 12 | split matters (C) | 100 | history | 88.0 % | 0.08 ± 0.07 | +0.09 ± 0.09 | 0.19 | 0.21 / 0.54 |
| 13-16 | all | 300 | network | 80.7 % | 0.17 ± 0.08 | -0.07 ± 0.28 | 1.61 |  |
| 13-16 | all | 300 | belief net | 83.0 % | 0.13 ± 0.07 | +0.02 ± 0.24 | 1.42 | 0.27 / 0.33 |
| 13-16 | all | 300 | history | 86.7 % | 0.07 ± 0.05 | +0.10 ± 0.14 | 0.60 | 4.26 / 6.39 |
| 13-16 | split does not matter (A) | 68 | network | 100.0 % | 0.00 ± 0.00 | -0.77 ± 0.68 | 1.52 |  |
| 13-16 | split does not matter (A) | 68 | belief net | 98.5 % | 0.00 ± 0.00 | -0.52 ± 0.47 | 1.00 | 0.15 / 0.20 |
| 13-16 | split does not matter (A) | 68 | history | 98.5 % | 0.00 ± 0.00 | -0.02 ± 0.15 | 0.25 | 2.34 / 5.59 |
| 13-16 | split matters (C) | 206 | network | 71.8 % | 0.25 ± 0.12 | +0.25 ± 0.32 | 1.74 |  |
| 13-16 | split matters (C) | 206 | belief net | 75.7 % | 0.18 ± 0.10 | +0.25 ± 0.30 | 1.64 | 0.32 / 0.38 |
| 13-16 | split matters (C) | 206 | history | 81.1 % | 0.10 ± 0.07 | +0.15 ± 0.19 | 0.76 | 4.26 / 5.82 |
| 13-16 | open | 26 | network | 100.0 % | 0.00 ± 0.00 | -0.74 ± 0.69 | 0.85 |  |
| 13-16 | open | 26 | belief net | 100.0 % | 0.00 ± 0.00 | -0.35 ± 0.67 | 0.73 | 0.26 / 0.26 |
| 13-16 | open | 26 | history | 100.0 % | 0.00 ± 0.00 | +0.01 ± 0.18 | 0.21 | 9.93 / 13.01 |

up to 12: history loses less on 13 positions, more on 8; exact endgame used 56 % (net) / 56 % (history).

13-16: history loses less on 28 positions, more on 18; exact endgame used 0 % (net) / 0 % (history).

B3-02: Q♥ - J♣ = +0.97 ± 0.03 (exact +1.0, belief net -12.5), 0.53 s a move.
