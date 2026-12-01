# B14 — B9*-Initialized Standalone Binary ET Specialist

Maani et al. (arXiv:2403.09262) motivates a separately trained ET model. B14 tests this mechanism alone using the project's SegResNet, full B9* backbone transfer, unchanged data/augmentation, binary Dice loss, and threshold 0.5.

| Model | ET | TC | WT | Mean | Small ET |
|---|---:|---:|---:|---:|---:|
| B0 | 0.878922 | 0.911577 | 0.914963 | 0.901821 | — |
| B9 | 0.892721 | 0.920319 | 0.921424 | 0.911488 | 0.833535 |
| B9* | 0.89550012 | 0.92156363 | 0.92177546 | 0.91294640 | 0.84264206 |
| B12 | 0.89556313 | 0.92156363 | 0.92177546 | 0.91296740 | 0.84178648 |
| B13 | 0.89549446 | 0.92156363 | 0.92177546 | 0.91294452 | 0.84476874 |
| B14 | 0.89671397 | 0.92156363 | 0.92177546 | 0.91335102 | 0.84099160 |

Precision/recall: B9* 0.91549422/0.91819789; B14 0.91202997/0.92514323. Hardest-quartile delta: +0.00451032. ET outside B9* TC: 86627 voxels across 193 cases (diagnostic only).

B14 meaningfully replaces B9*.
