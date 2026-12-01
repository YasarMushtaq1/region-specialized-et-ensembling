# B16 — Fixed Probability-Level ET Ensemble of B9* and B14

`P_B16 = 0.5 × sigmoid(B9*_ET_logit) + 0.5 × sigmoid(B14_ET_logit)`; ET is thresholded once at 0.5. No training or validation search was performed.

| Model | ET | Precision | Recall | FP | FN | Small ET |
|---|---:|---:|---:|---:|---:|---:|
| B9* | 0.89550024 | 0.91549422 | 0.91819789 | 395933 | 382137 | 0.84264206 |
| B14 | 0.89671397 | 0.91202997 | 0.92514323 | 416859 | 349692 | 0.84099160 |
| B16 | 0.89929485 | 0.91637396 | 0.92283068 | 393410 | 360495 | 0.84871084 |

| Model | ET | TC | WT | Mean |
|---|---:|---:|---:|---:|
| B9* | 0.89550012 | 0.92156363 | 0.92177546 | 0.91294640 |
| B14 | 0.89671397 | 0.92156363 | 0.92177546 | 0.91335102 |
| B16 | 0.89929485 | 0.92156363 | 0.92177546 | 0.91421131 |

Hardest B9* quartile: B9* 0.67942416, B14 0.68393448, B16 0.68772421.

## Oracle complementarity — diagnostic only

B9* wins 86 cases, B14 wins 113, and 5 tie. On the 199 non-empty-ET cases used by the established primary Dice aggregation, the non-deployable perfect selector reaches 0.90139815, a gap of 0.00210337 above B16. The literal mean across all 204 cases, including five empty-ET cases, is 0.87930506. The metric-aligned oracle is above 0.900, so sufficient case-level complementarity exists to justify a separately predeclared TRAIN/OOF-trained gating experiment. This result did not influence B16 predictions.

Current meaningful champion: **B16**.
