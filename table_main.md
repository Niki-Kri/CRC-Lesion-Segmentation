| Method | Mean FNR | Std | P(risk>α) | FNR small | FNR medium | FNR large | Area / true area |
|---|---|---|---|---|---|---|---|
| Threshold 0.5 | 0.1684 | 0.0055 | 1.000 | 0.1671 | 0.1547 | 0.1834 | 0.938 |
| Temp. scaling + 0.5 | 0.1684 | 0.0055 | 1.000 | 0.1671 | 0.1547 | 0.1834 | 0.938 |
| Platt + 0.5 | 0.1323 | 0.0073 | 1.000 | 0.1230 | 0.1232 | 0.1507 | 1.015 |
| Learn-then-Test | 0.0577 | 0.0075 | 0.000 | 0.0386 | 0.0554 | 0.0790 | 1.324 |
| CRC (marginal) | 0.0986 | 0.0092 | 0.445 | 0.0839 | 0.0929 | 0.1189 | 1.116 |
| Mondrian CRC (ours) | 0.0961 | 0.0087 | 0.329 | 0.0493 | 0.0881 | 0.1508 | 1.145 |

Grouped by PREDICTED lesion size (the groups Mondrian CRC uses):

| Method | FNR pred-small | FNR pred-medium | FNR pred-large | Area pred-small | Area pred-medium | Area pred-large |
|---|---|---|---|---|---|---|
| Threshold 0.5 | 0.2312 | 0.1593 | 0.1148 | 0.817 | 0.951 | 1.045 |
| Temp. scaling + 0.5 | 0.2312 | 0.1593 | 0.1148 | 0.817 | 0.951 | 1.045 |
| Platt + 0.5 | 0.1840 | 0.1260 | 0.0870 | 0.903 | 1.035 | 1.108 |
| Learn-then-Test | 0.0833 | 0.0563 | 0.0334 | 1.287 | 1.362 | 1.323 |
| CRC (marginal) | 0.1394 | 0.0944 | 0.0619 | 1.018 | 1.145 | 1.185 |
| Mondrian CRC (ours) | 0.0964 | 0.0957 | 0.0961 | 1.207 | 1.141 | 1.086 |

Covariate shift (gamma=1.0, alpha=0.1):

| Method | Mean FNR on new site | Std | Area / true area |
|---|---|---|---|
| CRC (unweighted) | 0.4516 | 0.0876 | 0.655 |
| Weighted CRC (oracle w) | 0.0213 | 0.0133 | 30.213 |
| Weighted CRC (estimated w) | 0.0373 | 0.0416 | 27.362 |

Mean |log w_hat - log w| on calibration set: 0.320