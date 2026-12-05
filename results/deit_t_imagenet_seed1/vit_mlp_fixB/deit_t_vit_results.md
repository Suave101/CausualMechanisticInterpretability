# DeiT-T / ImageNet-1k, seed 1 (teacher acc 72.13%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % units kept.

| Config | 20 | 30 | 40 | 50 | 60 |
|---|---|---|---|---|---|
| Causal + LSQ + budget (s=1) | 70.1 / 88.2 [89] | 67.0 / 80.8 [83] | 62.3 / 73.1 [78] | 54.4 / 62.5 [72] | 45.1 / 50.7 [67] |
| Act-variance + LSQ (budget) | 69.6 / 86.4 [89] | 65.4 / 77.6 [83] | 59.7 / 69.2 [78] | 51.4 / 58.4 [72] | 40.2 / 44.6 [67] |
| DVBP score + LSQ (budget) | 69.6 / 86.3 [89] | 65.4 / 77.6 [83] | 59.7 / 69.2 [78] | 51.2 / 58.2 [72] | 39.9 / 44.3 [67] |
