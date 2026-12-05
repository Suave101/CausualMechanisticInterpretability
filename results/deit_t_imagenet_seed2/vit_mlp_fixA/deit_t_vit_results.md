# DeiT-T / ImageNet-1k, seed 2 (teacher acc 72.13%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % units kept.

| Config | 20 | 30 | 40 | 50 | 60 |
|---|---|---|---|---|---|
| Causal + LSQ + budget (s=1) | 70.1 / 88.2 [89] | 66.9 / 80.9 [83] | 61.9 / 72.7 [78] | 56.2 / 64.5 [72] | 48.0 / 54.3 [67] |
| Act-variance + LSQ (budget) | 69.6 / 86.3 [89] | 65.2 / 77.5 [83] | 58.6 / 67.7 [78] | 50.9 / 57.8 [72] | 41.5 / 46.2 [67] |
| DVBP score + LSQ (budget) | 69.5 / 86.0 [89] | 65.1 / 77.2 [83] | 58.4 / 67.6 [78] | 50.7 / 57.5 [72] | 41.3 / 45.9 [67] |
