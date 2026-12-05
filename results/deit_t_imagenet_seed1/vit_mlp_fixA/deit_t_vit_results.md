# DeiT-T / ImageNet-1k, seed 1 (teacher acc 72.13%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % units kept.

| Config | 20 | 30 | 40 | 50 | 60 |
|---|---|---|---|---|---|
| Causal + LSQ + budget (s=1) | 70.1 / 88.2 [89] | 67.0 / 80.8 [83] | 62.8 / 73.9 [78] | 56.2 / 64.3 [72] | 47.9 / 54.0 [67] |
| Act-variance + LSQ (budget) | 69.6 / 86.4 [89] | 65.4 / 77.6 [83] | 60.2 / 69.9 [78] | 51.4 / 58.6 [72] | 40.6 / 45.4 [67] |
| DVBP score + LSQ (budget) | 69.6 / 86.3 [89] | 65.4 / 77.6 [83] | 60.2 / 69.8 [78] | 51.1 / 58.3 [72] | 40.8 / 45.6 [67] |
