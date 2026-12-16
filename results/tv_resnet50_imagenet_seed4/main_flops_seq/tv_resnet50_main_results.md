# ResNet-50 (ImageNet) / ImageNet-1k, seed 4 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 51.6 / 57.0 [56] | 28.9 / 31.4 [46] | 15.6 / 16.8 [37] |
| Causal + LSQ + budget (s=0.3) | 33.9 / 36.6 [56] | 21.3 / 22.9 [46] | 10.7 / 11.6 [37] |
| Causal + LSQ | 52.3 / 57.6 [56] | 34.9 / 38.0 [46] | 21.1 / 22.6 [37] |
| Causal + budget | 41.1 / 44.8 [56] | 21.8 / 23.4 [46] | 11.5 / 12.3 [37] |
| Causal (fold) | 51.2 / 56.4 [56] | 33.2 / 36.1 [46] | 19.9 / 21.5 [37] |
| Top-score + LSQ (uniform) | 55.2 / 61.4 [56] | 41.6 / 45.6 [46] | 27.2 / 29.4 [37] |
| k-means + LSQ | 48.8 / 53.8 [56] | 32.4 / 35.4 [46] | 20.5 / 22.0 [37] |
| Random + LSQ | 50.8 / 55.9 [56] | 33.1 / 35.7 [46] | 19.2 / 20.7 [37] |
