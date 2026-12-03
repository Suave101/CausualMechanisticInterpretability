# ResNet-50 (ImageNet) / ImageNet-1k, seed 1 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 48.2 / 52.8 [56] | 22.4 / 24.1 [46] | 6.4 / 6.9 [37] |
| Causal + LSQ + budget (s=0.3) | 34.7 / 37.5 [56] | 13.0 / 14.0 [46] | 3.8 / 4.1 [37] |
| Causal + LSQ | 55.2 / 61.5 [56] | 37.8 / 41.3 [46] | 16.5 / 17.9 [37] |
| Causal + budget | 11.2 / 12.0 [56] | 2.3 / 2.4 [46] | 0.8 / 0.8 [37] |
| Causal (fold) | 12.2 / 13.2 [56] | 3.2 / 3.5 [46] | 1.1 / 1.2 [37] |
| Top-score + LSQ (uniform) | 57.4 / 64.1 [56] | 42.4 / 46.6 [46] | 23.4 / 25.2 [37] |
| k-means + LSQ | 51.5 / 56.6 [56] | 34.0 / 36.9 [46] | 15.4 / 16.6 [37] |
| Random + LSQ | 53.9 / 59.5 [56] | 39.1 / 42.4 [46] | 16.8 / 18.1 [37] |
