# ResNet-50 (ImageNet) / ImageNet-1k, seed 0 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 48.7 / 53.2 [56] | 28.3 / 30.6 [46] | 8.0 / 8.7 [37] |
| Causal + LSQ + budget (s=0.3) | 42.4 / 46.2 [56] | 15.1 / 16.1 [46] | 4.2 / 4.5 [37] |
| Causal + LSQ | 55.4 / 61.6 [56] | 37.1 / 40.6 [46] | 16.6 / 17.8 [37] |
| Causal + budget | 13.5 / 14.4 [56] | 2.6 / 2.6 [46] | 0.7 / 0.8 [37] |
| Causal (fold) | 11.3 / 12.2 [56] | 2.9 / 3.0 [46] | 1.1 / 1.2 [37] |
| Top-score + LSQ (uniform) | 57.1 / 63.9 [56] | 41.9 / 46.0 [46] | 23.3 / 25.3 [37] |
| k-means + LSQ | 50.3 / 55.6 [56] | 33.3 / 36.3 [46] | 16.0 / 17.2 [37] |
| Random + LSQ | 54.9 / 60.5 [56] | 38.3 / 41.3 [46] | 16.2 / 17.6 [37] |
