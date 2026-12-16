# ResNet-50 (ImageNet) / ImageNet-1k, seed 3 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 47.4 / 51.8 [56] | 26.3 / 28.4 [46] | 6.9 / 7.4 [37] |
| Causal + LSQ + budget (s=0.3) | 39.5 / 42.9 [56] | 12.6 / 13.5 [46] | 3.8 / 4.1 [37] |
| Causal + LSQ | 55.3 / 61.6 [56] | 37.5 / 40.8 [46] | 15.9 / 17.1 [37] |
| Causal + budget | 13.2 / 14.1 [56] | 3.4 / 3.7 [46] | 1.0 / 1.1 [37] |
| Causal (fold) | 10.6 / 11.4 [56] | 2.9 / 3.1 [46] | 0.9 / 0.9 [37] |
| Top-score + LSQ (uniform) | 57.1 / 64.0 [56] | 42.4 / 46.6 [46] | 23.2 / 25.1 [37] |
| k-means + LSQ | 51.0 / 56.5 [56] | 34.3 / 37.4 [46] | 15.1 / 16.3 [37] |
| Random + LSQ | 55.4 / 61.3 [56] | 38.2 / 41.4 [46] | 17.3 / 18.8 [37] |
