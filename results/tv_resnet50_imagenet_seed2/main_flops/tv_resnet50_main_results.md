# ResNet-50 (ImageNet) / ImageNet-1k, seed 2 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 48.8 / 53.4 [56] | 26.9 / 28.9 [46] | 6.4 / 6.9 [37] |
| Causal + LSQ + budget (s=0.3) | 37.5 / 40.8 [56] | 15.7 / 16.9 [46] | 4.3 / 4.6 [37] |
| Causal + LSQ | 54.8 / 60.8 [56] | 37.0 / 40.3 [46] | 15.8 / 17.0 [37] |
| Causal + budget | 10.2 / 11.0 [56] | 2.8 / 3.0 [46] | 1.3 / 1.4 [37] |
| Causal (fold) | 11.6 / 12.4 [56] | 3.1 / 3.3 [46] | 1.0 / 1.0 [37] |
| Top-score + LSQ (uniform) | 56.9 / 63.5 [56] | 42.0 / 46.0 [46] | 22.9 / 25.0 [37] |
| k-means + LSQ | 51.2 / 56.4 [56] | 33.5 / 36.5 [46] | 15.1 / 16.3 [37] |
| Random + LSQ | 54.9 / 60.6 [56] | 38.5 / 41.7 [46] | 17.0 / 18.5 [37] |
