# ResNet-50 (ImageNet) / ImageNet-1k, seed 4 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 48.6 / 53.3 [56] | 26.8 / 28.9 [46] | 9.7 / 10.4 [37] |
| Causal + LSQ + budget (s=0.3) | 27.7 / 29.8 [56] | 10.2 / 11.0 [46] | 2.9 / 3.2 [37] |
| Causal + LSQ | 55.4 / 61.4 [56] | 37.0 / 40.1 [46] | 17.0 / 18.3 [37] |
| Causal + budget | 13.2 / 14.2 [56] | 2.9 / 3.1 [46] | 1.2 / 1.3 [37] |
| Causal (fold) | 10.8 / 11.7 [56] | 3.2 / 3.4 [46] | 0.9 / 0.9 [37] |
| Top-score + LSQ (uniform) | 56.9 / 63.5 [56] | 42.9 / 47.0 [46] | 24.0 / 26.4 [37] |
| k-means + LSQ | 52.1 / 57.4 [56] | 33.9 / 36.9 [46] | 15.7 / 17.1 [37] |
| Random + LSQ | 55.1 / 61.0 [56] | 37.1 / 40.3 [46] | 17.2 / 18.5 [37] |
