# ResNet-50 (ImageNet) / ImageNet-1k, seed 3 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 49.5 / 54.5 [56] | 28.7 / 31.2 [46] | 13.1 / 14.1 [37] |
| Causal + LSQ + budget (s=0.3) | 42.9 / 47.2 [56] | 23.4 / 25.2 [46] | 10.8 / 11.6 [37] |
| Causal + LSQ | 52.7 / 58.5 [56] | 35.9 / 39.1 [46] | 21.3 / 22.9 [37] |
| Causal + budget | 44.0 / 48.2 [56] | 24.1 / 25.7 [46] | 12.3 / 13.3 [37] |
| Causal (fold) | 51.7 / 57.3 [56] | 34.3 / 37.5 [46] | 20.0 / 21.4 [37] |
| Top-score + LSQ (uniform) | 55.6 / 61.7 [56] | 40.8 / 44.8 [46] | 26.6 / 28.9 [37] |
| k-means + LSQ | 48.4 / 53.5 [56] | 33.2 / 36.0 [46] | 20.0 / 21.6 [37] |
| Random + LSQ | 50.7 / 55.9 [56] | 32.6 / 35.6 [46] | 19.1 / 20.5 [37] |
