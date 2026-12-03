# ResNet-50 (ImageNet) / ImageNet-1k, seed 1 (teacher acc 76.15%)

Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: % FLOPs reduction.

| Config | 44 | 54 | 63 |
|---|---|---|---|
| Causal + LSQ + budget (s=1) | 52.2 / 57.5 [56] | 29.8 / 32.5 [46] | 14.3 / 15.5 [37] |
| Causal + LSQ + budget (s=0.3) | 34.3 / 37.3 [56] | 20.3 / 21.8 [46] | 10.8 / 11.5 [37] |
| Causal + LSQ | 52.7 / 58.4 [56] | 36.0 / 39.3 [46] | 21.5 / 23.3 [37] |
| Causal + budget | 40.8 / 44.3 [56] | 19.4 / 21.0 [46] | 10.7 / 11.5 [37] |
| Causal (fold) | 51.5 / 57.1 [56] | 34.5 / 37.7 [46] | 20.1 / 21.8 [37] |
| Top-score + LSQ (uniform) | 55.4 / 61.6 [56] | 41.2 / 45.3 [46] | 27.5 / 29.7 [37] |
| k-means + LSQ | 48.2 / 53.3 [56] | 32.7 / 35.6 [46] | 20.2 / 21.8 [37] |
| Random + LSQ | 50.2 / 55.5 [56] | 33.5 / 36.5 [46] | 19.9 / 21.5 [37] |
